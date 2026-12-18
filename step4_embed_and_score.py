"""
Step 4: Multilingual Contextual Embedding & Semantic Drift Scoring Pipeline (GPU FP16 + Auto-Checkpoint).

Supports 3 independent models (Cross-model Triangulation, Outline Section 5.3):
  - labse      : sentence-transformers/LaBSE            (768D, Contextual Sentence Centroid)
  - bge_m3     : BAAI/bge-m3                            (1024D, Contextual Sentence Centroid)
  - xlmr_large : FacebookAI/xlm-roberta-large           (1024D, Target-Token Embedding, mean of last 4 layers)

Features:
  - Length-sorted batching for ~3x faster GPU throughput with minimal padding
  - FP16 mixed precision (torch.amp.autocast) + torch.inference_mode() (<6 GB VRAM on T4/P100)
  - Automatic per-model checkpointing & skip-if-done resume (safe for Google Colab / Kaggle sessions)
  - Saves compact centroids (.npz), case-study usage vectors for Step 5 UMAP sense plots, and per-model scores (.csv)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Ensure sibling imports work whether invoked from repo root or scripts/
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from step4_metrics import (
    compute_pair_metrics,
    compute_sense_clusters,
    l2_normalize,
    summarize_word_usages,
)

MODEL_REGISTRY = {
    "labse": {
        "hf_id": "sentence-transformers/LaBSE",
        "mode": "sentence_st",
        "dim": 768,
        "default_batch": 128,
        "max_length": 160,
        "description": "LaBSE (Feng et al., 2022) — Translation-aligned sentence centroid (768D)",
    },
    "bge_m3": {
        "hf_id": "BAAI/bge-m3",
        "mode": "sentence_st",
        "dim": 1024,
        "default_batch": 96,
        "max_length": 160,
        "description": "BGE-M3 (Chen et al., 2024) — Primary multilingual retrieval sentence centroid (1024D)",
    },
    "xlmr_large": {
        "hf_id": "FacebookAI/xlm-roberta-large",
        "mode": "target_token_last4",
        "dim": 1024,
        "default_batch": 64,
        "max_length": 192,
        "description": "XLM-RoBERTa-large (Conneau et al., 2020) — Target-token mean of last 4 hidden layers (1024D)",
    },
}

BENCHMARK_KOR_WORDS = [
    "경제", "사회", "정신", "인상", "방문", "학문", "행위", "평화", "소개",
    "시장", "정부", "투자", "가능", "문제", "국가", "계획", "활동", "결과",
    "회사", "단계", "제한", "원인", "가치", "성장", "학대", "공부",
]


def load_contexts(jsonl_path: Path, allowed_words: set[str] | None = None) -> list[dict]:
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if allowed_words is None or obj["word"] in allowed_words:
                records.append(obj)
    return records


def encode_sentence_st(
    model_hf_id: str,
    records: list[dict],
    batch_size: int,
    max_length: int,
    device: str,
    use_fp16: bool,
) -> tuple[np.ndarray, dict]:
    """Encode sentences via SentenceTransformer with length sorting and FP16 inference."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_hf_id, device=device)
    if use_fp16 and device == "cuda":
        model.half()
    model.max_seq_length = max_length
    model.eval()

    n = len(records)
    # Sort indices by text length to minimize padding
    order = sorted(range(n), key=lambda i: len(records[i]["sentence"]))
    sorted_texts = [records[i]["sentence"] for i in order]

    dim = model.get_sentence_embedding_dimension()
    embs_out = np.empty((n, dim), dtype=np.float16)

    with torch.inference_mode():
        for start in tqdm(range(0, n, batch_size), desc=f"  Encoding {model_hf_id.split('/')[-1]}"):
            end = min(start + batch_size, n)
            batch_texts = sorted_texts[start:end]
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(use_fp16 and device == "cuda")):
                vec = model.encode(
                    batch_texts,
                    batch_size=len(batch_texts),
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )
            for local_i, orig_idx in enumerate(order[start:end]):
                embs_out[orig_idx] = vec[local_i].astype(np.float16)

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return embs_out, {"span_aligned_count": n, "span_fallback_count": 0}


def encode_target_token_last4(
    model_hf_id: str,
    records: list[dict],
    batch_size: int,
    max_length: int,
    device: str,
    use_fp16: bool,
) -> tuple[np.ndarray, dict]:
    """
    Extract Target-Token Contextual Embeddings from the mean of the last 4 hidden layers of XLM-R-large
    at exact character span [char_start, char_end] using fast tokenizer offset_mapping.
    """
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_hf_id, use_fast=True)
    model = AutoModel.from_pretrained(model_hf_id).to(device)
    if use_fp16 and device == "cuda":
        model = model.half()
    model.eval()

    n = len(records)
    dim = int(model.config.hidden_size)
    order = sorted(range(n), key=lambda i: len(records[i]["sentence"]))
    embs_out = np.empty((n, dim), dtype=np.float16)

    span_aligned = 0
    span_fallback = 0

    with torch.inference_mode():
        for start in tqdm(range(0, n, batch_size), desc=f"  TargetToken {model_hf_id.split('/')[-1]}"):
            end = min(start + batch_size, n)
            batch_indices = order[start:end]
            batch_texts = [records[i]["sentence"] for i in batch_indices]

            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping").numpy()  # [B, L, 2]
            input_ids = enc["input_ids"].to(device, non_blocking=True)
            attention_mask = enc["attention_mask"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(use_fp16 and device == "cuda")):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )
                # Mean of last 4 transformer layers -> [B, L, D] in float32 for accurate pooling
                last4 = torch.stack(outputs.hidden_states[-4:], dim=0).float().mean(dim=0)

            last4_np = last4.cpu().numpy()
            mask_np = attention_mask.cpu().numpy()

            for b_idx, orig_idx in enumerate(batch_indices):
                rec = records[orig_idx]
                cs = int(rec.get("char_start", -1))
                ce = int(rec.get("char_end", -1))
                tok_offsets = offsets[b_idx]  # [L, 2]
                valid_mask = mask_np[b_idx]

                # Find subword tokens overlapping [cs, ce) with non-zero offset length (excludes <s>, </s>, <pad>)
                hit_positions = []
                if cs >= 0 and ce > cs:
                    for t_pos in range(tok_offsets.shape[0]):
                        if valid_mask[t_pos] == 0:
                            continue
                        ts, te = int(tok_offsets[t_pos, 0]), int(tok_offsets[t_pos, 1])
                        if te > ts and ts < ce and te > cs:
                            hit_positions.append(t_pos)

                if hit_positions:
                    vec = last4_np[b_idx, hit_positions, :].mean(axis=0)
                    span_aligned += 1
                else:
                    # Fallback: mean over all non-special real tokens (non-zero char span)
                    real_pos = [
                        t_pos
                        for t_pos in range(tok_offsets.shape[0])
                        if valid_mask[t_pos] == 1 and tok_offsets[t_pos, 1] > tok_offsets[t_pos, 0]
                    ]
                    if real_pos:
                        vec = last4_np[b_idx, real_pos, :].mean(axis=0)
                    else:
                        vec = last4_np[b_idx, 0, :]
                    span_fallback += 1

                vec = l2_normalize(vec)
                embs_out[orig_idx] = vec.astype(np.float16)

    del model, tokenizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return embs_out, {"span_aligned_count": span_aligned, "span_fallback_count": span_fallback}


def encode_mock(records: list[dict], dim: int = 64, seed_offset: int = 0) -> tuple[np.ndarray, dict]:
    """Deterministic lightweight mock encoder for local unit/pipeline dry-run verification."""
    n = len(records)
    embs = np.empty((n, dim), dtype=np.float16)
    for i, rec in enumerate(records):
        h = abs(hash((rec["word"], seed_offset))) % (2**31 - 1)
        rng_w = np.random.default_rng(h)
        base = rng_w.standard_normal(dim).astype(np.float32)
        rng_s = np.random.default_rng(abs(hash((rec["sent_id"], seed_offset))) % (2**31 - 1))
        noise = rng_s.standard_normal(dim).astype(np.float32) * 0.35
        embs[i] = l2_normalize(base + noise).astype(np.float16)
    return embs, {"span_aligned_count": n, "span_fallback_count": 0}


def aggregate_language(
    records: list[dict],
    embs_f16: np.ndarray,
    compute_senses: bool = False,
    save_usage_words: set[str] | None = None,
) -> tuple[dict[str, dict], dict[str, dict] | None, dict[str, np.ndarray]]:
    """Group sentence embeddings by word and compute centroids, exact dispersions, and optional sense clusters."""
    word_indices: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        word_indices[rec["word"]].append(idx)

    stats: dict[str, dict] = {}
    senses: dict[str, dict] | None = {} if compute_senses else None
    saved_usages: dict[str, np.ndarray] = {}

    iterator = sorted(word_indices.items())
    desc = "  Aggregating + Sense K-Means" if compute_senses else "  Aggregating centroids"
    for w, idxs in tqdm(iterator, desc=desc):
        mat = embs_f16[idxs].astype(np.float32)
        stats[w] = summarize_word_usages(mat)
        if compute_senses and senses is not None:
            senses[w] = compute_sense_clusters(mat, k_range=(2, 3, 4), random_state=42)
        if save_usage_words and w in save_usage_words:
            saved_usages[w] = embs_f16[idxs].copy()

    return stats, senses, saved_usages


def select_case_study_words(active_df: pd.DataFrame, max_extra: int = 60) -> tuple[set[str], set[str]]:
    """Select key benchmark + top high-homophony + top AB-BA words to preserve full usage vectors for Step 5 UMAP."""
    kor_keep = set(BENCHMARK_KOR_WORDS) & set(active_df["kor_word"].unique())
    top_hom = active_df.sort_values(by=["kor_homophone_count", "f_kor"], ascending=[False, False])["kor_word"].unique()[:30]
    top_abba = active_df[active_df["is_reversed"] == 1].sort_values(by="log_freq_prod", ascending=False)["kor_word"].unique()[:30]
    kor_keep.update(top_hom.tolist()[: max_extra // 2])
    kor_keep.update(top_abba.tolist()[: max_extra // 2])

    vie_keep = set(active_df[active_df["kor_word"].isin(kor_keep)]["vie_word"].unique())
    return kor_keep, vie_keep


def run_single_model(
    model_key: str,
    active_df: pd.DataFrame,
    kor_records: list[dict],
    vie_records: list[dict],
    out_dir: Path,
    device: str,
    use_fp16: bool,
    batch_size: int | None = None,
    k_nn: int = 25,
    force: bool = False,
    mock_mode: bool = False,
):
    cfg = MODEL_REGISTRY[model_key]
    scores_path = out_dir / f"{model_key}_scores.csv"
    centroids_path = out_dir / f"{model_key}_centroids.npz"
    usages_path = out_dir / f"{model_key}_case_usages.npz"
    meta_path = out_dir / f"{model_key}_meta.json"

    if scores_path.exists() and centroids_path.exists() and not force:
        print(f"[SKIP] {model_key} already completed at {scores_path}. Use --force to recompute.", flush=True)
        return

    t0 = time.time()
    bs = batch_size or cfg["default_batch"]
    print("=" * 72, flush=True)
    print(f"[MODEL: {model_key}] {cfg['description']}", flush=True)
    print(f"  device={device} | fp16={use_fp16} | batch_size={bs} | kor={len(kor_records):,} | vie={len(vie_records):,}", flush=True)
    print("=" * 72, flush=True)

    kor_case_words, vie_case_words = select_case_study_words(active_df)

    # 1. Encode & aggregate Korean
    t_k = time.time()
    if mock_mode:
        embs_kor, kor_enc_info = encode_mock(kor_records, dim=64, seed_offset=hash(model_key) % 997)
    elif cfg["mode"] == "sentence_st":
        embs_kor, kor_enc_info = encode_sentence_st(cfg["hf_id"], kor_records, bs, cfg["max_length"], device, use_fp16)
    else:
        embs_kor, kor_enc_info = encode_target_token_last4(cfg["hf_id"], kor_records, bs, cfg["max_length"], device, use_fp16)

    kor_stats, kor_senses, kor_saved_usages = aggregate_language(
        kor_records, embs_kor, compute_senses=True, save_usage_words=kor_case_words
    )
    del embs_kor
    gc.collect()
    dt_kor = time.time() - t_k
    print(f"  [KOR DONE] {len(kor_stats):,} words in {dt_kor:.1f}s | {kor_enc_info}", flush=True)

    # 2. Encode & aggregate Vietnamese
    t_v = time.time()
    if mock_mode:
        embs_vie, vie_enc_info = encode_mock(vie_records, dim=64, seed_offset=(hash(model_key) + 13) % 997)
    elif cfg["mode"] == "sentence_st":
        embs_vie, vie_enc_info = encode_sentence_st(cfg["hf_id"], vie_records, bs, cfg["max_length"], device, use_fp16)
    else:
        embs_vie, vie_enc_info = encode_target_token_last4(cfg["hf_id"], vie_records, bs, cfg["max_length"], device, use_fp16)

    vie_stats, _, vie_saved_usages = aggregate_language(
        vie_records, embs_vie, compute_senses=False, save_usage_words=vie_case_words
    )
    del embs_vie
    gc.collect()
    dt_vie = time.time() - t_v
    print(f"  [VIE DONE] {len(vie_stats):,} words in {dt_vie:.1f}s | {vie_enc_info}", flush=True)

    # 3. Compute all 5 metrics across all active cognate pairs
    metrics = compute_pair_metrics(active_df, kor_stats, vie_stats, kor_senses=kor_senses, k_nn=k_nn)

    df_scores = pd.DataFrame({"cognate_id": active_df["cognate_id"].values})
    for col, arr in metrics.items():
        df_scores[f"{model_key}_{col}"] = np.round(arr, 6) if np.issubdtype(arr.dtype, np.floating) else arr
    df_scores.to_csv(scores_path, index=False, encoding="utf-8-sig")

    # 4. Save compact centroids (.npz) for downstream clustering, k-NN, UMAP, & visualization
    kor_keys = sorted(kor_stats.keys())
    vie_keys = sorted(vie_stats.keys())
    np.savez_compressed(
        centroids_path,
        kor_words=np.array(kor_keys, dtype=object),
        kor_centroids=np.stack([kor_stats[w]["centroid"] for w in kor_keys], axis=0).astype(np.float16),
        kor_mean_raw=np.stack([kor_stats[w]["mean_raw"] for w in kor_keys], axis=0).astype(np.float16),
        kor_dispersion=np.array([kor_stats[w]["dispersion"] for w in kor_keys], dtype=np.float32),
        vie_words=np.array(vie_keys, dtype=object),
        vie_centroids=np.stack([vie_stats[w]["centroid"] for w in vie_keys], axis=0).astype(np.float16),
        vie_mean_raw=np.stack([vie_stats[w]["mean_raw"] for w in vie_keys], axis=0).astype(np.float16),
        vie_dispersion=np.array([vie_stats[w]["dispersion"] for w in vie_keys], dtype=np.float32),
    )

    # 5. Save usage-level float16 embeddings for case-study words (for Step 5 UMAP sense clustering)
    usage_payload = {}
    for w, arr in kor_saved_usages.items():
        usage_payload[f"kor__{w}"] = arr
    for w, arr in vie_saved_usages.items():
        usage_payload[f"vie__{w}"] = arr
    np.savez_compressed(usages_path, **usage_payload)

    elapsed = time.time() - t0
    meta = {
        "model_key": model_key,
        "hf_id": cfg["hf_id"],
        "mode": cfg["mode"],
        "mock_mode": mock_mode,
        "device": device,
        "fp16": use_fp16,
        "batch_size": bs,
        "k_nn": k_nn,
        "n_pairs": int(len(active_df)),
        "kor_contexts": len(kor_records),
        "vie_contexts": len(vie_records),
        "kor_encoding_info": kor_enc_info,
        "vie_encoding_info": vie_enc_info,
        "mean_d_global": round(float(metrics["d_global"].mean()), 4),
        "mean_apd": round(float(metrics["apd"].mean()), 4),
        "mean_d_local_jaccard": round(float(metrics["d_local_jaccard"].mean()), 4),
        "mean_d_local_rbo": round(float(metrics["d_local_rbo"].mean()), 4),
        "mean_disp_kor": round(float(metrics["disp_kor"].mean()), 4),
        "mean_disp_vie": round(float(metrics["disp_vie"].mean()), 4),
        "elapsed_seconds": round(elapsed, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {scores_path} & {centroids_path} in {elapsed:.1f}s", flush=True)
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Step 4 Multilingual Embedding & Drift Scoring")
    parser.add_argument("--data-dir", type=Path, default=Path("data_processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("data_processed/step4_models"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["labse", "bge_m3", "xlmr_large"],
        choices=list(MODEL_REGISTRY.keys()),
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--k-nn", type=int, default=25)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=None, help="Optional subset for quick smoke tests")
    parser.add_argument("--mock", action="store_true", help="Run deterministic mock encoder for local verification")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    use_fp16 = (device == "cuda") and (not args.no_fp16)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    active_df = pd.read_csv(args.data_dir / "active_cognates.csv")
    if args.max_pairs is not None:
        # Always include benchmark pairs in subset smoke test
        bench_mask = active_df["kor_word"].isin(BENCHMARK_KOR_WORDS)
        bench_df = active_df[bench_mask]
        rest_df = active_df[~bench_mask].head(max(0, args.max_pairs - len(bench_df)))
        active_df = pd.concat([bench_df, rest_df], ignore_index=True).drop_duplicates("cognate_id")
        print(f"[SUBSET MODE] Running on {len(active_df)} pairs (including benchmarks).", flush=True)

    kor_words = set(active_df["kor_word"].unique())
    vie_words = set(active_df["vie_word"].unique())

    print("[LOAD] Loading context JSONL files...", flush=True)
    kor_records = load_contexts(args.data_dir / "contexts_kor.jsonl", kor_words)
    vie_records = load_contexts(args.data_dir / "contexts_vie.jsonl", vie_words)
    print(f"[LOAD] Loaded {len(kor_records):,} Korean & {len(vie_records):,} Vietnamese contexts.", flush=True)

    for m_key in args.models:
        run_single_model(
            model_key=m_key,
            active_df=active_df,
            kor_records=kor_records,
            vie_records=vie_records,
            out_dir=args.out_dir,
            device=device,
            use_fp16=use_fp16,
            batch_size=args.batch_size,
            k_nn=args.k_nn,
            force=args.force,
            mock_mode=args.mock,
        )


if __name__ == "__main__":
    main()
