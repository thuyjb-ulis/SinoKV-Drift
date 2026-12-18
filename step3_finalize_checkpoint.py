"""
Step 3C: Merge Korean & Vietnamese Corpus Frequencies, Filter Active Cognates (f_kor >= 20 & f_vie >= 20),
Export Official Checkpoint Files (active_cognates.csv, contexts_kor.jsonl, contexts_vie.jsonl),
Cross-Validate Vietnamese Context Segmentation with PyVi, and Export 100-Sentence Manual Audit Sample & Report.
"""

import csv
import gzip
import json
import math
import multiprocessing as mp
import random
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATES_PATH = Path("data_processed/cognate_candidates.csv")
KOR_FREQ_PATH = Path("data_processed/kor_freq_stats.csv")
VIE_FREQ_PATH = Path("data_processed/vie_freq_stats.csv")
KOR_RES_PATH = Path("data_processed/kor_reservoir.jsonl.gz")
VIE_RES_PATH = Path("data_processed/vie_reservoir.jsonl.gz")
KOR_META_PATH = Path("data_processed/kor_corpus_meta.json")
VIE_META_PATH = Path("data_processed/vie_corpus_meta.json")

OUT_ACTIVE = Path("data_processed/active_cognates.csv")
OUT_CTX_KOR = Path("data_processed/contexts_kor.jsonl")
OUT_CTX_VIE = Path("data_processed/contexts_vie.jsonl")
OUT_AUDIT = Path("data_processed/step3_manual_audit_100.csv")
OUT_SUMMARY = Path("data_processed/step3_summary_report.json")
OUT_REPORT = Path("data_processed/STEP3_REPORT.md")

FREQ_THRESHOLD = 20
SEED = 42
NUM_WORKERS = 7

_PYVI_TOK = None
_SURFACE_TO_CANON_PYVI: dict[str, str] = {}


def _init_pyvi_worker(surface_to_canon: dict[str, str]):
    global _PYVI_TOK, _SURFACE_TO_CANON_PYVI
    _SURFACE_TO_CANON_PYVI = surface_to_canon
    from pyvi import ViTokenizer

    _PYVI_TOK = ViTokenizer.tokenize


def _pyvi_check_batch(batch: list[dict]) -> list[dict]:
    tok_fn = _PYVI_TOK
    s2c = _SURFACE_TO_CANON_PYVI
    out = []
    for item in batch:
        seg = tok_fn(item["sentence"])
        confirmed = False
        target = item["word"]
        for t in seg.split(" "):
            if "_" in t:
                tl = unicodedata.normalize("NFC", t.lower())
                if s2c.get(tl) == target:
                    confirmed = True
                    break
        item["pyvi_confirmed"] = confirmed
        out.append(item)
    return out


def highlight_span(sentence: str, cs: int, ce: int, fallback: str) -> str:
    if isinstance(cs, int) and isinstance(ce, int) and 0 <= cs < ce <= len(sentence):
        return sentence[:cs] + "【" + sentence[cs:ce] + "】" + sentence[ce:]
    return f"[{fallback}] " + sentence


def main():
    t0 = time.time()
    rng = random.Random(SEED)

    df_cand = pd.read_csv(CANDIDATES_PATH)
    df_kf = pd.read_csv(KOR_FREQ_PATH)
    df_vf = pd.read_csv(VIE_FREQ_PATH)
    kor_meta = json.loads(KOR_META_PATH.read_text(encoding="utf-8"))
    vie_meta = json.loads(VIE_META_PATH.read_text(encoding="utf-8"))

    # Merge frequencies
    df = df_cand.merge(df_kf, on="kor_word", how="left").merge(df_vf, on="vie_word", how="left")
    df["f_kor"] = df["f_kor"].fillna(0).astype(int)
    df["doc_freq_kor"] = df["doc_freq_kor"].fillna(0).astype(int)
    df["f_vie"] = df["f_vie"].fillna(0).astype(int)
    df["doc_freq_vie"] = df["doc_freq_vie"].fillna(0).astype(int)

    # Apply empirical threshold f_kor >= 20 AND f_vie >= 20
    df_active = df[(df["f_kor"] >= FREQ_THRESHOLD) & (df["f_vie"] >= FREQ_THRESHOLD)].copy()

    # Compute frequency predictors for Step 6 (Law of Conformity & Frequency Asymmetry)
    df_active["log_f_kor"] = np.log(df_active["f_kor"]).round(4)
    df_active["log_f_vie"] = np.log(df_active["f_vie"]).round(4)
    df_active["log_freq_prod"] = np.log(df_active["f_kor"].astype(float) * df_active["f_vie"].astype(float)).round(4)
    df_active["mean_log_freq"] = (0.5 * (df_active["log_f_kor"] + df_active["log_f_vie"])).round(4)
    df_active["freq_asymmetry"] = np.abs(df_active["log_f_kor"] - df_active["log_f_vie"]).round(4)

    active_kor_words = set(df_active["kor_word"].unique())
    active_vie_words = set(df_active["vie_word"].unique())
    print(
        f"[FILTER] Active cognates (f_kor >= {FREQ_THRESHOLD} & f_vie >= {FREQ_THRESHOLD}): "
        f"{len(df_active):,} / {len(df):,} pairs "
        f"(AB-AB: {int((df_active['is_reversed']==0).sum()):,}, "
        f"AB-BA: {int((df_active['is_reversed']==1).sum()):,}; "
        f"unique kor={len(active_kor_words):,}, unique vie={len(active_vie_words):,})",
        flush=True,
    )

    # 1. Export contexts_kor.jsonl (filtered strictly to active_kor_words)
    kor_contexts_count = 0
    kor_by_word_count = defaultdict(int)
    kor_audit_pool = []
    with gzip.open(KOR_RES_PATH, "rt", encoding="utf-8") as inp, open(
        OUT_CTX_KOR, "w", encoding="utf-8"
    ) as out_f:
        for line in inp:
            obj = json.loads(line)
            if obj["word"] in active_kor_words:
                out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                kor_contexts_count += 1
                kor_by_word_count[obj["word"]] += 1
                # Keep small stratified pool for 50-sentence manual audit
                if len(kor_audit_pool) < 5000 and kor_by_word_count[obj["word"]] <= 2:
                    kor_audit_pool.append(obj)
    print(
        f"[KOR JSONL] Exported {kor_contexts_count:,} contexts across {len(kor_by_word_count):,} active Korean words.",
        flush=True,
    )

    # 2. Load active Vietnamese contexts and run PyVi cross-segmenter validation across 100% of sampled sentences
    from step3_process_vie import build_surface_lookup

    _, surface_to_canon = build_surface_lookup(df_active)
    vie_items = []
    with gzip.open(VIE_RES_PATH, "rt", encoding="utf-8") as inp:
        for line in inp:
            obj = json.loads(line)
            if obj["word"] in active_vie_words:
                vie_items.append(obj)

    print(
        f"[VIE PYVI CROSS-CHECK] Verifying {len(vie_items):,} sampled Vietnamese context sentences with PyVi...",
        flush=True,
    )
    t_pv = time.time()
    batches = [vie_items[i : i + 2000] for i in range(0, len(vie_items), 2000)]
    vie_checked = []
    with mp.Pool(
        processes=NUM_WORKERS,
        initializer=_init_pyvi_worker,
        initargs=(surface_to_canon,),
    ) as pool:
        for b_out in pool.imap(_pyvi_check_batch, batches):
            vie_checked.extend(b_out)

    vie_by_word_total = defaultdict(int)
    vie_by_word_confirmed = defaultdict(int)
    vie_audit_pool = []
    with open(OUT_CTX_VIE, "w", encoding="utf-8") as out_f:
        for obj in vie_checked:
            out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            w = obj["word"]
            vie_by_word_total[w] += 1
            if obj["pyvi_confirmed"]:
                vie_by_word_confirmed[w] += 1
            if len(vie_audit_pool) < 5000 and vie_by_word_total[w] <= 2:
                vie_audit_pool.append(obj)

    total_pyvi_ok = sum(vie_by_word_confirmed.values())
    pyvi_agree_pct = 100.0 * total_pyvi_ok / max(len(vie_checked), 1)
    print(
        f"[VIE JSONL] Exported {len(vie_checked):,} contexts across {len(vie_by_word_total):,} active Vietnamese words "
        f"| PyVi cross-agreement: {pyvi_agree_pct:.2f}% ({total_pyvi_ok:,}/{len(vie_checked):,}) in {time.time() - t_pv:.1f}s.",
        flush=True,
    )

    # Attach PyVi agreement rate per Vietnamese word onto active_cognates.csv
    df_active["vie_pyvi_agreement"] = df_active["vie_word"].map(
        lambda w: round(vie_by_word_confirmed[w] / max(vie_by_word_total[w], 1), 4)
    )
    df_active = df_active.sort_values(by=["log_freq_prod", "cognate_id"], ascending=[False, True]).reset_index(drop=True)
    df_active.to_csv(OUT_ACTIVE, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    # 3. Export 100-sentence manual audit CSV (50 Korean + 50 Vietnamese)
    rng.shuffle(kor_audit_pool)
    rng.shuffle(vie_audit_pool)
    audit_rows = []
    for idx, obj in enumerate(kor_audit_pool[:50], 1):
        audit_rows.append(
            {
                "audit_id": f"AUD_KO_{idx:02d}",
                "lang": "kor",
                "target_word": obj["word"],
                "matched_form": obj["matched_form"],
                "tag_or_pyvi": obj.get("pos_tag", ""),
                "token_len": obj["token_len"],
                "sent_id": obj["sent_id"],
                "highlighted_sentence": highlight_span(
                    obj["sentence"], obj["char_start"], obj["char_end"], obj["matched_form"]
                ),
                "manual_check_ok": "",
                "notes": "",
            }
        )
    for idx, obj in enumerate(vie_audit_pool[:50], 1):
        audit_rows.append(
            {
                "audit_id": f"AUD_VI_{idx:02d}",
                "lang": "vie",
                "target_word": obj["word"],
                "matched_form": obj["matched_form"],
                "tag_or_pyvi": f"pyvi={obj['pyvi_confirmed']}",
                "token_len": obj["token_len"],
                "sent_id": obj["sent_id"],
                "highlighted_sentence": highlight_span(
                    obj["sentence"], obj["char_start"], obj["char_end"], obj["matched_form"]
                ),
                "manual_check_ok": "",
                "notes": "",
            }
        )
    pd.DataFrame(audit_rows).to_csv(OUT_AUDIT, index=False, encoding="utf-8-sig")

    # 4. Benchmark check & summary report
    bench_words = [
        ("경제", "kinh tế"),
        ("사회", "xã hội"),
        ("정신", "tinh thần"),
        ("인상", "ấn tượng"),
        ("방문", "phỏng vấn"),
        ("학문", "học vấn"),
        ("행위", "hành vi"),
        ("평화", "hòa bình"),
        ("소개", "giới thiệu"),
    ]
    bench_lines = [
        "| Mã cặp | Chữ Hán | Loại | Tiếng Hàn (`f_kor` / câu mẫu) | Tiếng Việt (`f_vie` / câu mẫu) | Đồng thuận PyVi |",
        "|---|---|---|---|---|---|",
    ]
    for kw, vw in bench_words:
        sub = df_active[(df_active["kor_word"] == kw) & (df_active["vie_word"] == vw)]
        if len(sub) > 0:
            r = sub.iloc[0]
            bench_lines.append(
                f"| `{r['cognate_id']}` | {r['hanja_canon']} | `{r['order_type']}` | "
                f"{kw} ({r['f_kor']:,} / {r['kor_sampled_contexts']}) | "
                f"{vw} ({r['f_vie']:,} / {r['vie_sampled_contexts']}) | {100*r['vie_pyvi_agreement']:.1f}% |"
            )
        else:
            # Show raw freq from df if dropped
            raw_sub = df[(df["kor_word"] == kw) & (df["vie_word"] == vw)]
            if len(raw_sub) > 0:
                r = raw_sub.iloc[0]
                bench_lines.append(
                    f"| `{r['cognate_id']}` | {r['hanja_canon']} | `{r['order_type']}` | "
                    f"{kw} ({r['f_kor']:,}) | {vw} ({r['f_vie']:,}) | *(dưới ngưỡng 20)* |"
                )

    summary = {
        "freq_threshold": FREQ_THRESHOLD,
        "reservoir_M": 100,
        "kor_corpus_clean_sentences": kor_meta["clean_sentences"],
        "vie_corpus_clean_sentences": vie_meta["clean_sentences"],
        "candidates_input": int(len(df)),
        "active_cognates_total": int(len(df_active)),
        "active_ab_ab": int((df_active["is_reversed"] == 0).sum()),
        "active_ab_ba": int((df_active["is_reversed"] == 1).sum()),
        "active_ab_ba_pure_reversed": int((df_active["parallel_coexistence"] == "pure_reversed").sum()),
        "active_ab_ba_one_sided_parallel": int((df_active["parallel_coexistence"] == "one_sided_parallel").sum()),
        "active_unique_kor_words": len(active_kor_words),
        "active_unique_vie_words": len(active_vie_words),
        "contexts_kor_total": kor_contexts_count,
        "contexts_vie_total": len(vie_checked),
        "contexts_kor_mean_per_word": round(kor_contexts_count / max(len(active_kor_words), 1), 2),
        "contexts_vie_mean_per_word": round(len(vie_checked) / max(len(active_vie_words), 1), 2),
        "vie_underthesea_pyvi_agreement_pct": round(pyvi_agree_pct, 2),
        "active_wasei_kango_flagged": int(df_active["is_wasei_kango_wikt"].sum()),
        "active_rescued_by_unicode_norm": int(df_active["rescued_by_unicode_norm"].sum()),
        "median_f_kor": int(df_active["f_kor"].median()),
        "median_f_vie": int(df_active["f_vie"].median()),
        "files_mb": {
            "active_cognates.csv": round(OUT_ACTIVE.stat().st_size / (1024 * 1024), 2),
            "contexts_kor.jsonl": round(OUT_CTX_KOR.stat().st_size / (1024 * 1024), 2),
            "contexts_vie.jsonl": round(OUT_CTX_VIE.stat().st_size / (1024 * 1024), 2),
        },
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Top 15 highest-frequency active pairs
    top15 = df_active.head(15)
    top15_lines = [
        "| Mã cặp | Chữ Hán | Loại | Tiếng Hàn (`f_kor`) | Tiếng Việt (`f_vie`) | Đồng âm Hàn |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in top15.iterrows():
        top15_lines.append(
            f"| `{r['cognate_id']}` | {r['hanja_canon']} | `{r['order_type']}` | "
            f"{r['kor_word']} ({r['f_kor']:,}) | {r['vie_word']} ({r['f_vie']:,}) | {r['kor_homophone_count']} |"
        )

    # Top 10 highest-frequency AB-BA pairs
    top_abba = df_active[df_active["is_reversed"] == 1].head(10)
    abba_lines = [
        "| Mã cặp | Chữ Hán (Hàn/Việt) | Loại song song | Tiếng Hàn (`f_kor`) | Tiếng Việt (`f_vie`) |",
        "|---|---|---|---|---|",
    ]
    for _, r in top_abba.iterrows():
        abba_lines.append(
            f"| `{r['cognate_id']}` | {r['hanja_canon']} | `{r['parallel_coexistence']}` | "
            f"{r['kor_word']} ({r['f_kor']:,}) | {r['vie_word']} ({r['f_vie']:,}) |"
        )

    report_md = f"""# Báo cáo Checkpoint Bước 3 — Quần thể thực chứng `active_cognates.csv` & Kho câu ngữ cảnh

## 1. Thống kê tổng quan quá trình tách từ & lọc ngưỡng `f >= 20`

| Hạng mục | Số lượng / Giá trị |
|---|---|
| Ngữ liệu tiếng Hàn sạch (`kor_news_2022_1M`, 8–80 eojeols, bỏ trùng) | **{summary['kor_corpus_clean_sentences']:,}** câu |
| Ngữ liệu tiếng Việt sạch (`vie_news_2022_1M`, 8–80 token, bỏ trùng) | **{summary['vie_corpus_clean_sentences']:,}** câu |
| Cặp ứng viên đầu vào từ Bước 2 (`cognate_candidates.csv`) | **{summary['candidates_input']:,}** cặp |
| **Quần thể thực chứng đạt `f_kor >= 20` & `f_vie >= 20` (`active_cognates.csv`)** | **{summary['active_cognates_total']:,}** cặp |
| — Khớp thuận (`AB-AB`, `is_reversed = 0`) | **{summary['active_ab_ab']:,}** cặp ({100*summary['active_ab_ab']/max(summary['active_cognates_total'],1):.1f}%) |
| — Khớp đảo (`AB-BA`, `is_reversed = 1`) | **{summary['active_ab_ba']:,}** cặp ({100*summary['active_ab_ba']/max(summary['active_cognates_total'],1):.1f}%) — gồm **{summary['active_ab_ba_pure_reversed']:,}** `pure_reversed` & **{summary['active_ab_ba_one_sided_parallel']:,}** `one_sided_parallel` |
| Số từ duy nhất phía Hàn / phía Việt | **{summary['active_unique_kor_words']:,}** từ Hàn / **{summary['active_unique_vie_words']:,}** từ Việt |
| Trung vị tần suất thực chứng (`f_kor` / `f_vie`) | **{summary['median_f_kor']:,}** / **{summary['median_f_vie']:,}** |
| Kho câu ngữ cảnh tiếng Hàn (`contexts_kor.jsonl`, `M <= 100`/từ) | **{summary['contexts_kor_total']:,}** câu (trung bình **{summary['contexts_kor_mean_per_word']}** câu/từ; {summary['files_mb']['contexts_kor.jsonl']} MiB) |
| Kho câu ngữ cảnh tiếng Việt (`contexts_vie.jsonl`, `M <= 100`/từ) | **{summary['contexts_vie_total']:,}** câu (trung bình **{summary['contexts_vie_mean_per_word']}** câu/từ; {summary['files_mb']['contexts_vie.jsonl']} MiB) |
| **Tỷ lệ đồng thuận tách từ chéo `Underthesea` ↔ `PyVi`** (trên 100% câu ngữ cảnh tiếng Việt) | **{summary['vie_underthesea_pyvi_agreement_pct']:.2f}%** |
| Số cặp được giải cứu bởi chuẩn hóa Unicode còn lại trong tập thực chứng | **{summary['active_rescued_by_unicode_norm']:,}** cặp |
| Số cặp có nhãn vay mượn Nhật (`Wasei-kango`) trong tập thực chứng | **{summary['active_wasei_kango_flagged']:,}** cặp |

## 2. Xác minh 9 cặp đối chiếu chuẩn từ đề cương

{chr(10).join(bench_lines)}

## 3. Top 15 cặp đồng nguyên tần suất cao nhất

{chr(10).join(top15_lines)}

## 4. Top 10 cặp đảo trật tự (`AB-BA`) tần suất cao nhất

{chr(10).join(abba_lines)}

## 5. Kiểm soát chất lượng tách từ & chuẩn bị cho Bước 4 (GPU Embeddings)
- Mỗi dòng trong `contexts_kor.jsonl` và `contexts_vie.jsonl` lưu kèm `char_start`, `char_end` và `matched_form` chính xác để Bước 4 trích xuất tức thì cả **Contextual Sentence Centroid** (BGE-M3 / LaBSE) lẫn **Target-Token Contextual Embedding** (4 lớp cuối XLM-RoBERTa).
- Đã trích xuất sẵn mẫu kiểm tra thủ công 100 câu ngẫu nhiên (`50` Hàn + `50` Việt có đánh dấu `【từ mục tiêu】` và kết quả đối chiếu `PyVi`) tại `data_processed/step3_manual_audit_100.csv`.
"""
    OUT_REPORT.write_text(report_md, encoding="utf-8")
    print(f"\n[STEP 3 FINALIZED in {time.time() - t0:.1f}s] Saved Checkpoint files:")
    print(f"  - {OUT_ACTIVE} ({summary['files_mb']['active_cognates.csv']} MiB)")
    print(f"  - {OUT_CTX_KOR} ({summary['files_mb']['contexts_kor.jsonl']} MiB)")
    print(f"  - {OUT_CTX_VIE} ({summary['files_mb']['contexts_vie.jsonl']} MiB)")
    print(f"  - {OUT_AUDIT}")
    print(f"  - {OUT_REPORT}")


if __name__ == "__main__":
    main()
