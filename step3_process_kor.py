"""
Step 3A: Korean Leipzig 1M Corpus Morphological Analysis (Kiwi), Frequency Counting,
and Deterministic Reservoir Context Sampling (M = 100 per candidate word).

Outputs:
  - data_processed/kor_freq_stats.csv
  - data_processed/kor_reservoir.jsonl.gz
  - data_processed/kor_corpus_meta.json
"""

import gzip
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from kiwipiepy import Kiwi

CORPUS_PATH = Path("data_raw/03_leipzig_kor/kor_news_2022_1M/kor_news_2022_1M-sentences.txt")
CANDIDATES_PATH = Path("data_processed/cognate_candidates.csv")
OUT_FREQ = Path("data_processed/kor_freq_stats.csv")
OUT_RES = Path("data_processed/kor_reservoir.jsonl.gz")
OUT_META = Path("data_processed/kor_corpus_meta.json")

ALLOWED_TAGS = {"NNG", "XR", "MAG", "MM"}
MIN_TOKENS = 8
MAX_TOKENS = 80
RESERVOIR_M = 100
BATCH_SIZE = 10000
SEED = 42

URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
HANGUL_CHAR_RE = re.compile(r"[\uAC00-\uD7A3]")


def is_clean_kor_sentence(sent: str) -> tuple[bool, int]:
    """Filter clean Korean news sentences: 8..80 eojeols, no URLs, >=40% Hangul chars."""
    if URL_RE.search(sent):
        return False, 0
    toks = sent.split()
    n_toks = len(toks)
    if n_toks < MIN_TOKENS or n_toks > MAX_TOKENS:
        return False, n_toks
    non_ws = len(sent) - sent.count(" ")
    if non_ws == 0:
        return False, n_toks
    hangul_cnt = len(HANGUL_CHAR_RE.findall(sent))
    if hangul_cnt / non_ws < 0.40:
        return False, n_toks
    return True, n_toks


def main():
    t0 = time.time()
    rng = random.Random(SEED)

    df_cand = pd.read_csv(CANDIDATES_PATH)
    cand_words = set(df_cand["kor_word"].unique())
    print(f"[KOR] Loaded {len(cand_words):,} unique Sino-Korean candidate headwords.", flush=True)

    kiwi = Kiwi(num_workers=-1)

    token_freq = Counter()
    doc_freq = Counter()
    tag_dist = defaultdict(Counter)
    reservoir: dict[str, list[dict]] = defaultdict(list)

    seen_hashes: set[int] = set()
    total_lines = 0
    clean_sents = 0
    dup_skipped = 0
    filter_skipped = 0

    batch_meta: list[tuple[int, str, int]] = []  # (sent_id, sentence, eojeol_len)

    def process_batch():
        nonlocal batch_meta
        if not batch_meta:
            return
        texts = [x[1] for x in batch_meta]
        results = kiwi.tokenize(texts)
        for (sent_id, sent, eojeol_len), toks in zip(batch_meta, results):
            # Track distinct candidate words appearing in this sentence + first occurrence span
            first_hit_in_sent: dict[str, tuple[str, int, int]] = {}
            for tok in toks:
                form = tok.form
                tag = tok.tag
                if tag in ALLOWED_TAGS and form in cand_words:
                    token_freq[form] += 1
                    tag_dist[form][tag] += 1
                    if form not in first_hit_in_sent:
                        first_hit_in_sent[form] = (tag, tok.start, tok.end)

            # Update doc_freq and reservoir sample (Algorithm R)
            for form, (tag, c_start, c_end) in first_hit_in_sent.items():
                doc_freq[form] += 1
                k = doc_freq[form]
                item = {
                    "word": form,
                    "sent_id": sent_id,
                    "sentence": sent,
                    "matched_form": sent[c_start:c_end],
                    "pos_tag": tag,
                    "char_start": c_start,
                    "char_end": c_end,
                    "token_len": eojeol_len,
                }
                buf = reservoir[form]
                if len(buf) < RESERVOIR_M:
                    buf.append(item)
                else:
                    j = rng.randint(1, k)
                    if j <= RESERVOIR_M:
                        buf[j - 1] = item
        batch_meta = []

    with open(CORPUS_PATH, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            total_lines += 1
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) != 2:
                filter_skipped += 1
                continue
            sid_str, raw_sent = parts
            sent = re.sub(r"\s+", " ", raw_sent).strip()
            ok, n_toks = is_clean_kor_sentence(sent)
            if not ok:
                filter_skipped += 1
                continue
            h = hash(sent)
            if h in seen_hashes:
                dup_skipped += 1
                continue
            seen_hashes.add(h)
            clean_sents += 1
            sid = int(sid_str) if sid_str.isdigit() else total_lines
            batch_meta.append((sid, sent, n_toks))

            if len(batch_meta) >= BATCH_SIZE:
                process_batch()
                if total_lines % 100000 == 0:
                    dt = time.time() - t0
                    active_ge20 = sum(1 for v in token_freq.values() if v >= 20)
                    print(
                        f"  [KOR] {total_lines:,}/1,000,000 lines | clean={clean_sents:,} | "
                        f"f>=20 words={active_ge20:,} | {dt:.1f}s ({total_lines/dt:.0f} lines/s)",
                        flush=True,
                    )

    process_batch()

    # Save frequency stats
    rows = []
    for w in sorted(cand_words):
        td = tag_dist.get(w, Counter())
        top_tag = td.most_common(1)[0][0] if td else ""
        rows.append(
            {
                "kor_word": w,
                "f_kor": int(token_freq.get(w, 0)),
                "doc_freq_kor": int(doc_freq.get(w, 0)),
                "kor_sampled_contexts": len(reservoir.get(w, [])),
                "kor_top_kiwi_tag": top_tag,
                "kor_kiwi_tag_dist": json.dumps(dict(td), ensure_ascii=False),
            }
        )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_FREQ, index=False, encoding="utf-8-sig")

    # Save reservoir contexts
    total_ctx = 0
    with gzip.open(OUT_RES, "wt", encoding="utf-8") as gz:
        for w in sorted(reservoir.keys()):
            for item in reservoir[w]:
                gz.write(json.dumps(item, ensure_ascii=False) + "\n")
                total_ctx += 1

    elapsed = time.time() - t0
    meta = {
        "corpus": str(CORPUS_PATH).replace("\\", "/"),
        "total_lines": total_lines,
        "clean_sentences": clean_sents,
        "duplicates_skipped": dup_skipped,
        "filtered_out": filter_skipped,
        "candidate_words": len(cand_words),
        "words_with_f_ge_1": int((df_out["f_kor"] >= 1).sum()),
        "words_with_f_ge_20": int((df_out["f_kor"] >= 20).sum()),
        "words_with_doc_ge_20": int((df_out["doc_freq_kor"] >= 20).sum()),
        "total_reservoir_contexts": total_ctx,
        "elapsed_seconds": round(elapsed, 2),
    }
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[KOR DONE] Elapsed {elapsed:.1f}s")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
