"""
Step 3B: Vietnamese Leipzig 1M Corpus Word Segmentation (Underthesea, 7-worker multiprocessing),
Orthography-Aware Frequency Counting, and Deterministic Reservoir Context Sampling (M = 100 per word).

Outputs:
  - data_processed/vie_freq_stats.csv
  - data_processed/vie_reservoir.jsonl.gz
  - data_processed/vie_corpus_meta.json
"""

import gzip
import json
import multiprocessing as mp
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

CORPUS_PATH = Path("data_raw/04_leipzig_vie/vie_news_2022_1M/vie_news_2022_1M-sentences.txt")
CANDIDATES_PATH = Path("data_processed/cognate_candidates.csv")
OUT_FREQ = Path("data_processed/vie_freq_stats.csv")
OUT_RES = Path("data_processed/vie_reservoir.jsonl.gz")
OUT_META = Path("data_processed/vie_corpus_meta.json")

MIN_TOKENS = 8
MAX_TOKENS = 80
RESERVOIR_M = 100
CHUNK_SIZE = 2000
NUM_WORKERS = 7
SEED = 42

URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
ALPHA_RE = re.compile(r"[A-Za-zÀ-ỹ]")

# Worker globals
_SURFACE_TO_CANON: dict[str, str] = {}
_UTS_TOKENIZE = None


def _init_worker(surface_to_canon: dict[str, str]):
    global _SURFACE_TO_CANON, _UTS_TOKENIZE
    _SURFACE_TO_CANON = surface_to_canon
    from underthesea import word_tokenize

    _UTS_TOKENIZE = word_tokenize


def _find_span(sentence: str, matched_surface_space: str) -> tuple[int, int, str]:
    """Locate exact character offsets of matched_surface_space (case-insensitive) in raw sentence."""
    pattern = r"(?<!\w)" + re.escape(matched_surface_space) + r"(?!\w)"
    m = re.search(pattern, sentence, flags=re.IGNORECASE)
    if m:
        return m.start(), m.end(), sentence[m.start() : m.end()]
    # Fallback: flexible whitespace between syllables
    parts = matched_surface_space.split(" ")
    if len(parts) == 2:
        pat2 = r"(?<!\w)" + re.escape(parts[0]) + r"\s+" + re.escape(parts[1]) + r"(?!\w)"
        m2 = re.search(pat2, sentence, flags=re.IGNORECASE)
        if m2:
            return m2.start(), m2.end(), sentence[m2.start() : m2.end()]
    return -1, -1, matched_surface_space


def _process_chunk(chunk: list[tuple[int, str, int]]):
    """Tokenize a chunk of Vietnamese sentences with Underthesea and return hits."""
    s2c = _SURFACE_TO_CANON
    tok_fn = _UTS_TOKENIZE
    chunk_hits = []

    for sid, sent, n_toks in chunk:
        seg = tok_fn(sent, format="text")
        tokens = seg.split(" ")
        # Count occurrences & record first surface match per canonical vie_word in this sentence
        counts: dict[str, int] = {}
        first_surface: dict[str, str] = {}
        for t in tokens:
            if "_" not in t:
                continue
            tl = unicodedata.normalize("NFC", t.lower())
            canon = s2c.get(tl)
            if canon is not None:
                counts[canon] = counts.get(canon, 0) + 1
                if canon not in first_surface:
                    first_surface[canon] = tl.replace("_", " ")

        if counts:
            hit_list = []
            for canon, cnt in counts.items():
                surf = first_surface[canon]
                cs, ce, raw_match = _find_span(sent, surf)
                hit_list.append((canon, cnt, raw_match, cs, ce))
            chunk_hits.append((sid, sent, n_toks, hit_list))

    return len(chunk), chunk_hits


def is_clean_vie_sentence(sent: str) -> tuple[bool, int]:
    """Filter clean Vietnamese news sentences: 8..80 whitespace tokens, no URLs, >=50% letters."""
    if URL_RE.search(sent):
        return False, 0
    toks = sent.split()
    n_toks = len(toks)
    if n_toks < MIN_TOKENS or n_toks > MAX_TOKENS:
        return False, n_toks
    non_ws = len(sent) - sent.count(" ")
    if non_ws == 0:
        return False, n_toks
    if len(ALPHA_RE.findall(sent)) / non_ws < 0.50:
        return False, n_toks
    return True, n_toks


def build_surface_lookup(df_cand: pd.DataFrame) -> tuple[set[str], dict[str, str]]:
    """Map every underscored orthographic variant (e.g. hòa_bình, hoà_bình) -> canonical vie_word."""
    canon_words = set(df_cand["vie_word"].unique())
    s2c: dict[str, str] = {}
    for _, row in df_cand[["vie_word", "vie_alt_forms"]].drop_duplicates().iterrows():
        cw = unicodedata.normalize("NFC", str(row["vie_word"]).strip().lower())
        s2c[cw.replace(" ", "_")] = cw
        alts = str(row["vie_alt_forms"]) if pd.notna(row["vie_alt_forms"]) else ""
        for a in alts.split("|"):
            a = unicodedata.normalize("NFC", a.strip().lower())
            if a and " " in a:
                s2c[a.replace(" ", "_")] = cw
        # Also auto-add old/new tone-placement swap for oà/òa, oá/óa, uỳ/ùy, uý/úy, oè/òe...
        swaps = [
            ("òa", "oà"), ("óa", "oá"), ("ỏa", "oả"), ("õa", "oã"), ("ọa", "oạ"),
            ("òe", "oè"), ("óe", "oé"), ("ỏe", "oẻ"), ("õe", "oẽ"), ("ọe", "oẹ"),
            ("ùy", "uỳ"), ("úy", "uý"), ("ủy", "uỷ"), ("ũy", "uỹ"), ("ụy", "uỵ"),
        ]
        for new_v, old_v in swaps:
            if new_v in cw:
                s2c[cw.replace(new_v, old_v).replace(" ", "_")] = cw
    return canon_words, s2c


def sentence_chunk_generator(stats_box: dict):
    seen_hashes: set[int] = set()
    chunk = []
    total_lines = 0
    clean_sents = 0
    dup_skipped = 0
    filter_skipped = 0

    with open(CORPUS_PATH, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            total_lines += 1
            parts = line.rstrip("\r\n").split("\t", 1)
            if len(parts) != 2:
                filter_skipped += 1
                continue
            sid_str, raw_sent = parts
            sent = unicodedata.normalize("NFC", re.sub(r"\s+", " ", raw_sent).strip())
            ok, n_toks = is_clean_vie_sentence(sent)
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
            chunk.append((sid, sent, n_toks))
            if len(chunk) >= CHUNK_SIZE:
                yield chunk
                chunk = []
    if chunk:
        yield chunk

    stats_box["total_lines"] = total_lines
    stats_box["clean_sentences"] = clean_sents
    stats_box["duplicates_skipped"] = dup_skipped
    stats_box["filtered_out"] = filter_skipped


def main():
    t0 = time.time()
    rng = random.Random(SEED)

    df_cand = pd.read_csv(CANDIDATES_PATH)
    cand_words, surface_to_canon = build_surface_lookup(df_cand)
    print(
        f"[VIE] Loaded {len(cand_words):,} unique Sino-Vietnamese lemmas "
        f"({len(surface_to_canon):,} orthographic surface forms). Starting {NUM_WORKERS} Underthesea workers...",
        flush=True,
    )

    token_freq = Counter()
    doc_freq = Counter()
    reservoir: dict[str, list[dict]] = defaultdict(list)
    stats_box: dict = {}
    processed_clean = 0

    with mp.Pool(
        processes=NUM_WORKERS,
        initializer=_init_worker,
        initargs=(surface_to_canon,),
    ) as pool:
        for chunk_len, chunk_hits in pool.imap(_process_chunk, sentence_chunk_generator(stats_box)):
            processed_clean += chunk_len
            for sid, sent, n_toks, hit_list in chunk_hits:
                for canon, cnt, raw_match, cs, ce in hit_list:
                    token_freq[canon] += cnt
                    doc_freq[canon] += 1
                    k = doc_freq[canon]
                    item = {
                        "word": canon,
                        "sent_id": sid,
                        "sentence": sent,
                        "matched_form": raw_match,
                        "char_start": cs,
                        "char_end": ce,
                        "token_len": n_toks,
                    }
                    buf = reservoir[canon]
                    if len(buf) < RESERVOIR_M:
                        buf.append(item)
                    else:
                        j = rng.randint(1, k)
                        if j <= RESERVOIR_M:
                            buf[j - 1] = item

            if processed_clean % 100000 < CHUNK_SIZE:
                dt = time.time() - t0
                active_ge20 = sum(1 for v in token_freq.values() if v >= 20)
                print(
                    f"  [VIE] {processed_clean:,} clean sents processed | "
                    f"f>=20 words={active_ge20:,} | {dt:.1f}s ({processed_clean/dt:.0f} sents/s)",
                    flush=True,
                )

    rows = []
    for w in sorted(cand_words):
        rows.append(
            {
                "vie_word": w,
                "f_vie": int(token_freq.get(w, 0)),
                "doc_freq_vie": int(doc_freq.get(w, 0)),
                "vie_sampled_contexts": len(reservoir.get(w, [])),
            }
        )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_FREQ, index=False, encoding="utf-8-sig")

    total_ctx = 0
    with gzip.open(OUT_RES, "wt", encoding="utf-8") as gz:
        for w in sorted(reservoir.keys()):
            for item in reservoir[w]:
                gz.write(json.dumps(item, ensure_ascii=False) + "\n")
                total_ctx += 1

    elapsed = time.time() - t0
    meta = {
        "corpus": str(CORPUS_PATH).replace("\\", "/"),
        "total_lines": stats_box.get("total_lines", 0),
        "clean_sentences": stats_box.get("clean_sentences", processed_clean),
        "duplicates_skipped": stats_box.get("duplicates_skipped", 0),
        "filtered_out": stats_box.get("filtered_out", 0),
        "candidate_words": len(cand_words),
        "orthographic_surface_forms": len(surface_to_canon),
        "words_with_f_ge_1": int((df_out["f_vie"] >= 1).sum()),
        "words_with_f_ge_20": int((df_out["f_vie"] >= 20).sum()),
        "words_with_doc_ge_20": int((df_out["doc_freq_vie"] >= 20).sum()),
        "total_reservoir_contexts": total_ctx,
        "elapsed_seconds": round(elapsed, 2),
    }
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[VIE DONE] Elapsed {elapsed:.1f}s")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
