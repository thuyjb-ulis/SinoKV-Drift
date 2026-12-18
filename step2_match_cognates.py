"""
Step 2 Pipeline: Dictionary Cleaning, Unicode Hanja Normalization, and Bidirectional Cognate Matching (AB-AB & AB-BA).

Inputs:
  - data_raw/01_nikl_stdict/*.xml
  - data_raw/02_kaikki_vietnamese/kaikki.org-dictionary-Vietnamese.jsonl.gz
  - data_raw/02_kaikki_vietnamese/kaikki.org-dictionary-TiengViet-viwiktionary.jsonl.gz
  - data_raw/02_kaikki_vietnamese/Unihan/

Outputs (data_processed/):
  - nikl_sinokorean_2syl.csv
  - kaikki_sinoviet_2syl.csv
  - cognate_candidates.csv  (Step 2 Checkpoint deliverable)
  - step2_summary_report.json
"""

import csv
import gzip
import json
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pandas as pd

from hanja_normalizer import (
    CJK_CHAR_RE,
    UnihanNormalizer,
    normalize_vi_orthography,
)

HANGUL_2SYL_RE = re.compile(r"^[\uAC00-\uD7A3]{2}$")
NIKL_CLEAN_WORD_RE = re.compile(r"[-^0-9\s]")
VI_WORD_2SYL_RE = re.compile(
    r"^[a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]+ "
    r"[a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]+$"
)
SINO_FROM_RE = re.compile(
    r"Sino-Vietnamese (?:word from|reading of)\s+([\u4E00-\u9FFF\u3400-\u4DBF\uF900-\uFAFF]{2})"
)


def extract_nikl_sinokorean(nikl_dir: Path, norm: UnihanNormalizer) -> pd.DataFrame:
    """Extract disyllabic Sino-Korean lexicon from all NIKL stdict XML files."""
    t0 = time.time()
    xml_files = sorted(nikl_dir.glob("*.xml"))
    print(f"[NIKL] Parsing {len(xml_files)} XML files...", flush=True)

    # First pass tracks both 2-syllable Sino-Korean entries AND <2syl>하다 verbs/adjectives
    hada_verbs: set[str] = set()
    hada_adjs: set[str] = set()
    records = defaultdict(
        lambda: {
            "hanja_raw_set": set(),
            "pos_set": set(),
            "sense_count": 0,
            "target_codes": [],
            "sample_def": "",
            "word_units": set(),
        }
    )

    total_xml_items = 0
    for xp in xml_files:
        with open(xp, "rb") as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag != "item":
                    continue
                total_xml_items += 1
                wi = elem.find("word_info")
                if wi is None:
                    elem.clear()
                    continue

                raw_word = (wi.findtext("word") or "").strip()
                clean_word = unicodedata.normalize("NFC", NIKL_CLEAN_WORD_RE.sub("", raw_word))
                pos_list = [
                    (p.text or "").strip()
                    for p in wi.findall(".//pos_info/pos")
                    if (p.text or "").strip()
                ]

                # Track <2-syl>하다 verbs & adjectives for POS enrichment
                if clean_word.endswith("하다") and len(clean_word) == 4:
                    stem = clean_word[:2]
                    if HANGUL_2SYL_RE.match(stem):
                        if "동사" in pos_list:
                            hada_verbs.add(stem)
                        if "형용사" in pos_list:
                            hada_adjs.add(stem)

                word_type = (wi.findtext("word_type") or "").strip()
                if word_type != "한자어" or not HANGUL_2SYL_RE.match(clean_word):
                    elem.clear()
                    continue

                # Parse <original_language_info>, splitting parallel Hanja spellings on '/(병기)'
                groups: list[list[str]] = [[]]
                for orig_info in wi.findall("original_language_info"):
                    lang_type = (orig_info.findtext("language_type") or "").strip()
                    orig_text = (orig_info.findtext("original_language") or "").strip()
                    if lang_type == "/(병기)" or orig_text == "/":
                        groups.append([])
                    elif orig_text and ("한자" in lang_type or CJK_CHAR_RE.search(orig_text)):
                        groups[-1].append(orig_text)

                senses = wi.findall(".//sense_info")
                sense_count = len(senses)
                first_def = ""
                if senses:
                    first_def = (senses[0].findtext("definition") or "").strip()
                    first_def = re.sub(r"\s+", " ", first_def)[:160]
                target_code = (elem.findtext("target_code") or "").strip()
                word_unit = (wi.findtext("word_unit") or "").strip()

                for grp in groups:
                    raw_hanja = "".join(CJK_CHAR_RE.findall("".join(grp)))
                    if len(raw_hanja) != 2:
                        continue
                    hanja_canon = norm.normalize_hanja(raw_hanja)
                    if not norm.is_valid_cjk2(hanja_canon):
                        continue

                    rec = records[(clean_word, hanja_canon)]
                    rec["hanja_raw_set"].add(raw_hanja)
                    for p in pos_list:
                        if p != "품사 없음":
                            rec["pos_set"].add(p)
                    rec["sense_count"] += sense_count
                    if target_code and len(rec["target_codes"]) < 5:
                        rec["target_codes"].append(target_code)
                    if not rec["sample_def"] and first_def:
                        rec["sample_def"] = first_def
                    if word_unit:
                        rec["word_units"].add(word_unit)

                elem.clear()

    # Compute homophony count per 2-syllable Hangul word (distinct canonical Hanja)
    homophones_by_word: dict[str, set[str]] = defaultdict(set)
    for kor_word, hanja_canon in records.keys():
        homophones_by_word[kor_word].add(hanja_canon)

    rows = []
    for (kor_word, hanja_canon), rec in sorted(records.items()):
        # Exclude bound roots that have NO valid POS and NO -하다 verb/adj form
        has_v = int(kor_word in hada_verbs)
        has_a = int(kor_word in hada_adjs)
        pos_sorted = sorted(rec["pos_set"])
        if not pos_sorted and not has_v and not has_a:
            continue

        # Assign standardized macro POS
        if "명사" in pos_sorted:
            if has_v and not has_a:
                pos_macro = "N/V-hada"
            elif has_a and not has_v:
                pos_macro = "N/Adj-hada"
            elif has_v and has_a:
                pos_macro = "N/V-Adj-hada"
            else:
                pos_macro = "N"
        elif "부사" in pos_sorted:
            pos_macro = "Adv"
        elif "관형사" in pos_sorted:
            pos_macro = "Det"
        elif has_v:
            pos_macro = "V-hada"
        elif has_a:
            pos_macro = "Adj-hada"
        else:
            pos_macro = "Other"

        rows.append(
            {
                "kor_word": kor_word,
                "hanja_canon": hanja_canon,
                "hanja_kor_raw": "|".join(sorted(rec["hanja_raw_set"])),
                "kor_pos": "|".join(pos_sorted) if pos_sorted else "품사 없음",
                "kor_pos_macro": pos_macro,
                "kor_has_hada_verb": has_v,
                "kor_has_hada_adj": has_a,
                "kor_sense_count": rec["sense_count"],
                "kor_homophone_count": len(homophones_by_word[kor_word]),
                "kor_nikl_codes": "|".join(rec["target_codes"]),
                "kor_sample_def": rec["sample_def"],
            }
        )

    df = pd.DataFrame(rows)
    print(
        f"[NIKL] Parsed {total_xml_items:,} XML items in {time.time() - t0:.1f}s -> "
        f"{len(df):,} unique (kor_word, hanja_canon) disyllabic Sino-Korean pairs "
        f"({df['kor_word'].nunique():,} unique Hangul forms, {df['hanja_canon'].nunique():,} unique Hanja2).",
        flush=True,
    )
    return df


def load_viwiktionary_senses(viwikt_path: Path) -> dict[str, dict]:
    """Load Vietnamese sense counts and POS from vi.wiktionary Kaikki dump (excluding proper nouns)."""
    stats = defaultdict(lambda: {"senses": 0, "pos": set()})
    with gzip.open(viwikt_path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if (obj.get("pos") or "").strip() == "name":
                continue
            w_raw = (obj.get("word") or "").strip()
            if w_raw != w_raw.lower():
                continue
            w_norm = normalize_vi_orthography(w_raw)
            if not VI_WORD_2SYL_RE.match(w_norm):
                continue
            stats[w_norm]["senses"] += len(obj.get("senses") or [])
            if obj.get("pos"):
                stats[w_norm]["pos"].add(obj["pos"])
    return stats


def load_kaikki_single_char_hv(enwikt_path: Path) -> dict[str, set[str]]:
    """Extract single-character Sino-Vietnamese readings from Kaikki en.wiktionary to supplement Unihan."""
    char_to_vi: dict[str, set[str]] = defaultdict(set)
    with gzip.open(enwikt_path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            w = (obj.get("word") or "").strip()
            if w != w.lower() or " " in w or not w:
                continue
            for t in obj.get("etymology_templates") or []:
                if t.get("name") in ("vi-etym-sino", "sino-vietnamese reading of", "vi-readings"):
                    a1 = str((t.get("args") or {}).get("1", ""))
                    for ch in re.findall(r"[\u4E00-\u9FFF]", a1):
                        char_to_vi[ch].add(w)
    return char_to_vi


def extract_hanja_from_vi_etymology(obj: dict) -> tuple[list[str], str, bool]:
    """
    Extract candidate 2-character Hanja strings from a Kaikki en.wiktionary Vietnamese entry.
    Returns (hanja_candidates, extraction_tier, is_wasei_kango_wikt).
    """
    etpls = obj.get("etymology_templates") or []
    is_wasei_ja = False
    for t in etpls:
        name = t.get("name", "")
        args = t.get("args") or {}
        if name in ("bor", "der", "obor", "lbor", "cal", "sl") and args.get("2") in ("ja", "jpn"):
            is_wasei_ja = True

    # Tier 1: explicit vi-etym-sino / vi-sinoe / sino-vietnamese reading of
    tier1: list[str] = []
    for t in etpls:
        tname = t.get("name", "")
        if tname not in ("vi-etym-sino", "vi-sinoe", "sino-vietnamese reading of"):
            continue
        args = t.get("args") or {}
        exp = t.get("expansion") or ""

        # Check expansion first: "Sino-Vietnamese word from 功夫, composed of ..."
        m = SINO_FROM_RE.search(exp)
        if m:
            tier1.append(m.group(1))
            continue

        # Check direct args['1']
        a1 = "".join(CJK_CHAR_RE.findall(str(args.get("1", ""))))
        if len(a1) == 2:
            tier1.append(a1)
            continue

        # Check decomposed args['1'] + args['3'] (e.g. vi-etym-sino|功|gloss|夫|gloss)
        a3 = "".join(CJK_CHAR_RE.findall(str(args.get("3", ""))))
        if len(a1) == 1 and len(a3) == 1:
            tier1.append(a1 + a3)
            continue

        # Fallback: first 2 CJK chars in expansion
        chars = CJK_CHAR_RE.findall(exp)
        if len(chars) == 2:
            tier1.append("".join(chars))

    if tier1:
        return tier1, "tier1_vi_etym_sino", is_wasei_ja

    # Tier 1b: explicit "Sino-Vietnamese word from XX" in etymology_text even without template
    etym_text = obj.get("etymology_text") or ""
    m_txt = SINO_FROM_RE.search(etym_text)
    if m_txt:
        return [m_txt.group(1)], "tier1_vi_etym_text", is_wasei_ja

    # Tier 2: forms[CJK] (will be strictly filtered by Unihan kVietnamese in caller to reject Chữ Nôm!)
    tier2: list[str] = []
    for fm in obj.get("forms") or []:
        tags = fm.get("tags") or []
        if "CJK" in tags:
            han = "".join(CJK_CHAR_RE.findall(fm.get("form") or ""))
            if len(han) == 2:
                tier2.append(han)
    if tier2:
        return tier2, "tier2_cjk_form_unihan_verified", is_wasei_ja

    return [], "", is_wasei_ja


def extract_kaikki_sinoviet(
    enwikt_path: Path, viwikt_path: Path, norm: UnihanNormalizer
) -> pd.DataFrame:
    """Extract disyllabic Sino-Vietnamese lexicon from Kaikki en.wiktionary + vi.wiktionary enrichment."""
    t0 = time.time()
    viwikt_stats = load_viwiktionary_senses(viwikt_path)
    print(f"[Kaikki] Loaded {len(viwikt_stats):,} 2-syllable lemmas from vi.wiktionary.", flush=True)

    records = defaultdict(
        lambda: {
            "hanja_raw_set": set(),
            "alt_forms": set(),
            "pos_set": set(),
            "enwikt_senses": 0,
            "tiers": set(),
            "is_wasei_ja": 0,
            "sample_gloss": "",
        }
    )

    rejected_nom_tier2 = 0
    accepted_tier2 = 0

    with gzip.open(enwikt_path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            w_raw = (obj.get("word") or "").strip()
            # Keep standard lowercase common words (skip proper nouns starting with uppercase unless lowercase exists?
            # Wait: check pos != 'name' so we exclude proper nouns like place names / personal names!)
            pos = (obj.get("pos") or "").strip()
            if pos == "name":
                continue
            # Require lowercase headword (excludes proper nouns tagged as noun, e.g. 'Hoa Lang', 'Ngọc Lân')
            if w_raw != w_raw.lower():
                continue

            w_norm = normalize_vi_orthography(w_raw)
            if not VI_WORD_2SYL_RE.match(w_norm):
                continue

            candidates, tier, is_wasei_ja = extract_hanja_from_vi_etymology(obj)
            if not candidates:
                continue

            # Collect alternative Vietnamese spellings (e.g., hoà bình <-> hòa bình)
            alts = {w_raw, w_norm}
            for fm in obj.get("forms") or []:
                if "alternative" in (fm.get("tags") or []):
                    alt_w = unicodedata.normalize("NFC", (fm.get("form") or "").strip().lower())
                    if VI_WORD_2SYL_RE.match(alt_w):
                        alts.add(alt_w)

            senses = obj.get("senses") or []
            gloss = ""
            for s in senses:
                gl = s.get("glosses") or []
                if gl:
                    gloss = re.sub(r"\s+", " ", str(gl[0]))[:160]
                    break

            for raw_han in candidates:
                hanja_canon = norm.normalize_hanja(raw_han)
                if not norm.is_valid_cjk2(hanja_canon):
                    continue

                if tier == "tier2_cjk_form_unihan_verified":
                    # Strict Unihan kVietnamese check eliminates Chữ Nôm completely
                    if not norm.matches_k_vietnamese(w_norm, hanja_canon):
                        rejected_nom_tier2 += 1
                        continue
                    accepted_tier2 += 1

                rec = records[(w_norm, hanja_canon)]
                rec["hanja_raw_set"].add(raw_han)
                rec["alt_forms"].update(alts)
                if pos:
                    rec["pos_set"].add(pos)
                rec["enwikt_senses"] += len(senses)
                rec["tiers"].add(tier)
                if is_wasei_ja:
                    rec["is_wasei_ja"] = 1
                if not rec["sample_gloss"] and gloss:
                    rec["sample_gloss"] = gloss

    homophones_by_word: dict[str, set[str]] = defaultdict(set)
    for vie_word, hanja_canon in records.keys():
        homophones_by_word[vie_word].add(hanja_canon)

    rows = []
    for (vie_word, hanja_canon), rec in sorted(records.items()):
        viw_senses = viwikt_stats.get(vie_word, {}).get("senses", 0)
        enw_senses = rec["enwikt_senses"]
        pos_sorted = sorted(rec["pos_set"])
        if "noun" in pos_sorted and ("verb" in pos_sorted or "adj" in pos_sorted):
            pos_macro = "N/V-Adj"
        elif "noun" in pos_sorted:
            pos_macro = "N"
        elif "verb" in pos_sorted:
            pos_macro = "V"
        elif "adj" in pos_sorted:
            pos_macro = "Adj"
        elif "adv" in pos_sorted:
            pos_macro = "Adv"
        else:
            pos_macro = "Other"

        rows.append(
            {
                "vie_word": vie_word,
                "vie_alt_forms": "|".join(sorted(rec["alt_forms"])),
                "hanja_canon": hanja_canon,
                "hanja_vie_raw": "|".join(sorted(rec["hanja_raw_set"])),
                "vie_pos": "|".join(pos_sorted),
                "vie_pos_macro": pos_macro,
                "vie_sense_count_enwikt": enw_senses,
                "vie_sense_count_viwikt": viw_senses,
                "vie_sense_count": max(enw_senses, viw_senses),
                "vie_homophone_count": len(homophones_by_word[vie_word]),
                "unihan_kviet_match": int(norm.matches_k_vietnamese(vie_word, hanja_canon)),
                "is_wasei_kango_wikt": rec["is_wasei_ja"],
                "vie_source_tier": "|".join(sorted(rec["tiers"])),
                "vie_sample_gloss": rec["sample_gloss"],
            }
        )

    df = pd.DataFrame(rows)
    print(
        f"[Kaikki] Extracted {len(df):,} unique (vie_word, hanja_canon) disyllabic Sino-Vietnamese pairs "
        f"in {time.time() - t0:.1f}s ({df['vie_word'].nunique():,} unique Vie forms, "
        f"{df['hanja_canon'].nunique():,} unique Hanja2; Tier-2 accepted={accepted_tier2}, rejected_Nom={rejected_nom_tier2}).",
        flush=True,
    )
    return df


def match_cognates(df_kor: pd.DataFrame, df_vie: pd.DataFrame) -> pd.DataFrame:
    """Bidirectional matching: AB-AB (forward) and AB-BA (reversed with parallel co-existence control)."""
    kor_hanja_set = set(df_kor["hanja_canon"].unique())
    vie_hanja_set = set(df_vie["hanja_canon"].unique())

    # 1. Forward matches (AB-AB)
    df_ab = pd.merge(
        df_kor,
        df_vie,
        on="hanja_canon",
        how="inner",
    )
    df_ab["hanja_kor_canon"] = df_ab["hanja_canon"]
    df_ab["hanja_vie_canon"] = df_ab["hanja_canon"]
    df_ab["order_type"] = "AB-AB"
    df_ab["is_reversed"] = 0
    df_ab["exists_vie_hanja_in_kor"] = 1
    df_ab["exists_kor_hanja_in_vie"] = 1
    df_ab["parallel_coexistence"] = "exact_match"

    # 2. Reversed matches (AB-BA), excluding reduplicatives (c1 == c2)
    df_kor_nonred = df_kor[df_kor["hanja_canon"].str[0] != df_kor["hanja_canon"].str[1]].copy()
    df_kor_nonred["hanja_rev"] = df_kor_nonred["hanja_canon"].str[1] + df_kor_nonred["hanja_canon"].str[0]

    df_ba = pd.merge(
        df_kor_nonred,
        df_vie,
        left_on="hanja_rev",
        right_on="hanja_canon",
        how="inner",
        suffixes=("_kor", "_vie"),
    )
    df_ba["hanja_kor_canon"] = df_ba["hanja_canon_kor"]
    df_ba["hanja_vie_canon"] = df_ba["hanja_canon_vie"]
    df_ba["hanja_canon"] = df_ba["hanja_kor_canon"] + "/" + df_ba["hanja_vie_canon"]
    df_ba["order_type"] = "AB-BA"
    df_ba["is_reversed"] = 1
    df_ba["exists_vie_hanja_in_kor"] = df_ba["hanja_vie_canon"].isin(kor_hanja_set).astype(int)
    df_ba["exists_kor_hanja_in_vie"] = df_ba["hanja_kor_canon"].isin(vie_hanja_set).astype(int)

    def classify_coex(row):
        ek, ev = row["exists_vie_hanja_in_kor"], row["exists_kor_hanja_in_vie"]
        if ek == 0 and ev == 0:
            return "pure_reversed"
        if ek == 1 and ev == 1:
            return "both_sided_parallel"
        return "one_sided_parallel"

    df_ba["parallel_coexistence"] = df_ba.apply(classify_coex, axis=1)
    df_ba = df_ba.drop(columns=["hanja_canon_kor", "hanja_canon_vie", "hanja_rev"])

    # Control parallel co-existence: exclude 'both_sided_parallel' reversed cross-matches
    # (where BOTH AB and BA exist in BOTH Korean and Vietnamese, so AB-AB already covers both distinct words cleanly!)
    both_sided_count = int((df_ba["parallel_coexistence"] == "both_sided_parallel").sum())
    df_ba_clean = df_ba[df_ba["parallel_coexistence"] != "both_sided_parallel"].copy()

    # Combine AB-AB and controlled AB-BA
    df_all = pd.concat([df_ab, df_ba_clean], ignore_index=True)

    # Flag whether script normalization rescued the match
    def was_script_rescued(row):
        kor_raws = set(str(row["hanja_kor_raw"]).split("|"))
        vie_raws = set(str(row["hanja_vie_raw"]).split("|"))
        if row["is_reversed"] == 0:
            return int(len(kor_raws & vie_raws) == 0)
        vie_rev = {h[1] + h[0] for h in vie_raws if len(h) == 2}
        return int(len(kor_raws & vie_rev) == 0)

    df_all["rescued_by_unicode_norm"] = df_all.apply(was_script_rescued, axis=1)

    # Sort deterministically and assign clean cognate_id
    df_all = df_all.sort_values(
        by=["is_reversed", "hanja_kor_canon", "kor_word", "vie_word"]
    ).reset_index(drop=True)
    df_all.insert(0, "cognate_id", [f"SKV_{i+1:05d}" for i in range(len(df_all))])

    # Order columns cleanly
    cols = [
        "cognate_id",
        "hanja_canon",
        "hanja_kor_canon",
        "hanja_vie_canon",
        "hanja_kor_raw",
        "hanja_vie_raw",
        "order_type",
        "is_reversed",
        "parallel_coexistence",
        "rescued_by_unicode_norm",
        "kor_word",
        "kor_pos",
        "kor_pos_macro",
        "kor_has_hada_verb",
        "kor_has_hada_adj",
        "kor_sense_count",
        "kor_homophone_count",
        "kor_nikl_codes",
        "vie_word",
        "vie_alt_forms",
        "vie_pos",
        "vie_pos_macro",
        "vie_sense_count",
        "vie_sense_count_enwikt",
        "vie_sense_count_viwikt",
        "vie_homophone_count",
        "unihan_kviet_match",
        "is_wasei_kango_wikt",
        "vie_source_tier",
        "kor_sample_def",
        "vie_sample_gloss",
    ]
    df_all = df_all[cols]

    print(
        f"[MATCH] Total cognate candidates: {len(df_all):,} "
        f"(AB-AB: {int((df_all['is_reversed']==0).sum()):,}, "
        f"AB-BA: {int((df_all['is_reversed']==1).sum()):,} "
        f"[pure_reversed={int((df_all['parallel_coexistence']=='pure_reversed').sum()):,}, "
        f"one_sided_parallel={int((df_all['parallel_coexistence']=='one_sided_parallel').sum()):,}; "
        f"excluded both_sided_parallel={both_sided_count:,}], "
        f"rescued_by_unicode_norm={int(df_all['rescued_by_unicode_norm'].sum()):,})",
        flush=True,
    )
    return df_all, both_sided_count


def main():
    out_dir = Path("data_processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    norm = UnihanNormalizer(Path("data_raw/02_kaikki_vietnamese/Unihan"))
    enwikt_path = Path("data_raw/02_kaikki_vietnamese/kaikki.org-dictionary-Vietnamese.jsonl.gz")
    viwikt_path = Path("data_raw/02_kaikki_vietnamese/kaikki.org-dictionary-TiengViet-viwiktionary.jsonl.gz")
    kaikki_1char = load_kaikki_single_char_hv(enwikt_path)
    norm.add_kaikki_readings(kaikki_1char)
    print(f"[Unihan+Kaikki] Supplemented with {len(kaikki_1char):,} single-char Hán–Việt readings.", flush=True)

    df_kor = extract_nikl_sinokorean(Path("data_raw/01_nikl_stdict"), norm)
    df_vie = extract_kaikki_sinoviet(enwikt_path, viwikt_path, norm)

    df_kor.to_csv(out_dir / "nikl_sinokorean_2syl.csv", index=False, encoding="utf-8-sig")
    df_vie.to_csv(out_dir / "kaikki_sinoviet_2syl.csv", index=False, encoding="utf-8-sig")

    df_cand, both_sided_excluded = match_cognates(df_kor, df_vie)
    cand_path = out_dir / "cognate_candidates.csv"
    df_cand.to_csv(cand_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    # Save structured summary report
    summary = {
        "unihan_canonical_mappings": len(norm.canon_map),
        "nikl_sinokorean_2syl_rows": int(len(df_kor)),
        "nikl_unique_hangul": int(df_kor["kor_word"].nunique()),
        "nikl_unique_hanja2": int(df_kor["hanja_canon"].nunique()),
        "kaikki_sinoviet_2syl_rows": int(len(df_vie)),
        "kaikki_unique_vie_words": int(df_vie["vie_word"].nunique()),
        "kaikki_unique_hanja2": int(df_vie["hanja_canon"].nunique()),
        "cognate_candidates_total": int(len(df_cand)),
        "ab_ab_count": int((df_cand["is_reversed"] == 0).sum()),
        "ab_ba_count": int((df_cand["is_reversed"] == 1).sum()),
        "ab_ba_pure_reversed": int((df_cand["parallel_coexistence"] == "pure_reversed").sum()),
        "ab_ba_one_sided_parallel": int((df_cand["parallel_coexistence"] == "one_sided_parallel").sum()),
        "ab_ba_both_sided_excluded": int(both_sided_excluded),
        "rescued_by_unicode_norm": int(df_cand["rescued_by_unicode_norm"].sum()),
        "wasei_kango_flagged": int(df_cand["is_wasei_kango_wikt"].sum()),
        "unihan_kviet_verified_pct": round(100.0 * float(df_cand["unihan_kviet_match"].mean()), 2),
        "kor_pos_macro_dist": df_cand["kor_pos_macro"].value_counts().to_dict(),
        "vie_pos_macro_dist": df_cand["vie_pos_macro"].value_counts().to_dict(),
    }
    (out_dir / "step2_summary_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[SAVED] {cand_path} ({cand_path.stat().st_size / (1024*1024):.2f} MiB)")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
