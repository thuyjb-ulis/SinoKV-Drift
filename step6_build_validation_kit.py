"""
Step 6A: Stratified Random Sampling (n = 350 pairs across 5 drift quintiles, >= 55 AB-BA pairs)
and Generation of Blind Expert Annotation Workbooks (Excel with dropdowns + 3 KO & 3 VI real contexts).

Inputs:
  - data_processed/drift_spectrum_clustered.csv
  - data_processed/contexts_kor.jsonl
  - data_processed/contexts_vie.jsonl

Outputs:
  - data_processed/validation_sample_350_master_key.csv   (UNBLINDED — Researcher only!)
  - data_processed/step6_sampling_summary.json
  - validation_kit/Annotator_1_Blind.xlsx                 (BLIND — Share with Expert 1)
  - validation_kit/Annotator_2_Blind.xlsx                 (BLIND — Share with Expert 2)
  - validation_kit/Annotator_3_Blind.xlsx                 (BLIND — Share with Expert 3)
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
import pandas as pd

CLUSTERED_CSV = Path("data_processed/drift_spectrum_clustered.csv")
CTX_KOR_JSONL = Path("data_processed/contexts_kor.jsonl")
CTX_VIE_JSONL = Path("data_processed/contexts_vie.jsonl")

OUT_MASTER_KEY = Path("data_processed/validation_sample_350_master_key.csv")
OUT_SAMPLING_JSON = Path("data_processed/step6_sampling_summary.json")
KIT_DIR = Path("validation_kit")

N_TOTAL = 350
N_PILOT = 40
MIN_AB_BA = 55  # Exceeds outline minimum (>= 50 AB-BA pairs)
CONTEXTS_PER_LANG = 3
SEED = 42


def highlight_span(sentence: str, cs: int, ce: int, fallback: str) -> str:
    if isinstance(cs, int) and isinstance(ce, int) and 0 <= cs < ce <= len(sentence):
        return sentence[:cs] + "【" + sentence[cs:ce] + "】" + sentence[ce:]
    return sentence


def is_vietnamese_proper_noun_usage(ctx: dict) -> bool:
    """Return True if matched_form has both syllables capitalized (strong proper-noun/title signal)."""
    mf = str(ctx.get("matched_form", "")).strip()
    parts = mf.split()
    return len(parts) == 2 and parts[0][0].isupper() and parts[1][0].isupper()


def pick_diverse_contexts(ctx_list: list[dict], k: int, rng: random.Random, prefer_lowercase_vi: bool = False) -> list[str]:
    """Select k clean, readable, medium-length diverse context sentences with highlighted target spans."""
    if not ctx_list:
        return []
    ideal = [c for c in ctx_list if 12 <= c.get("token_len", 20) <= 45 and c.get("char_start", -1) >= 0]
    if prefer_lowercase_vi:
        # Strongly prefer common-noun/verb/adj lowercase usages over Title-Case proper nouns (e.g. 'Đoan Trang')
        ideal_lc = [c for c in ideal if not is_vietnamese_proper_noun_usage(c)]
        all_lc = [c for c in ctx_list if not is_vietnamese_proper_noun_usage(c) and c.get("char_start", -1) >= 0]
        if len(ideal_lc) >= k:
            pool = ideal_lc
        elif len(all_lc) >= k:
            pool = all_lc
        elif len(all_lc) > 0:
            # Take all available lowercase lexical usages first, then fill remainder from ideal/ctx_list
            chosen = list(all_lc)
            rem = [c for c in (ideal if len(ideal) >= k else ctx_list) if c not in chosen]
            chosen.extend(rng.sample(rem, min(k - len(chosen), len(rem))))
            return [
                f"({i+1}) " + highlight_span(c["sentence"], c.get("char_start", -1), c.get("char_end", -1), c.get("matched_form", ""))
                for i, c in enumerate(chosen[:k])
            ]
        else:
            pool = ideal if len(ideal) >= k else ctx_list
    else:
        pool = ideal if len(ideal) >= k else ctx_list

    chosen = rng.sample(pool, min(k, len(pool)))
    return [
        f"({i+1}) " + highlight_span(c["sentence"], c.get("char_start", -1), c.get("char_end", -1), c.get("matched_form", ""))
        for i, c in enumerate(chosen)
    ]


def stratified_sample_350(df: pd.DataFrame) -> pd.DataFrame:
    """
    Stratified Random Sampling:
      - 5 equal quintiles (Q1..Q5) of ensemble_drift_z -> 70 pairs per quintile (= 350 total)
      - Guarantee >= 55 AB-BA pairs distributed proportionally across quintiles
      - Split into PILOT_40 (8 per quintile, including >= 6 AB-BA) and MAIN_310 (62 per quintile)
      - Randomize display order within PILOT_40 and within MAIN_310 for strict blinding
    """
    rng = np.random.default_rng(SEED)
    df = df.copy()
    df["drift_quintile"] = pd.qcut(
        df["ensemble_drift_z"], q=5, labels=["Q1_Lowest", "Q2_LowMid", "Q3_Mid", "Q4_HighMid", "Q5_Highest"]
    ).astype(str)

    quintiles = ["Q1_Lowest", "Q2_LowMid", "Q3_Mid", "Q4_HighMid", "Q5_Highest"]
    per_q = N_TOTAL // 5  # 70

    # Determine AB-BA quota per quintile (proportional to available AB-BA in each quintile, total = 60 >= 55)
    abba_avail = {q: int(((df["drift_quintile"] == q) & (df["is_reversed"] == 1)).sum()) for q in quintiles}
    total_abba_avail = sum(abba_avail.values())
    target_abba = min(60, total_abba_avail)  # 60 AB-BA pairs (safely above >=50 minimum)

    abba_quota = {}
    for q in quintiles:
        abba_quota[q] = max(4, int(round(target_abba * abba_avail[q] / total_abba_avail)))
        abba_quota[q] = min(abba_quota[q], abba_avail[q])
    # Adjust rounding so total AB-BA quota == target_abba
    while sum(abba_quota.values()) < target_abba:
        for q in reversed(quintiles):
            if abba_quota[q] < abba_avail[q]:
                abba_quota[q] += 1
                if sum(abba_quota.values()) == target_abba:
                    break
    while sum(abba_quota.values()) > target_abba:
        for q in quintiles:
            if abba_quota[q] > 4:
                abba_quota[q] -= 1
                if sum(abba_quota.values()) == target_abba:
                    break

    sampled_parts = []
    for q in quintiles:
        sub_q = df[df["drift_quintile"] == q]
        sub_ba = sub_q[sub_q["is_reversed"] == 1]
        sub_ab = sub_q[sub_q["is_reversed"] == 0]

        n_ba = abba_quota[q]
        n_ab = per_q - n_ba

        pick_ba = sub_ba.sample(n=n_ba, random_state=int(rng.integers(0, 100000)))
        pick_ab = sub_ab.sample(n=n_ab, random_state=int(rng.integers(0, 100000)))
        sampled_parts.extend([pick_ba, pick_ab])

    sample_df = pd.concat(sampled_parts, ignore_index=True)

    # Assign PILOT_40 (8 per quintile, balanced AB-AB / AB-BA) and MAIN_310 (62 per quintile)
    pilot_indices = []
    for q in quintiles:
        sub_q = sample_df[sample_df["drift_quintile"] == q]
        sub_ba = sub_q[sub_q["is_reversed"] == 1]
        sub_ab = sub_q[sub_q["is_reversed"] == 0]
        p_ba = min(2, len(sub_ba))
        p_ab = 8 - p_ba
        pilot_indices.extend(sub_ba.sample(n=p_ba, random_state=SEED + 1).index.tolist())
        pilot_indices.extend(sub_ab.sample(n=p_ab, random_state=SEED + 2).index.tolist())

    sample_df["validation_round"] = "MAIN_310"
    sample_df.loc[pilot_indices, "validation_round"] = "PILOT_40"

    # Shuffle PILOT_40 randomly first, then shuffle MAIN_310 randomly (strict blinding — zero drift ordering!)
    pilot_df = sample_df[sample_df["validation_round"] == "PILOT_40"].sample(frac=1.0, random_state=SEED + 10)
    main_df = sample_df[sample_df["validation_round"] == "MAIN_310"].sample(frac=1.0, random_state=SEED + 20)
    final_df = pd.concat([pilot_df, main_df], ignore_index=True)
    final_df.insert(0, "sample_id", [f"VAL_{i+1:03d}" for i in range(len(final_df))])
    return final_df


def build_blind_workbook(sample_df: pd.DataFrame, out_path: Path, annotator_name: str):
    """Create a polished, strictly blind Excel workbook with dropdown validation and instructions sheet."""
    wb = openpyxl.Workbook()

    # Sheet 1: Quick Guide (Huong_dan_Cham)
    ws_guide = wb.active
    ws_guide.title = "Huong_dan_Cham"
    guide_rows = [
        ["HƯỚNG DẪN CHẤM CHUẨN VÀNG SONG NGỮ HÀN–VIỆT — CODEBOOK v2.0 (CHUYÊN GIA NGƯỜI THẬT)"],
        [f"Chuyên gia: {annotator_name} | Tổng số cặp: 350 (PILOT_40 hiệu chỉnh + MAIN_310 chính thức) | Chấm ĐỘC LẬP & MÙ"],
        [""],
        ["NGUYÊN TẮC CỐT LÕI (CODEBOOK v2.0 — ĐÃ HIỆU CHỈNH)"],
        ["1. Chấm theo NGỮ NGHĨA SỬ DỤNG ĐƯƠNG ĐẠI trong 3 câu báo chí Hàn & 3 câu báo chí Việt đi kèm (từ nằm trong 【...】)."],
        ["2. Cột chữ Hán & định nghĩa in kèm là của mục từ đồng nguyên được khớp; nếu 3 câu báo chí Hàn rơi vào từ đồng âm khác Hán (VD: 인상 引上 thay vì 印象, 역사 歷史 thay vì 曆事) thì ĐÓ KHÔNG PHẢI LỖI DỮ LIỆU mà là va chạm đồng âm (mã 5)."],
        ["3. Chấm xong 40 dòng đầu (PILOT_40) trước để đối chiếu hiệu chỉnh, sau đó chấm tiếp 310 dòng MAIN_310. Chỉ điền 4 cột nền VÀNG NHẠT."],
        [""],
        ["THANG ĐIỂM CHÍNH ('durel_score' — SemEval DURel 4 mức + N/A Tên riêng)"],
        ["4 - Đồng nghĩa hoàn toàn", "Trùng khớp nghĩa sử dụng đương đại ở CẢ HAI CHIỀU (Hàn->Việt VÀ Việt->Hàn, >=5/6 câu tự nhiên). LƯU Ý v2.0: Cặp đảo AB–BA đồng nghĩa (회수/thu hồi, 질병/bệnh tật, 평화/hòa bình) VẪN CHẤM 4!"],
        ["3 - Gần nghĩa / Lệch nhẹ", "Cùng lõi nghĩa chính nhưng khác nhẹ sắc thái/ngữ vực/phạm vi ở 1 chiều (VD: 거주/cư trú, 성당/thánh đường), HOẶC có đúng 1/3 câu Hàn là đồng âm khác Hán (2/3 câu còn lại vẫn đồng nghĩa hoàn toàn như 인도/nhân đạo)."],
        ["2 - Liên quan xa / Chuyển trường", "Chuyển trường nghĩa rõ rệt (학문/học vấn, 회사/xã hội), HOẶC có 2/3 câu Hàn là đồng âm khác Hán, HOẶC 1/3 câu đồng âm + 2/3 câu còn lại đã lệch trường nghĩa (지도/chỉ đạo)."],
        ["1 - Hoàn toàn khác nghĩa (Bạn giả)", "Nghĩa sử dụng 3/3 câu hoàn toàn khác biệt (방문/phỏng vấn), HOẶC 3/3 câu Hàn rơi trọn vào từ đồng âm khác Hán (인상 引上/ấn tượng, 역사 歷史/lịch sự, 경선 競選/kinh tuyến)."],
        ["N/A - Nhiễu tên riêng (3/3 câu là tên riêng)", "CHỈ dùng khi cả 3/3 câu của một ngôn ngữ đều là tên riêng công ty/địa danh/tên người (không có cách dùng từ vựng chung nào, VD: 3/3 câu Việt là 'Công ty TNHH Chí Thành' hoặc 'tỉnh Hải Dương')."],
        [""],
        ["CÂY THỨ TỰ ƯU TIÊN CỐ ĐỊNH CHO CỘT 'mechanism_blank1999' (Gặp điều kiện nào trước chọn mã đó)"],
        ["(1) 7_Proper_Noun_Noise_Ten_rieng", "Khi durel_score = N/A (3/3 câu là tên riêng/địa danh)."],
        ["(2) 0_No_Shift", "Khi durel_score = 4 (đồng nghĩa hoàn toàn cả 2 chiều, kể cả AB–BA)."],
        ["(3) 5_Homophony_Collision_Dong_am_Han", "Khi đồng âm khác chữ Hán ở tiếng Hàn xuất hiện >= 1/3 câu và kéo giảm điểm."],
        ["(4) 6_Order_Reversal_Shift_AB_BA", "Khi cặp AB–BA có khác biệt nghĩa gắn với cấu trúc đảo hình vị (VD: 회사 會社 vs xã hội 社會)."],
        ["(5) 3_Metaphor_Metonymy_Chuyen_truong", "Chuyển sang trường nghĩa/hành vi mới do ẩn dụ, hoán dụ hoặc cố định hóa (VD: 방문/phỏng vấn)."],
        ["(6) 1_Narrowing_Thu_hep / 2_Broadening_Mo_rong", "So với nghĩa Hán cổ gốc: một bên thu hẹp chuyên biệt -> 1_Narrowing; một bên mở rộng phái sinh mới -> 2_Broadening (ghi chiều KO<VI hoặc VI<KO ở cột notes)."],
        ["(7) 4_Register_Connotation_Sac_thai", "Lõi nghĩa giống nhưng khác ngữ vực hành chính/đời thường hoặc sắc thái tích cực/tiêu cực (VD: 거주/cư trú)."],
    ]
    title_font = Font(name="Segoe UI", size=12, bold=True, color="0F172A")
    sec_font = Font(name="Segoe UI", size=10.5, bold=True, color="0F766E")
    bold_font = Font(name="Segoe UI", size=10, bold=True, color="1E293B")
    body_font = Font(name="Segoe UI", size=10, color="1E293B")

    for r_idx, row in enumerate(guide_rows, 1):
        for c_idx, val in enumerate(row, 1):
            cell = ws_guide.cell(row=r_idx, column=c_idx, value=val)
            if r_idx == 1:
                cell.font = title_font
            elif r_idx in (4, 9, 16):
                cell.font = sec_font
            elif c_idx == 1 and len(row) == 2:
                cell.font = bold_font
            else:
                cell.font = body_font
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws_guide.column_dimensions["A"].width = 46
    ws_guide.column_dimensions["B"].width = 92

    # Sheet 2: Blind Annotation Table (Cham_Diem_350)
    ws = wb.create_sheet(title="Cham_Diem_350")
    headers = [
        "sample_id",
        "validation_round",
        "hanja_kor",
        "hanja_vie",
        "kor_word",
        "kor_pos",
        "kor_dict_def_sample",
        "kor_contexts_3_sentences",
        "vie_word",
        "vie_pos",
        "vie_dict_gloss_sample",
        "vie_contexts_3_sentences",
        "durel_score",
        "mechanism_blank1999",
        "confidence",
        "annotator_notes",
    ]

    header_fill = PatternFill("solid", fgColor="0F172A")
    input_header_fill = PatternFill("solid", fgColor="B45309")
    input_cell_fill = PatternFill("solid", fgColor="FEF9C3")
    pilot_fill = PatternFill("solid", fgColor="EFF6FF")
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for c_idx, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c_idx, value=h)
        cell.font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
        cell.fill = input_header_fill if c_idx >= 13 else header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws.row_dimensions[1].height = 28

    for r_idx, (_, r) in enumerate(sample_df.iterrows(), 2):
        vals = [
            r["sample_id"],
            r["validation_round"],
            r["hanja_kor_canon"],
            r["hanja_vie_canon"],
            r["kor_word"],
            r["kor_pos"],
            str(r["kor_sample_def"]) if pd.notna(r["kor_sample_def"]) else "",
            r["kor_contexts_sample"],
            r["vie_word"],
            r["vie_pos"],
            str(r["vie_sample_gloss"]) if pd.notna(r["vie_sample_gloss"]) else "",
            r["vie_contexts_sample"],
            "",
            "",
            "",
            "",
        ]
        is_pilot = r["validation_round"] == "PILOT_40"
        for c_idx, val in enumerate(vals, 1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = Font(name="Malgun Gothic" if c_idx in (3, 4, 5, 7, 8) else "Segoe UI", size=9.5, color="0F172A")
            cell.border = border
            if c_idx >= 13:
                cell.fill = input_cell_fill
                cell.alignment = Alignment(horizontal="center" if c_idx < 16 else "left", vertical="top", wrap_text=True)
            else:
                if is_pilot and c_idx <= 2:
                    cell.fill = pilot_fill
                cell.alignment = Alignment(
                    horizontal="center" if c_idx in (1, 2, 3, 4, 5, 6, 9, 10) else "left",
                    vertical="top",
                    wrap_text=True,
                )
        ws.row_dimensions[r_idx].height = 78

    # Column widths
    widths = {
        1: 11, 2: 12, 3: 10, 4: 10, 5: 11, 6: 12, 7: 26, 8: 48,
        9: 15, 10: 12, 11: 24, 12: 48, 13: 32, 14: 34, 15: 13, 16: 26,
    }
    for c_idx, w in widths.items():
        ws.column_dimensions[get_column_letter(c_idx)].width = w

    # Add Excel dropdown data validations for annotator input columns (Codebook v2.0)
    max_row = len(sample_df) + 1
    dv_score = DataValidation(
        type="list",
        formula1='"4 - Đồng nghĩa hoàn toàn,3 - Gần nghĩa / Lệch nhẹ,2 - Liên quan xa / Chuyển trường,1 - Hoàn toàn khác nghĩa (Bạn giả),N/A - Nhiễu tên riêng (3/3 câu là tên riêng)"',
        allow_blank=True,
    )
    dv_mech = DataValidation(
        type="list",
        formula1='"0_No_Shift,1_Narrowing_Thu_hep,2_Broadening_Mo_rong,3_Metaphor_Metonymy_Chuyen_truong,4_Register_Connotation_Sac_thai,5_Homophony_Collision_Dong_am_Han,6_Order_Reversal_Shift_AB_BA,7_Proper_Noun_Noise_Ten_rieng"',
        allow_blank=True,
    )
    dv_conf = DataValidation(type="list", formula1='"High,Medium,Low"', allow_blank=True)

    ws.add_data_validation(dv_score)
    ws.add_data_validation(dv_mech)
    ws.add_data_validation(dv_conf)
    dv_score.add(f"M2:M{max_row}")
    dv_mech.add(f"N2:N{max_row}")
    dv_conf.add(f"O2:O{max_row}")

    ws.freeze_panes = "F2"
    ws.auto_filter.ref = f"A1:P{max_row}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    print(f"[SAVED BLIND EXCEL] {out_path}", flush=True)


def main():
    rng = random.Random(SEED)
    df = pd.read_csv(CLUSTERED_CSV)
    n_pop = len(df)

    # Exact Cochran (1977) check for N = 2,351
    z, p, e_target = 1.96, 0.5, 0.05
    n0 = (z**2 * p * (1 - p)) / (e_target**2)
    n_cochran = math.ceil(n0 / (1 + (n0 - 1) / n_pop))
    actual_e = z * math.sqrt((p * (1 - p) / N_TOTAL) * ((n_pop - N_TOTAL) / (n_pop - 1)))

    sample_df = stratified_sample_350(df)

    # Load contexts strictly for sampled words
    need_kor = set(sample_df["kor_word"].unique())
    need_vie = set(sample_df["vie_word"].unique())

    kor_ctx_map: dict[str, list[dict]] = defaultdict(list)
    with open(CTX_KOR_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj["word"] in need_kor:
                kor_ctx_map[obj["word"]].append(obj)

    vie_ctx_map: dict[str, list[dict]] = defaultdict(list)
    with open(CTX_VIE_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj["word"] in need_vie:
                vie_ctx_map[obj["word"]].append(obj)

    kor_samples, vie_samples = [], []
    for _, r in sample_df.iterrows():
        ks = pick_diverse_contexts(kor_ctx_map[r["kor_word"]], CONTEXTS_PER_LANG, rng, prefer_lowercase_vi=False)
        vs = pick_diverse_contexts(vie_ctx_map[r["vie_word"]], CONTEXTS_PER_LANG, rng, prefer_lowercase_vi=True)
        kor_samples.append("\n".join(ks))
        vie_samples.append("\n".join(vs))

    sample_df["kor_contexts_sample"] = kor_samples
    sample_df["vie_contexts_sample"] = vie_samples

    # Save unblinded master key (researcher only!)
    sample_df.to_csv(OUT_MASTER_KEY, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print(f"[SAVED MASTER KEY] {OUT_MASTER_KEY} ({len(sample_df)} pairs)", flush=True)

    # Build 3 blind human-expert Excel workbooks (Codebook v2.0)
    for idx in (1, 2, 3):
        build_blind_workbook(
            sample_df,
            KIT_DIR / f"Human_Expert_{idx}_Blind_v2.xlsx",
            annotator_name=f"Chuyên gia người thật {idx} (Human Expert {idx})",
        )

    summary = {
        "population_N": n_pop,
        "cochran_min_n_5pct": n_cochran,
        "selected_n": int(len(sample_df)),
        "achieved_margin_of_error_95ci_pct": round(100.0 * actual_e, 2),
        "pilot_n": int((sample_df["validation_round"] == "PILOT_40").sum()),
        "main_n": int((sample_df["validation_round"] == "MAIN_310").sum()),
        "ab_ab_in_sample": int((sample_df["is_reversed"] == 0).sum()),
        "ab_ba_in_sample": int((sample_df["is_reversed"] == 1).sum()),
        "quintile_counts": sample_df["drift_quintile"].value_counts().sort_index().to_dict(),
        "quintile_ab_ba_counts": sample_df[sample_df["is_reversed"] == 1]["drift_quintile"].value_counts().sort_index().to_dict(),
        "gmm3_cluster_counts": sample_df["cluster_gmm3_label"].value_counts().sort_index().to_dict(),
        "seed": SEED,
    }
    OUT_SAMPLING_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[SAMPLING SUMMARY]")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
