"""
Step 4 Aggregator & Cross-Model Triangulation Script.

Merges per-model score files (bge_m3, labse, xlmr_large) with active_cognates.csv to produce:
  - data_processed/drift_scores_all_models.csv  (Official Step 4 Checkpoint)
  - data_processed/step4_triangulation_summary.json
  - data_processed/STEP4_REPORT.md
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

MODELS = ["bge_m3", "labse", "xlmr_large"]
BENCHMARK_PAIRS = [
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


def zscore(series: pd.Series) -> pd.Series:
    std = float(series.std(ddof=0))
    if std < 1e-12:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - float(series.mean())) / std


def main():
    parser = argparse.ArgumentParser(description="Aggregate Step 4 multi-model drift scores & triangulation")
    parser.add_argument("--data-dir", type=Path, default=Path("data_processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("data_processed/step4_models"))
    parser.add_argument("--out-csv", type=Path, default=Path("data_processed/drift_scores_all_models.csv"))
    parser.add_argument("--out-json", type=Path, default=Path("data_processed/step4_triangulation_summary.json"))
    parser.add_argument("--out-md", type=Path, default=Path("data_processed/STEP4_REPORT.md"))
    args = parser.parse_args()

    df = pd.read_csv(args.data_dir / "active_cognates.csv")

    available_models = []
    for m in MODELS:
        p = args.models_dir / f"{m}_scores.csv"
        if p.exists():
            dm = pd.read_csv(p)
            df = df.merge(dm, on="cognate_id", how="inner")
            available_models.append(m)
        else:
            print(f"[WARN] Missing model score file: {p}", flush=True)

    assert available_models, "No model score files found!"
    print(f"[MERGE] Merged {len(df):,} cognate pairs across models: {available_models}", flush=True)

    # Standardize per-model Global & Local drift and build ensemble indices
    for m in available_models:
        df[f"{m}_z_d_global"] = zscore(df[f"{m}_d_global"]).round(5)
        df[f"{m}_z_apd"] = zscore(df[f"{m}_apd"]).round(5)
        df[f"{m}_z_d_local_jaccard"] = zscore(df[f"{m}_d_local_jaccard"]).round(5)
        df[f"{m}_z_d_local_rbo"] = zscore(df[f"{m}_d_local_rbo"]).round(5)
        df[f"{m}_composite_z"] = (
            0.5 * df[f"{m}_z_d_global"] + 0.5 * df[f"{m}_z_d_local_rbo"]
        ).round(5)

    # Cross-model ensemble drift index (mean of per-model composite z-scores)
    df["ensemble_z_d_global"] = df[[f"{m}_z_d_global" for m in available_models]].mean(axis=1).round(5)
    df["ensemble_z_d_local"] = df[[f"{m}_z_d_local_rbo" for m in available_models]].mean(axis=1).round(5)
    df["ensemble_drift_z"] = df[[f"{m}_composite_z" for m in available_models]].mean(axis=1).round(5)
    df["ensemble_drift_pct"] = (df["ensemble_drift_z"].rank(pct=True) * 100.0).round(2)

    # Sort by ensemble drift descending (highest false-friend candidates first? Or preserve cognate_id?
    # Keep deterministic cognate_id sort or frequency sort — sort by ensemble_drift_z desc for easy reading!)
    df_out = df.sort_values(by="cognate_id").reset_index(drop=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out_csv, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    print(f"[SAVED] {args.out_csv} ({len(df_out):,} rows, {len(df_out.columns)} columns)", flush=True)

    # Compute Cross-Model Triangulation Correlations (Spearman rho & Pearson r)
    triangulation = {}
    for metric in ["d_global", "apd", "d_local_jaccard", "d_local_rbo", "disp_kor", "sense_min_drift", "composite_z"]:
        triangulation[metric] = {}
        for m1, m2 in combinations(available_models, 2):
            c1, c2 = f"{m1}_{metric}", f"{m2}_{metric}"
            if c1 in df_out.columns and c2 in df_out.columns:
                rho, p_s = spearmanr(df_out[c1], df_out[c2])
                r, p_p = pearsonr(df_out[c1], df_out[c2])
                triangulation[metric][f"{m1}_vs_{m2}"] = {
                    "spearman_rho": round(float(rho), 4),
                    "spearman_p": float(f"{p_s:.3e}"),
                    "pearson_r": round(float(r), 4),
                    "pearson_p": float(f"{p_p:.3e}"),
                }

    # Summary stats per model
    model_stats = {}
    for m in available_models:
        model_stats[m] = {
            "d_global_mean": round(float(df_out[f"{m}_d_global"].mean()), 4),
            "d_global_std": round(float(df_out[f"{m}_d_global"].std()), 4),
            "apd_mean": round(float(df_out[f"{m}_apd"].mean()), 4),
            "d_local_jaccard_mean": round(float(df_out[f"{m}_d_local_jaccard"].mean()), 4),
            "d_local_rbo_mean": round(float(df_out[f"{m}_d_local_rbo"].mean()), 4),
            "knn_overlap_mean": round(float(df_out[f"{m}_knn_overlap_count"].mean()), 2),
            "disp_kor_mean": round(float(df_out[f"{m}_disp_kor"].mean()), 4),
            "disp_vie_mean": round(float(df_out[f"{m}_disp_vie"].mean()), 4),
        }

    # Quick AB-AB vs AB-BA descriptive preview
    ab_ab = df_out[df_out["is_reversed"] == 0]
    ab_ba = df_out[df_out["is_reversed"] == 1]
    order_preview = {
        "n_ab_ab": int(len(ab_ab)),
        "n_ab_ba": int(len(ab_ba)),
        "ensemble_drift_z_ab_ab_mean": round(float(ab_ab["ensemble_drift_z"].mean()), 4),
        "ensemble_drift_z_ab_ba_mean": round(float(ab_ba["ensemble_drift_z"].mean()), 4),
    }

    summary = {
        "n_pairs": int(len(df_out)),
        "models_merged": available_models,
        "model_stats": model_stats,
        "triangulation_correlations": triangulation,
        "ab_ab_vs_ab_ba_preview": order_preview,
    }
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build readable STEP4_REPORT.md
    primary = "bge_m3" if "bge_m3" in available_models else available_models[0]

    tri_lines = [
        "| Thước đo | Cặp mô hình | Spearman $\\rho$ | Pearson $r$ | p-value |",
        "|---|---|---|---|---|",
    ]
    for metric in ["d_global", "apd", "d_local_rbo", "d_local_jaccard", "composite_z"]:
        for pair_key, vals in triangulation.get(metric, {}).items():
            tri_lines.append(
                f"| `{metric}` | `{pair_key}` | **{vals['spearman_rho']:.4f}** | {vals['pearson_r']:.4f} | `{vals['spearman_p']:.2e}` |"
            )

    bench_lines = [
        f"| Mã | Chữ Hán | Loại | Hàn ↔ Việt | `{primary}_d_global` | `{primary}_d_local_rbo` | `{primary}_sense_min` | Ensemble % |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kw, vw in BENCHMARK_PAIRS:
        sub = df_out[(df_out["kor_word"] == kw) & (df_out["vie_word"] == vw)]
        if len(sub) > 0:
            r = sub.iloc[0]
            bench_lines.append(
                f"| `{r['cognate_id']}` | {r['hanja_canon']} | `{r['order_type']}` | "
                f"{kw} ↔ {vw} | {r[f'{primary}_d_global']:.4f} | {r[f'{primary}_d_local_rbo']:.4f} | "
                f"{r[f'{primary}_sense_min_drift']:.4f} | {r['ensemble_drift_pct']:.1f}% |"
            )

    top_true = df_out.nsmallest(15, "ensemble_drift_z")
    true_lines = [
        "| Mã | Chữ Hán | Hàn ↔ Việt | `f_kor` / `f_vie` | Ensemble Z | `d_global` (chính) | k-NN trùng |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in top_true.iterrows():
        true_lines.append(
            f"| `{r['cognate_id']}` | {r['hanja_canon']} | {r['kor_word']} ↔ {r['vie_word']} | "
            f"{r['f_kor']:,} / {r['f_vie']:,} | {r['ensemble_drift_z']:.3f} | "
            f"{r[f'{primary}_d_global']:.4f} | {int(r[f'{primary}_knn_overlap_count'])}/25 |"
        )

    top_false = df_out.nlargest(15, "ensemble_drift_z")
    false_lines = [
        "| Mã | Chữ Hán | Loại | Hàn ↔ Việt | `f_kor` / `f_vie` | Đồng âm Hàn | Ensemble Z | `d_global` (chính) | `sense_min` |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in top_false.iterrows():
        false_lines.append(
            f"| `{r['cognate_id']}` | {r['hanja_canon']} | `{r['order_type']}` | "
            f"{r['kor_word']} ↔ {r['vie_word']} | {r['f_kor']:,} / {r['f_vie']:,} | "
            f"{int(r['kor_homophone_count'])} | {r['ensemble_drift_z']:.3f} | "
            f"{r[f'{primary}_d_global']:.4f} | {r[f'{primary}_sense_min_drift']:.4f} |"
        )

    md = f"""# Báo cáo Checkpoint Bước 4 — Độ lệch nghĩa Đa mô hình (`drift_scores_all_models.csv`)

## 1. Tổng quan tam giác kiểm định 3 mô hình (`N = {len(df_out):,}` cặp)

- **Mô hình đã hợp nhất**: `{", ".join(available_models)}`
- **Thống kê `AB-AB` vs `AB-BA` (Ensemble Drift Z)**: `AB-AB` (n={order_preview['n_ab_ab']:,}, mean={order_preview['ensemble_drift_z_ab_ab_mean']:.4f}) vs `AB-BA` (n={order_preview['n_ab_ba']:,}, mean={order_preview['ensemble_drift_z_ab_ba_mean']:.4f})

### Tương quan liên mô hình (Cross-Model Triangulation)

{chr(10).join(tri_lines)}

## 2. Kết quả trên 9 cặp đối chiếu chuẩn từ đề cương

{chr(10).join(bench_lines)}

## 3. Top 15 Đồng nguyên bền vững nhất (True Cognates — Ensemble Drift thấp nhất)

{chr(10).join(true_lines)}

## 4. Top 15 Ứng viên "Bạn giả" lệch nghĩa mạnh nhất (Highest Ensemble Drift)

{chr(10).join(false_lines)}
"""
    args.out_md.write_text(md, encoding="utf-8")
    print(f"[SAVED] {args.out_json} & {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
