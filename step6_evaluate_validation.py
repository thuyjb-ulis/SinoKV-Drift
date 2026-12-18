"""
Step 6B: Human Validation Evaluation Pipeline (IAA, Gold Standard Construction, AI-vs-Human Evaluation).

Computes:
  1. Inter-Annotator Agreement (IAA):
     - Krippendorff's alpha (ordinal scale, exact coincidence-matrix formulation — Krippendorff, 2011)
     - Pairwise Quadratic & Linear Weighted Cohen's Kappa (scikit-learn)
     - Inter-annotator Spearman rho, Exact Agreement %, Within-1 Agreement %
     - Automatic export of adjudication queue (|max - min| >= 2)
  2. Gold Standard Dataset (data_processed/gold_validation_350.csv)
  3. AI-vs-Human Validation across all 3 models (BGE-M3, LaBSE, XLM-R-large & Ensemble):
     - Spearman rho (with 95% bootstrap CI & p-value) & Pearson r (testing H5 >= 0.70)
     - Binary False Friend Detection ROC-AUC & PR-AUC (human_mean <= 2.0 and <= 1.5)
     - 3-Class Macro-F1, Weighted-F1, Accuracy & 3x3 Confusion Matrix (GMM C1/C2/C3 vs Human Gold)
     - Subgroup breakdown: AB-AB vs AB-BA, Low vs High Korean Homophony
  4. Publication Figures (300 DPI PNG + Vector PDF in figures/step6/) & STEP6_VALIDATION_REPORT.md
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
from itertools import combinations
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_sinokv"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

MASTER_KEY_CSV = Path("data_processed/validation_sample_350_master_key.csv")


def parse_durel_score(val) -> tuple[float, bool]:
    """
    Parse (score_1_to_4_or_nan, is_proper_noun_na) from dropdown string or numeric cell.
    Handles Codebook v2.0 'N/A - Nhiễu tên riêng ...' cleanly.
    """
    if pd.isna(val):
        return np.nan, False
    s = str(val).strip()
    if s.upper().startswith("N/A") or "nhiễu tên riêng" in s.lower():
        return np.nan, True
    m = re.match(r"^([1-4])\b", s)
    if m:
        return float(m.group(1)), False
    try:
        v = float(s)
        if 1.0 <= v <= 4.0:
            return v, False
    except ValueError:
        pass
    return np.nan, False


def krippendorff_alpha_ordinal(ratings_matrix: np.ndarray) -> float:
    """
    Exact Krippendorff's alpha for ordinal data (Krippendorff, 2011).
    ratings_matrix: shape [n_raters, n_units], with np.nan for missing values.
    """
    mat = np.asarray(ratings_matrix, dtype=np.float64)
    # Collect valid values & sorted ordinal ranks
    valid_vals = mat[~np.isnan(mat)]
    if len(valid_vals) == 0:
        return np.nan
    levels = np.sort(np.unique(valid_vals))
    L = len(levels)
    if L < 2:
        return 1.0
    val_to_idx = {v: i for i, v in enumerate(levels)}

    # Build coincidence matrix O (L x L)
    O = np.zeros((L, L), dtype=np.float64)
    for u in range(mat.shape[1]):
        col = mat[:, u]
        col = col[~np.isnan(col)]
        m_u = len(col)
        if m_u < 2:
            continue
        idxs = [val_to_idx[v] for v in col]
        for i in range(m_u):
            for j in range(m_u):
                if i != j:
                    O[idxs[i], idxs[j]] += 1.0 / (m_u - 1.0)

    n_total = O.sum()
    if n_total <= 0:
        return np.nan
    n_c = O.sum(axis=1)  # marginal frequencies

    # Ordinal metric delta^2(c, k) = (sum_{g=c..k} n_g - (n_c + n_k)/2)^2
    delta_sq = np.zeros((L, L), dtype=np.float64)
    for c in range(L):
        for k in range(L):
            if c == k:
                continue
            lo, hi = (c, k) if c < k else (k, c)
            s_mid = n_c[lo : hi + 1].sum() - 0.5 * (n_c[c] + n_c[k])
            delta_sq[c, k] = s_mid * s_mid

    # Observed & expected disagreement
    Do = float(np.sum(O * delta_sq)) / n_total
    E = np.outer(n_c, n_c) - np.diag(n_c)
    De = float(np.sum(E * delta_sq)) / (n_total * (n_total - 1.0))
    if De <= 1e-12:
        return 1.0
    return float(1.0 - Do / De)


def bootstrap_spearman(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float, float]:
    rho, p_val = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    n = len(x)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r_b, _ = spearmanr(x[idx], y[idx])
        boots[i] = r_b if np.isfinite(r_b) else rho
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(rho), float(p_val), float(lo), float(hi)


def load_annotator_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, sheet_name="Cham_Diem_350")
    else:
        df = pd.read_csv(path)
    parsed = df["durel_score"].apply(parse_durel_score)
    out = pd.DataFrame(
        {
            "sample_id": df["sample_id"].astype(str).str.strip(),
            "score": [p[0] for p in parsed],
            "is_na": [p[1] for p in parsed],
            "mechanism": df["mechanism_blank1999"].fillna("").astype(str).str.strip(),
            "confidence": df["confidence"].fillna("").astype(str).str.strip(),
            "notes": df["annotator_notes"].fillna("").astype(str).str.strip(),
        }
    )
    return out


def human_tier_from_score(mean_score: float) -> tuple[int, str]:
    """Map continuous human DURel mean (1..4) to 3-class tier aligned with GMM C1/C2/C3."""
    if mean_score >= 3.5:
        return 0, "1_True_Cognates"
    if mean_score >= 2.25:
        return 1, "2_Partial_Shift"
    return 2, "3_False_Friends"


def setup_plot_style():
    import matplotlib.font_manager as fm

    arial_uni = Path(r"C:\Windows\Fonts\ARIALUNI.ttf")
    if arial_uni.exists():
        fm.fontManager.addfont(str(arial_uni))
        font_list = ["Arial Unicode MS", "Segoe UI", "Malgun Gothic", "DejaVu Sans"]
    else:
        font_list = ["Segoe UI", "Malgun Gothic", "DejaVu Sans"]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": font_list,
            "axes.unicode_minus": False,
            "axes.edgecolor": "#CBD5E1",
            "grid.color": "#E2E8F0",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def plot_validation_figures(df_gold: pd.DataFrame, model_eval: dict, fig_dir: Path):
    setup_plot_style()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 6.1: ROC Curves (False Friend Detection) + Scatter (Ensemble Drift vs Human DURel)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: ROC curves for y_true = (human_durel_mean <= 2.0)
    ax = axes[0]
    y_ff = (df_gold["human_durel_mean"] <= 2.0).astype(int).to_numpy()
    roc_specs = [
        ("ensemble_drift_z", "3-Model Ensemble (Composite)", "#0F172A", "-", 2.3),
        ("bge_m3_d_global", "BGE-M3 (Global Drift)", "#0F766E", "-", 1.8),
        ("labse_d_global", "LaBSE (Global Drift)", "#D97706", "--", 1.8),
        ("xlmr_large_d_global", "XLM-R-large (Target-Token)", "#BE123C", ":", 1.8),
    ]
    if 0 < y_ff.sum() < len(y_ff):
        for col, label, color, ls, lw in roc_specs:
            scores = df_gold[col].to_numpy(dtype=float)
            fpr, tpr, _ = roc_curve(y_ff, scores)
            auc = roc_auc_score(y_ff, scores)
            ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=0.9)
    ax.set_title("(a) ROC Curves for False Friend Detection (Human DURel ≤ 2.0)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, linestyle=":")
    sns.despine(ax=ax)

    # Right: Scatter + Boxplot of Ensemble Drift Z vs Human DURel Score
    ax2 = axes[1]
    palette = {0: "#0F766E", 1: "#D97706", 2: "#BE123C"}
    rng = np.random.default_rng(42)
    jitter_x = df_gold["human_durel_mean"].to_numpy() + rng.normal(0, 0.06, size=len(df_gold))
    colors = [palette[int(c)] for c in df_gold["cluster_gmm3_id"]]
    ax2.scatter(jitter_x, df_gold["ensemble_drift_z"], c=colors, s=22, alpha=0.65, edgecolors="white", linewidths=0.3)

    # Linear trendline
    m_coef, b_coef = np.polyfit(df_gold["human_durel_mean"], df_gold["ensemble_drift_z"], 1)
    xs = np.linspace(1.0, 4.0, 50)
    ax2.plot(xs, m_coef * xs + b_coef, color="#0F172A", linewidth=1.8, linestyle="--")

    ens_rho = model_eval["ensemble_drift_z"]["spearman_rho_abs"]
    ens_ci = model_eval["ensemble_drift_z"]["spearman_95ci"]
    ax2.text(
        0.96,
        0.95,
        f"|Spearman ρ| = {ens_rho:.4f}\n95% CI [{abs(ens_ci[1]):.3f}, {abs(ens_ci[0]):.3f}]\nN = {len(df_gold)}",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#94A3B8", lw=0.8),
    )
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xticklabels(["1\nFalse Friend", "2\nMajor Shift", "3\nMinor Shift", "4\nTrue Cognate"])
    ax2.set_title("(b) AI Ensemble Drift vs. Human DURel Gold Score")
    ax2.set_xlabel("Human Expert Consensus Score (SemEval DURel 1–4)")
    ax2.set_ylabel("AI Cross-Model Ensemble Drift (Z)")
    ax2.grid(True, linestyle=":")
    sns.despine(ax=ax2)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_1_ai_vs_human_roc_scatter.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(fig_dir / "fig6_1_ai_vs_human_roc_scatter.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 6.2: 3x3 Confusion Matrix (Human Gold 3-Tier vs AI GMM 3-Tier)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    cm = confusion_matrix(df_gold["human_tier_id"], df_gold["cluster_gmm3_id"], labels=[0, 1, 2])
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    annot = np.array([[f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(3)] for i in range(3)])
    tick_labels = ["True Cognate\n(C1)", "Partial Shift\n(C2)", "False Friend\n(C3)"]
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="YlGnBu",
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        cbar_kws={"label": "Row % (Recall per Gold Class)"},
        linewidths=0.8,
        linecolor="white",
        ax=ax,
    )
    ax.set_title("Confusion Matrix: Human Gold Standard vs. Unsupervised GMM (k = 3)")
    ax.set_xlabel("Predicted Unsupervised GMM Cluster")
    ax.set_ylabel("Human Expert Gold Standard Tier")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_2_confusion_matrix.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(fig_dir / "fig6_2_confusion_matrix.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Step 6 Human Validation (IAA + AI-vs-Human + optional 3-Tier LLM)")
    parser.add_argument("--master-key", type=Path, default=MASTER_KEY_CSV)
    parser.add_argument("--annotators", nargs="+", type=Path, required=True, help="2 or 3 completed blind human Excel/CSV files")
    parser.add_argument("--llm-baseline", type=Path, default=None, help="Optional CSV with sample_id & llm_durel_mean for 3-tier comparison")
    parser.add_argument("--round", choices=["all", "pilot", "main"], default="all")
    parser.add_argument("--out-dir", type=Path, default=Path("data_processed"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures/step6"))
    args = parser.parse_args()

    assert len(args.annotators) >= 2, "Need at least 2 independent annotator files to compute IAA."

    master = pd.read_csv(args.master_key)
    if args.round == "pilot":
        master = master[master["validation_round"] == "PILOT_40"].copy()
    elif args.round == "main":
        master = master[master["validation_round"] == "MAIN_310"].copy()

    df = master.copy()
    score_cols = []
    na_cols = []
    mech_cols = []
    for idx, ap in enumerate(args.annotators, 1):
        da = load_annotator_file(ap).rename(
            columns={
                "score": f"r{idx}_score",
                "is_na": f"r{idx}_is_na",
                "mechanism": f"r{idx}_mech",
                "confidence": f"r{idx}_conf",
                "notes": f"r{idx}_notes",
            }
        )
        df = df.merge(da, on="sample_id", how="left")
        score_cols.append(f"r{idx}_score")
        na_cols.append(f"r{idx}_is_na")
        mech_cols.append(f"r{idx}_mech")

    # Separate proper-noun N/A noise (majority of annotators marked N/A) vs lexical-valid rows
    na_votes = df[na_cols].fillna(False).sum(axis=1)
    scored_count = df[score_cols].notna().sum(axis=1)
    answered_count = scored_count + na_votes

    df_answered = df[answered_count >= 2].copy()
    df_answered["is_proper_noun_noise"] = (na_votes.loc[df_answered.index] >= (len(args.annotators) / 2.0)).astype(int)
    n_proper_noise = int(df_answered["is_proper_noun_noise"].sum())

    df_valid = df_answered[(df_answered["is_proper_noun_noise"] == 0) & (scored_count.loc[df_answered.index] >= 2)].copy()
    assert len(df_valid) >= 10, f"Too few lexical annotated rows ({len(df_valid)}). Please complete at least PILOT_40."

    # 1. Compute IAA metrics
    ratings_mat = df_valid[score_cols].to_numpy(dtype=np.float64).T  # [n_raters, n_units]
    alpha_ord = krippendorff_alpha_ordinal(ratings_mat)

    pairwise = {}
    quad_kappas, lin_kappas, rhos_iaa, exact_agrees, within1_agrees = [], [], [], [], []
    for c1, c2 in combinations(score_cols, 2):
        sub = df_valid[[c1, c2]].dropna()
        a, b = sub[c1].astype(int).to_numpy(), sub[c2].astype(int).to_numpy()
        kq = float(cohen_kappa_score(a, b, weights="quadratic"))
        kl = float(cohen_kappa_score(a, b, weights="linear"))
        rho_ab, _ = spearmanr(a, b)
        exact = float(np.mean(a == b))
        w1 = float(np.mean(np.abs(a - b) <= 1))
        pairwise[f"{c1}_vs_{c2}"] = {
            "n_common": int(len(sub)),
            "weighted_kappa_quadratic": round(kq, 4),
            "weighted_kappa_linear": round(kl, 4),
            "spearman_rho": round(float(rho_ab), 4),
            "exact_agreement_pct": round(100.0 * exact, 2),
            "within_1_agreement_pct": round(100.0 * w1, 2),
        }
        quad_kappas.append(kq)
        lin_kappas.append(kl)
        rhos_iaa.append(float(rho_ab))
        exact_agrees.append(exact)
        within1_agrees.append(w1)

    # Adjudication queue: rows with max - min >= 2
    df_valid["rater_spread"] = df_valid[score_cols].max(axis=1) - df_valid[score_cols].min(axis=1)
    df_adj = df_valid[df_valid["rater_spread"] >= 2.0][
        ["sample_id", "cognate_id", "hanja_canon", "kor_word", "vie_word"] + score_cols + mech_cols
    ]
    adj_path = args.out_dir / "adjudication_needed.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_adj.to_csv(adj_path, index=False, encoding="utf-8-sig")

    # 2. Construct Gold Standard consensus
    df_valid["human_durel_mean"] = df_valid[score_cols].mean(axis=1).round(4)
    df_valid["human_durel_median"] = df_valid[score_cols].median(axis=1).round(4)
    tiers = df_valid["human_durel_mean"].apply(human_tier_from_score)
    df_valid["human_tier_id"] = [t[0] for t in tiers]
    df_valid["human_tier_label"] = [t[1] for t in tiers]

    # Consensus mechanism (mode of non-empty tags)
    def consensus_mech(row):
        vals = [row[c] for c in mech_cols if isinstance(row[c], str) and row[c]]
        if not vals:
            return ""
        return pd.Series(vals).mode().iloc[0]

    df_valid["human_mechanism_consensus"] = df_valid.apply(consensus_mech, axis=1)

    # Optional 3-Tier LLM-as-a-Judge baseline comparison (Method A)
    llm_cmp = None
    if args.llm_baseline is not None and args.llm_baseline.exists():
        dl = pd.read_csv(args.llm_baseline)
        llm_col = "llm_durel_mean" if "llm_durel_mean" in dl.columns else ("human_durel_mean" if "human_durel_mean" in dl.columns else None)
        if llm_col:
            df_valid = df_valid.merge(
                dl[["sample_id", llm_col]].rename(columns={llm_col: "llm_judge_mean"}),
                on="sample_id",
                how="left",
            )
            sub_l = df_valid[["human_durel_mean", "llm_judge_mean"]].dropna()
            if len(sub_l) >= 10:
                rho_l, p_l, lo_l, hi_l = bootstrap_spearman(
                    sub_l["llm_judge_mean"].to_numpy(), sub_l["human_durel_mean"].to_numpy()
                )
                y_l_ff = (sub_l["human_durel_mean"].to_numpy() <= 2.0).astype(int)
                auc_l = float(roc_auc_score(y_l_ff, -sub_l["llm_judge_mean"].to_numpy())) if 0 < y_l_ff.sum() < len(y_l_ff) else None
                llm_cmp = {
                    "n_overlap": int(len(sub_l)),
                    "spearman_rho_llm_vs_human": round(rho_l, 4),
                    "spearman_95ci": [round(lo_l, 4), round(hi_l, 4)],
                    "spearman_p": float(f"{p_l:.3e}"),
                    "roc_auc_llm_ff_le2": round(auc_l, 4) if auc_l is not None else None,
                }

    # Combine lexical-valid + flagged proper-noun N/A rows transparently in gold CSV
    df_na_rows = df_answered[df_answered["is_proper_noun_noise"] == 1].copy()
    if len(df_na_rows) > 0:
        df_na_rows["human_tier_id"] = -1
        df_na_rows["human_tier_label"] = "NA_Proper_Noun_Noise"
        df_na_rows["human_mechanism_consensus"] = "7_Proper_Noun_Noise_Ten_rieng"
    df_gold_export = pd.concat([df_valid, df_na_rows], ignore_index=True).sort_values("sample_id")

    gold_path = args.out_dir / (f"gold_validation_{args.round}.csv" if args.round != "all" else "gold_validation_350.csv")
    df_gold_export.to_csv(gold_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    # 3. Evaluate AI Models vs Human Gold Standard
    # Note: higher AI drift = lower human DURel similarity (negative Spearman rho -> report signed AND |rho|)
    eval_cols = [
        "ensemble_drift_z",
        "bge_m3_d_global",
        "bge_m3_d_local_rbo",
        "bge_m3_composite_z",
        "labse_d_global",
        "labse_d_local_rbo",
        "labse_composite_z",
        "xlmr_large_d_global",
        "xlmr_large_d_local_rbo",
        "xlmr_large_composite_z",
    ]
    y_human = df_valid["human_durel_mean"].to_numpy(dtype=np.float64)
    y_ff20 = (y_human <= 2.0).astype(int)
    y_ff15 = (y_human <= 1.5).astype(int)

    model_eval = {}
    for col in eval_cols:
        if col not in df_valid.columns:
            continue
        x = df_valid[col].to_numpy(dtype=np.float64)
        rho, p_s, ci_lo, ci_hi = bootstrap_spearman(x, y_human)
        r_p, p_p = pearsonr(x, y_human)
        auc20 = float(roc_auc_score(y_ff20, x)) if 0 < y_ff20.sum() < len(y_ff20) else np.nan
        ap20 = float(average_precision_score(y_ff20, x)) if 0 < y_ff20.sum() < len(y_ff20) else np.nan
        auc15 = float(roc_auc_score(y_ff15, x)) if 0 < y_ff15.sum() < len(y_ff15) else np.nan
        model_eval[col] = {
            "spearman_rho_signed": round(rho, 4),
            "spearman_rho_abs": round(abs(rho), 4),
            "spearman_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "spearman_p": float(f"{p_s:.3e}"),
            "pearson_r_abs": round(abs(float(r_p)), 4),
            "roc_auc_ff_le2": round(auc20, 4) if np.isfinite(auc20) else None,
            "pr_auc_ff_le2": round(ap20, 4) if np.isfinite(ap20) else None,
            "roc_auc_ff_le15": round(auc15, 4) if np.isfinite(auc15) else None,
        }

    # 3x3 Confusion Matrix & Macro-F1 (GMM 3-tier vs Human 3-tier)
    y_true_3 = df_valid["human_tier_id"].to_numpy(dtype=int)
    y_pred_3 = df_valid["cluster_gmm3_id"].to_numpy(dtype=int)
    cm = confusion_matrix(y_true_3, y_pred_3, labels=[0, 1, 2])
    cls_metrics = {
        "accuracy_3class": round(float(accuracy_score(y_true_3, y_pred_3)), 4),
        "macro_f1_3class": round(float(f1_score(y_true_3, y_pred_3, average="macro", zero_division=0)), 4),
        "weighted_f1_3class": round(float(f1_score(y_true_3, y_pred_3, average="weighted", zero_division=0)), 4),
        "confusion_matrix_3x3": cm.tolist(),
    }

    # Subgroup correlations
    subgroups = {}
    for label, mask in [
        ("AB-AB", df_valid["is_reversed"] == 0),
        ("AB-BA", df_valid["is_reversed"] == 1),
        ("Low_Homophony_1_2", df_valid["kor_homophone_count"] <= 2),
        ("High_Homophony_3plus", df_valid["kor_homophone_count"] >= 3),
    ]:
        sub = df_valid[mask]
        if len(sub) >= 10:
            r_sub, p_sub = spearmanr(sub["ensemble_drift_z"], sub["human_durel_mean"])
            subgroups[label] = {"n": int(len(sub)), "spearman_rho_abs": round(abs(float(r_sub)), 4), "p": float(f"{p_sub:.3e}")}

    metrics_payload = {
        "round": args.round,
        "n_answered_total": int(len(df_answered)),
        "n_proper_noun_noise_na": n_proper_noise,
        "proper_noun_noise_pct": round(100.0 * n_proper_noise / max(len(df_answered), 1), 2),
        "n_evaluated": int(len(df_valid)),
        "n_annotators": len(args.annotators),
        "iaa": {
            "krippendorff_alpha_ordinal": round(alpha_ord, 4),
            "mean_weighted_kappa_quadratic": round(float(np.mean(quad_kappas)), 4),
            "mean_weighted_kappa_linear": round(float(np.mean(lin_kappas)), 4),
            "mean_inter_rater_spearman": round(float(np.mean(rhos_iaa)), 4),
            "mean_exact_agreement_pct": round(100.0 * float(np.mean(exact_agrees)), 2),
            "mean_within_1_agreement_pct": round(100.0 * float(np.mean(within1_agrees)), 2),
            "adjudication_needed_count": int(len(df_adj)),
            "pairwise": pairwise,
        },
        "ai_vs_human_metrics": model_eval,
        "llm_judge_vs_human_baseline": llm_cmp,
        "gmm3_vs_human_classification": cls_metrics,
        "subgroup_spearman": subgroups,
    }

    json_path = args.out_dir / "step6_validation_metrics.json"
    json_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Plot figures & write STEP6_VALIDATION_REPORT.md
    plot_validation_figures(df_valid, model_eval, args.fig_dir)

    ai_lines = [
        "| Thước đo AI | |Spearman $\\rho$| | 95% CI | ROC-AUC (FF ≤ 2.0) | PR-AUC | ROC-AUC (Strict ≤ 1.5) |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for col, m in model_eval.items():
        ci_str = f"[{abs(m['spearman_95ci'][1]):.3f}, {abs(m['spearman_95ci'][0]):.3f}]"
        ai_lines.append(
            f"| `{col}` | **{m['spearman_rho_abs']:.4f}** | {ci_str} | "
            f"{m['roc_auc_ff_le2'] if m['roc_auc_ff_le2'] is not None else '—'} | "
            f"{m['pr_auc_ff_le2'] if m['pr_auc_ff_le2'] is not None else '—'} | "
            f"{m['roc_auc_ff_le15'] if m['roc_auc_ff_le15'] is not None else '—'} |"
        )

    iaa = metrics_payload["iaa"]
    llm_block = ""
    if llm_cmp:
        llm_block = (
            f"\n## 4. Đối chiếu 3 tầng: Embedding vs. LLM-as-a-Judge vs. Chuẩn vàng Chuyên gia ($n = {llm_cmp['n_overlap']}$)\n"
            f"- **LLM-as-a-Judge vs. Human Experts**: Spearman $\\rho = {llm_cmp['spearman_rho_llm_vs_human']:.4f}$ "
            f"(95% CI `[{llm_cmp['spearman_95ci'][0]:.3f}, {llm_cmp['spearman_95ci'][1]:.3f}]`), "
            f"False-Friend ROC-AUC = `{llm_cmp['roc_auc_llm_ff_le2']}`.\n"
        )
    report_md = f"""# Báo cáo Kiểm chứng Thủ công Bước 6 (`{args.round}`, $n_{{\\text{{lexical}}}} = {len(df_valid)}$, $n_{{\\text{{N/A tên riêng}}}} = {n_proper_noise}$)

## 1. Độ tin cậy Liên người đánh giá (IAA — {len(args.annotators)} chuyên gia người thật)
- **Tỷ lệ nhiễu tên riêng ngữ liệu (`N/A`)**: `{n_proper_noise}/{len(df_answered)}` (`{metrics_payload['proper_noun_noise_pct']:.2f}%`, đã tách riêng khỏi đánh giá từ vựng)
- **Krippendorff's $\\alpha$ (ordinal)**: **`{iaa['krippendorff_alpha_ordinal']:.4f}`** *(ngưỡng nghiệm thu $\\ge 0{{,}}75$)*
- **Weighted Cohen's $\\kappa$ (Quadratic / Linear)**: **`{iaa['mean_weighted_kappa_quadratic']:.4f}`** / `{iaa['mean_weighted_kappa_linear']:.4f}`
- **Đồng thuận tuyệt đối / Lệch $\\le 1$ bậc**: `{iaa['mean_exact_agreement_pct']:.1f}%` / `{iaa['mean_within_1_agreement_pct']:.1f}%`
- **Số cặp cần thảo luận đồng thuận (*Adjudication*, chênh $\\ge 2$ bậc)**: **`{iaa['adjudication_needed_count']}`** cặp (xuất tại `adjudication_needed.csv`)

## 2. Hiệu năng đối chiếu AI Embedding vs. Chuẩn vàng Chuyên gia (Kiểm định H5)

{chr(10).join(ai_lines)}

## 3. Phân loại 3 dải Phổ lệch nghĩa (GMM $k=3$ vs. Chuẩn vàng Chuyên gia)
- **Accuracy**: `{cls_metrics['accuracy_3class']:.4f}` | **Macro-F1**: **`{cls_metrics['macro_f1_3class']:.4f}`** | **Weighted-F1**: `{cls_metrics['weighted_f1_3class']:.4f}`
- **Ma trận nhầm lẫn 3×3** (`C1_True`, `C2_Partial`, `C3_False`): `{cls_metrics['confusion_matrix_3x3']}`
{llm_block}"""
    md_path = args.out_dir / "STEP6_VALIDATION_REPORT.md"
    md_path.write_text(report_md, encoding="utf-8")

    print("=" * 72)
    print(f"KẾT QUẢ ĐÁNH GIÁ BƯỚC 6 ({args.round}, n={len(df_valid)})")
    print("=" * 72)
    print(f"  Krippendorff's alpha (ordinal): {iaa['krippendorff_alpha_ordinal']:.4f}")
    print(f"  Quadratic Weighted Kappa      : {iaa['mean_weighted_kappa_quadratic']:.4f}")
    print(f"  Adjudication queue (|diff|>=2): {iaa['adjudication_needed_count']} pairs")
    print(f"  Ensemble vs Human |Spearman|  : {model_eval['ensemble_drift_z']['spearman_rho_abs']:.4f}")
    print(f"  Ensemble False-Friend ROC-AUC : {model_eval['ensemble_drift_z']['roc_auc_ff_le2']}")
    print(f"  GMM 3-Class Macro-F1          : {cls_metrics['macro_f1_3class']:.4f}")
    print(f"[SAVED] {gold_path}, {json_path}, {md_path}, {args.fig_dir}")


if __name__ == "__main__":
    main()
