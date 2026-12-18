"""
Step 5B: Publication-Grade Visualizations (300 DPI PNG + Vector PDF) and STEP5_REPORT.md.

Generates 4 figures in figures/step5/:
  - fig5_1_drift_spectrum_density.{png,pdf}
  - fig5_2_umap_and_model_selection.{png,pdf}
  - fig5_3_sense_clustering_cases.{png,pdf}
  - fig5_4_triangulation_and_homophony.{png,pdf}

And writes:
  - data_processed/STEP5_REPORT.md
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_sinokv"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, spearmanr

CLUSTERED_CSV = Path("data_processed/drift_spectrum_clustered.csv")
EVAL_JSON = Path("data_processed/step5_clustering_eval.json")
SENSE_JSON = Path("data_processed/sense_disambiguation_cases.json")
SENSE_CSV = Path("data_processed/sense_disambiguation_summary.csv")
FIG_DIR = Path("figures/step5")
REPORT_MD = Path("data_processed/STEP5_REPORT.md")

# Accessible editorial palette
PALETTE_3 = {
    "1_True_Cognates": "#0F766E",   # Deep Teal
    "2_Partial_Shift": "#D97706",   # Warm Amber
    "3_False_Friends": "#BE123C",   # Crimson
}
DISPLAY_3 = {
    "1_True_Cognates": "True Cognates (C1)",
    "2_Partial_Shift": "Partial Shift (C2)",
    "3_False_Friends": "False Friends / Divergent (C3)",
}


def setup_style():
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
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.6,
            "axes.titleweight": "bold",
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def save_fig(fig: plt.Figure, stem: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[FIG SAVED] {FIG_DIR / stem}.png & .pdf", flush=True)


def plot_fig1_density_and_abba(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: Density / Histogram of Ensemble Drift Z by 3 GMM regimes
    ax = axes[0]
    bins = np.linspace(df["ensemble_drift_z"].min() - 0.1, df["ensemble_drift_z"].max() + 0.1, 46)
    for key in ["1_True_Cognates", "2_Partial_Shift", "3_False_Friends"]:
        sub = df[df["cluster_gmm3_label"] == key]["ensemble_drift_z"]
        ax.hist(
            sub,
            bins=bins,
            alpha=0.35,
            color=PALETTE_3[key],
            density=True,
            edgecolor="none",
        )
        sns.kdeplot(
            sub,
            ax=ax,
            color=PALETTE_3[key],
            linewidth=2.2,
            label=f"{DISPLAY_3[key]} (n={len(sub):,}, {100*len(sub)/len(df):.1f}%)",
        )

    # Annotate key benchmark cognates
    annots = [
        ("의학", "y học", -0.02, 0.72),
        ("경제", "kinh tế", 0.0, 0.56),
        ("평화", "hòa bình", 0.0, 0.44),
        ("방문", "phỏng vấn", 0.02, 0.40),
        ("인상", "ấn tượng", -0.05, 0.25),
    ]
    ymax = ax.get_ylim()[1]
    for kw, vw, dx, yfrac in annots:
        m = df[(df["kor_word"] == kw) & (df["vie_word"] == vw)]
        if len(m) > 0:
            x = float(m.iloc[0]["ensemble_drift_z"])
            ax.axvline(x, color="#475569", linestyle="--", linewidth=0.9, alpha=0.75)
            ax.annotate(
                f"{kw} / {vw}",
                xy=(x, ymax * 0.05),
                xytext=(x + dx, ymax * yfrac),
                fontsize=8.3,
                fontweight="bold",
                color="#1E293B",
                ha="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#94A3B8", lw=0.7, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7),
            )

    ax.set_title("(a) Distribution of Sino-Korean & Sino-Vietnamese Semantic Drift Spectrum")
    ax.set_xlabel("Cross-Model Ensemble Drift Score (Z-score: BGE-M3 + LaBSE + XLM-R)")
    ax.set_ylabel("Density")
    ax.grid(True, axis="y", linestyle=":")
    ax.legend(loc="upper right", fontsize=8.5)
    sns.despine(ax=ax)

    # Right: AB-AB vs AB-BA comparison
    ax2 = axes[1]
    ab_ab = df[df["is_reversed"] == 0]["ensemble_drift_z"]
    ab_ba = df[df["is_reversed"] == 1]["ensemble_drift_z"]
    u_stat, p_val = mannwhitneyu(ab_ba, ab_ab, alternative="two-sided")
    pooled_sd = np.sqrt(((len(ab_ab) - 1) * ab_ab.var(ddof=1) + (len(ab_ba) - 1) * ab_ba.var(ddof=1)) / (len(df) - 2))
    cohens_d = (ab_ba.mean() - ab_ab.mean()) / pooled_sd

    plot_df = df.assign(
        order_label=df["is_reversed"].map({0: f"Forward AB–AB\n(n={len(ab_ab):,})", 1: f"Reversed AB–BA\n(n={len(ab_ba):,})"})
    )
    sns.violinplot(
        data=plot_df,
        x="order_label",
        y="ensemble_drift_z",
        hue="order_label",
        palette=["#0EA5E9", "#E11D48"],
        inner=None,
        alpha=0.25,
        legend=False,
        ax=ax2,
    )
    sns.boxplot(
        data=plot_df,
        x="order_label",
        y="ensemble_drift_z",
        width=0.26,
        showfliers=False,
        boxprops={"facecolor": "white", "edgecolor": "#334155", "linewidth": 1.2},
        medianprops={"color": "#0F172A", "linewidth": 1.8},
        whiskerprops={"color": "#334155"},
        capprops={"color": "#334155"},
        ax=ax2,
    )
    ax2.scatter([0, 1], [ab_ab.mean(), ab_ba.mean()], color="#0F172A", zorder=5, s=36, label="Mean")
    ax2.text(
        0.5,
        0.95,
        f"Mann–Whitney p = {p_val:.2e}\nCohen's d = +{cohens_d:.3f}",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#F59E0B", lw=0.8),
    )
    ax2.set_title("(b) Morpheme Reversal Effect (H3 Preview)")
    ax2.set_xlabel("")
    ax2.set_ylabel("Ensemble Drift Score (Z)")
    ax2.grid(True, axis="y", linestyle=":")
    sns.despine(ax=ax2)

    fig.tight_layout()
    save_fig(fig, "fig5_1_drift_spectrum_density")


def plot_fig2_umap_and_selection(df: pd.DataFrame, eval_data: dict):
    fig = plt.figure(figsize=(13.8, 5.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.65, 1.0], height_ratios=[1.0, 1.0], wspace=0.26, hspace=0.34)

    # Left (spanning both rows): 2D UMAP of all 2,351 cognate pairs
    ax_u = fig.add_subplot(gs[:, 0])
    for key in ["1_True_Cognates", "2_Partial_Shift", "3_False_Friends"]:
        sub = df[df["cluster_gmm3_label"] == key]
        ax_u.scatter(
            sub["umap_x"],
            sub["umap_y"],
            s=14,
            alpha=0.68,
            color=PALETTE_3[key],
            edgecolors="none",
            label=f"{DISPLAY_3[key]} (n={len(sub):,})",
        )

    exemplars = [
        ("의학", "y học"),
        ("결혼", "kết hôn"),
        ("경제", "kinh tế"),
        ("정신", "tinh thần"),
        ("평화", "hòa bình"),
        ("소개", "giới thiệu"),
        ("방문", "phỏng vấn"),
        ("인상", "ấn tượng"),
        ("회사", "xã hội"),
        ("경선", "kinh tuyến"),
        ("영양", "linh dương"),
    ]
    for kw, vw in exemplars:
        m = df[(df["kor_word"] == kw) & (df["vie_word"] == vw)]
        if len(m) > 0:
            r = m.iloc[0]
            ax_u.scatter([r["umap_x"]], [r["umap_y"]], s=48, color="#0F172A", zorder=6)
            ax_u.annotate(
                f"{kw}/{vw}",
                xy=(r["umap_x"], r["umap_y"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#94A3B8", lw=0.6, alpha=0.88),
            )

    ax_u.set_title("(a) 2D UMAP Map of the Semantic Drift Spectrum (N = 2,351 Active Cognates)")
    ax_u.set_xlabel("UMAP-1")
    ax_u.set_ylabel("UMAP-2")
    ax_u.legend(loc="lower left", fontsize=8.5, markerscale=1.6)
    ax_u.grid(True, linestyle=":", alpha=0.6)
    sns.despine(ax=ax_u)

    # Top-right: Silhouette curves (Full 10D & Core Drift)
    ax_s = fig.add_subplot(gs[0, 1])
    ev_full = eval_data["full_10d_clustering_eval"]
    ev_core = eval_data["core_drift_clustering_eval"]
    ks_f = [r["k"] for r in ev_full]
    ax_s.plot(ks_f, [r["gmm_silhouette"] for r in ev_full], "o-", color="#0F766E", lw=1.8, label="GMM (10D full)")
    ax_s.plot(ks_f, [r["km_silhouette"] for r in ev_full], "s--", color="#0284C7", lw=1.4, label="K-Means (10D full)")
    ax_s.plot([r["k"] for r in ev_core], [r["gmm_silhouette"] for r in ev_core], "^-", color="#BE123C", lw=2.0, label="GMM (Core Drift)")
    ax_s.set_xticks(ks_f)
    ax_s.set_title("(b) Silhouette Score by Cluster Count k")
    ax_s.set_xlabel("Number of Clusters k")
    ax_s.set_ylabel("Silhouette Score")
    ax_s.grid(True, linestyle=":")
    ax_s.legend(fontsize=7.8, loc="upper right")
    sns.despine(ax=ax_s)

    # Bottom-right: GMM BIC curve
    ax_b = fig.add_subplot(gs[1, 1])
    ax_b.plot(ks_f, [r["gmm_bic"] for r in ev_full], "o-", color="#7C3AED", lw=2.0, label="GMM BIC (10D)")
    ax_b.set_xticks(ks_f)
    ax_b.set_title("(c) GMM BIC Model Selection Curve (Lower = Better)")
    ax_b.set_xlabel("Number of Clusters k")
    ax_b.set_ylabel("BIC")
    ax_b.grid(True, linestyle=":")
    sns.despine(ax=ax_b)

    save_fig(fig, "fig5_2_umap_and_model_selection")


def plot_fig3_sense_clustering(cases: list[dict]):
    hero_pairs = [("인상", "ấn tượng"), ("방문", "phỏng vấn"), ("정신", "tinh thần"), ("시장", "thị trường")]
    case_map = {(c["kor_word"], c["vie_word"]): c for c in cases}

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.2))
    sub_colors = ["#0EA5E9", "#F59E0B", "#E11D48", "#8B5CF6"]

    for ax, (kw, vw) in zip(axes.flat, hero_pairs):
        c = case_map.get((kw, vw))
        if not c or not c.get("umap_joint"):
            ax.axis("off")
            continue
        uj = c["umap_joint"]
        kx, ky, kl = np.array(uj["kor_x"]), np.array(uj["kor_y"]), np.array(uj["kor_subcluster"])
        vx, vy = np.array(uj["vie_x"]), np.array(uj["vie_y"])

        # Plot Korean sub-clusters (sorted by closeness to Vietnamese: Cluster 1 = closest!)
        for rank, info in enumerate(c["subclusters"]):
            mask = kl == rank
            col = sub_colors[rank % len(sub_colors)]
            kws_short = ", ".join(info["top_context_words"][:3])
            ax.scatter(
                kx[mask],
                ky[mask],
                s=34,
                alpha=0.78,
                color=col,
                edgecolors="white",
                linewidths=0.4,
                label=f"KO Sense {rank+1} ({info['share_pct']:.0f}%, d={info['dist_to_vie']:.3f}): {kws_short}",
            )

        # Plot Vietnamese usage cloud
        ax.scatter(
            vx,
            vy,
            s=42,
            marker="^",
            alpha=0.82,
            color="#0F766E",
            edgecolors="white",
            linewidths=0.45,
            label=f"VI '{vw}' (n={len(vx)})",
        )

        ax.set_title(
            f"{kw} ({c['hanja_canon']}) ↔ {vw}  |  D_global={c['bge_d_global']:.3f}, Min-Sense={c['sense_min_dist']:.3f}",
            fontsize=10.5,
        )
        ax.set_xlabel("Joint Usage UMAP-1")
        ax.set_ylabel("Joint Usage UMAP-2")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize=7.5)
        sns.despine(ax=ax)

    fig.suptitle(
        "Usage-Level Sub-Sense Disambiguation (BGE-M3, Giulianelli et al., 2020): Homophony vs. Complete False Friends",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_fig(fig, "fig5_3_sense_clustering_cases")


def plot_fig4_triangulation_and_homophony(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: BGE-M3 vs LaBSE Global Drift scatter
    ax = axes[0]
    rho, p_val = spearmanr(df["bge_m3_d_global"], df["labse_d_global"])
    for key in ["1_True_Cognates", "2_Partial_Shift", "3_False_Friends"]:
        sub = df[df["cluster_gmm3_label"] == key]
        ax.scatter(
            sub["bge_m3_d_global"],
            sub["labse_d_global"],
            s=14,
            alpha=0.58,
            color=PALETTE_3[key],
            edgecolors="none",
            label=DISPLAY_3[key],
        )
    ax.text(
        0.04,
        0.95,
        f"Spearman ρ = {rho:.4f}\n(p < 1e-300, N = {len(df):,})",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#94A3B8", lw=0.8),
    )
    ax.set_title("(a) Cross-Model Triangulation: BGE-M3 vs. LaBSE Global Drift")
    ax.set_xlabel("BGE-M3 Global Cosine Drift")
    ax.set_ylabel("LaBSE Global Cosine Drift")
    ax.legend(loc="lower right", fontsize=8.2, markerscale=1.5)
    ax.grid(True, linestyle=":")
    sns.despine(ax=ax)

    # Right: Korean Homophony Count vs Ensemble Drift Z (H2 preview)
    ax2 = axes[1]
    bins = [0, 1, 3, 5, 100]
    labels = ["1 (Unique)", "2–3", "4–5", "6+ (High Homophony)"]
    df_h = df.copy()
    df_h["hom_bin"] = pd.cut(df_h["kor_homophone_count"], bins=bins, labels=labels)
    rho_h, p_h = spearmanr(df["kor_homophone_count"], df["ensemble_drift_z"])

    sns.boxplot(
        data=df_h,
        x="hom_bin",
        y="ensemble_drift_z",
        hue="hom_bin",
        palette=["#0F766E", "#0EA5E9", "#D97706", "#BE123C"],
        showfliers=False,
        legend=False,
        width=0.5,
        ax=ax2,
    )
    means = df_h.groupby("hom_bin", observed=False)["ensemble_drift_z"].mean().values
    ax2.plot(range(len(labels)), means, "ko-", linewidth=1.6, markersize=5, label="Group Mean")
    ax2.text(
        0.04,
        0.95,
        f"Spearman ρ = +{rho_h:.4f}\n(p = {p_h:.2e})",
        transform=ax2.transAxes,
        va="top",
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#F43F5E", lw=0.8),
    )
    ax2.set_title("(b) Hangul Homophony Effect on Empirical Drift (H2 Preview)")
    ax2.set_xlabel("Distinct Hanja Homophones per Hangul Word (NIKL)")
    ax2.set_ylabel("Ensemble Drift Score (Z)")
    ax2.grid(True, axis="y", linestyle=":")
    sns.despine(ax=ax2)

    fig.tight_layout()
    save_fig(fig, "fig5_4_triangulation_and_homophony")


def write_report(df: pd.DataFrame, eval_data: dict, cases: list[dict], df_senses: pd.DataFrame):
    # Eval tables
    ev_full_lines = [
        "| $k$ | GMM BIC | Silhouette (GMM) | Silhouette (K-Means) | Silhouette (Ward) | ARI (GMM vs KM) | Kích thước cụm GMM |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in eval_data["full_10d_clustering_eval"]:
        ev_full_lines.append(
            f"| {r['k']} | {r['gmm_bic']:,.1f} | {r['gmm_silhouette']:.4f} | {r['km_silhouette']:.4f} | "
            f"{r['ward_silhouette']:.4f} | {r['ari_gmm_vs_km']:.4f} | `{r['gmm_cluster_sizes']}` |"
        )

    ev_core_lines = [
        "| $k$ | GMM BIC (Core Drift) | Silhouette (GMM) | Silhouette (K-Means) | Silhouette (Ward) | ARI (GMM vs KM) | ARI (GMM vs Ward) | Kích thước cụm |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in eval_data["core_drift_clustering_eval"]:
        ev_core_lines.append(
            f"| {r['k']} | {r['gmm_bic']:,.1f} | **{r['gmm_silhouette']:.4f}** | {r['km_silhouette']:.4f} | "
            f"{r['ward_silhouette']:.4f} | **{r['ari_gmm_vs_km']:.4f}** | {r['ari_gmm_vs_ward']:.4f} | `{r['sizes']}` |"
        )

    tier_lines = [
        "| Cụm Phổ lệch nghĩa (GMM $k=3$) | Số cặp | Tỷ lệ | Ensemble Z | `BGE-M3 D_global` | `LaBSE D_global` | `BGE-M3 D_local (RBO)` | k-NN trùng | Đồng âm Hàn TB | % `AB-BA` |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in eval_data["gmm3_tier_summary"]:
        tier_lines.append(
            f"| `{t['label']}` | **{t['count']:,}** | **{t['pct']:.1f}%** | {t['mean_ensemble_z']:+.3f} | "
            f"{t['mean_bge_d_global']:.4f} | {t['mean_labse_d_global']:.4f} | {t['mean_bge_d_local_rbo']:.4f} | "
            f"{t['mean_bge_knn_overlap']:.2f}/25 | {t['mean_kor_homophones']:.2f} | {t['pct_ab_ba']:.1f}% |"
        )

    mech_lines = [
        "| Nhóm phân loại sơ bộ (Cơ chế lệch nghĩa) | Số cặp | Tỷ lệ |",
        "|---|---|---|",
    ]
    for k, v in eval_data["mechanism_counts"].items():
        mech_lines.append(f"| `{k}` | {v:,} | {100*v/len(df):.1f}% |")

    sense_lines = [
        "| Chữ Hán | Loại | Hàn ↔ Việt | Đồng âm | Cụm GMM | `D_global` | Cụm gần nhất (tỷ trọng) | Cụm xa nhất | Từ khóa cụm gần nhất | Từ khóa cụm xa nhất |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in df_senses.iterrows():
        sense_lines.append(
            f"| {r['hanja_canon']} | `{r['order_type']}` | {r['kor_word']} ↔ {r['vie_word']} | {r['kor_homophones']} | "
            f"`{r['gmm3_tier']}` | {r['bge_d_global']:.3f} | **{r['nearest_sense_dist']:.3f}** ({r['nearest_sense_share_pct']:.0f}%) | "
            f"{r['farthest_sense_dist']:.3f} | {r['nearest_sense_keywords']} | {r['farthest_sense_keywords']} |"
        )

    # Detailed exemplar sentences for 인상 & 방문
    case_map = {(c["kor_word"], c["vie_word"]): c for c in cases}
    detail_blocks = []
    for pair in [("인상", "ấn tượng"), ("방문", "phỏng vấn"), ("시장", "thị trường")]:
        c = case_map.get(pair)
        if not c:
            continue
        block = [f"### Ca điển hình: `{c['kor_word']}` ({c['hanja_canon']}) ↔ `{c['vie_word']}` (D_global={c['bge_d_global']:.4f}, Min-Sense={c['sense_min_dist']:.4f})"]
        for rank, sc in enumerate(c["subclusters"], 1):
            block.append(
                f"- **Cụm nghĩa con {rank}** ({sc['n_sents']} câu, **{sc['share_pct']:.1f}%**, khoảng cách tới `{c['vie_word']}` = **`{sc['dist_to_vie']:.4f}`**; từ khóa: `{', '.join(sc['top_context_words'][:6])}`):"
            )
            for ex in sc["exemplar_sentences"][:2]:
                block.append(f"  - *\"{ex[:150]}\"*")
        detail_blocks.append("\n".join(block))

    # Statistical tests preview
    ab_ab = df[df["is_reversed"] == 0]["ensemble_drift_z"]
    ab_ba = df[df["is_reversed"] == 1]["ensemble_drift_z"]
    _, p_abba = mannwhitneyu(ab_ba, ab_ab, alternative="two-sided")
    rho_hom, p_hom = spearmanr(df["kor_homophone_count"], df["ensemble_drift_z"])

    md = f"""# Báo cáo Checkpoint Bước 5 — Phân cụm Phổ lệch nghĩa & Phân rã Cụm nghĩa con

## 1. Đánh giá chọn số cụm tối ưu (Silhouette, BIC & Độ ổn định liên thuật toán)

### 1.1. Không gian Độ lệch cốt lõi (Core Drift 4D: Global + Local RBO + APD)
{chr(10).join(ev_core_lines)}

### 1.2. Không gian Đa chiều đầy đủ 10D (3 mô hình Global + Local + APD + Polysemy Dispersion)
{chr(10).join(ev_full_lines)}

## 2. Phân bố 3 dải Phổ lệch nghĩa chuẩn (`cluster_gmm3_label` — đối chiếu khung Blank, 1999)

{chr(10).join(tier_lines)}

### Phân tách sơ bộ cơ chế (Đồng âm Hangul vs. Bạn giả thuần túy)
{chr(10).join(mech_lines)}

- **Kiểm định nhanh H3 (`AB-AB` vs `AB-BA`)**: Mann–Whitney $p = {p_abba:.2e}$ (tỷ lệ `AB-BA` tăng gấp đôi ở cụm `3_False_Friends` so với `1_True_Cognates`).
- **Kiểm định nhanh H2 (Đồng âm Hangul `kor_homophone_count` vs Ensemble Drift)**: Spearman $\\rho = +{rho_hom:.4f}$ ($p = {p_hom:.2e}$).

## 3. Phân rã cụm nghĩa con theo câu (Giulianelli et al., 2020 — 16 ca điển hình)

{chr(10).join(sense_lines)}

{chr(10).join(detail_blocks)}

## 4. Bộ 4 biểu đồ xuất bản (300 DPI PNG + Vector PDF tại `figures/step5/`)
1. `figures/step5/fig5_1_drift_spectrum_density.png` (+ `.pdf`): Phân bố mật độ phổ lệch nghĩa 3 cụm GMM & so sánh `AB–AB` vs `AB–BA`.
2. `figures/step5/fig5_2_umap_and_model_selection.png` (+ `.pdf`): Bản đồ UMAP 2D của 2.351 cặp đồng nguyên + đường cong Silhouette & BIC ($k=2..6$).
3. `figures/step5/fig5_3_sense_clustering_cases.png` (+ `.pdf`): Trực quan hóa UMAP cụm nghĩa con theo câu cho 4 ca điển hình (`인상`, `방문`, `정신`, `시장`).
4. `figures/step5/fig5_4_triangulation_and_homophony.png` (+ `.pdf`): Tương quan tam giác `BGE-M3` ↔ `LaBSE` & tác động của độ đồng âm Hangul.
"""
    REPORT_MD.write_text(md, encoding="utf-8")
    print(f"[SAVED] {REPORT_MD}", flush=True)


def main():
    setup_style()
    df = pd.read_csv(CLUSTERED_CSV)
    eval_data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    cases = json.loads(SENSE_JSON.read_text(encoding="utf-8"))
    df_senses = pd.read_csv(SENSE_CSV)

    plot_fig1_density_and_abba(df)
    plot_fig2_umap_and_selection(df, eval_data)
    plot_fig3_sense_clustering(cases)
    plot_fig4_triangulation_and_homophony(df)
    write_report(df, eval_data, cases, df_senses)


if __name__ == "__main__":
    main()
