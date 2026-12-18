# -*- coding: utf-8 -*-
"""
Step 7C: Generate Publication-Grade Figures (300 DPI PNG + Vector PDF)
Project: SinoKV-Drift
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data_processed"
FIG_DIR = BASE_DIR / "figures" / "step7"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Font & style setup (Vietnamese/Korean/ASCII safe)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "Malgun Gothic", "DejaVu Sans"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PRETTY_NAMES = {
    "log_kor_homophones": "Hangul Homophony (log, H2b)",
    "freq_asymmetry": "Frequency Asymmetry |log f_k - log f_v|",
    "mean_log_freq": "Mean Log Frequency (H1 Conformity)",
    "is_reversed": "Order Reversal AB-BA (H3)",
    "POS_Verb_Predicative": "POS: Verb / Predicative (vs Noun)",
    "POS_Adj_Stative": "POS: Adj / Stative (vs Noun)",
    "POS_Noun_Verbalizable": "POS: Verbalizable Noun (vs Noun)",
    "POS_Other_Mixed": "POS: Other / Mixed (vs Noun)",
    "DOM_Law_Admin_Politics": "Domain: Law & Admin (H5)",
    "DOM_Science_Tech_Medicine": "Domain: Sci-Tech & Med (H5)",
    "DOM_Education_Academic": "Domain: Education & Acad (H5)",
    "DOM_Culture_Daily_Life": "Domain: Culture & Daily (H5)",
    "DOM_Psychology_Emotion": "Domain: Psychology & Emotion (H5)",
    "DOM_Economy_Finance": "Domain: Economy & Finance (H5)",
    "is_wasei_kango": "Modern Wasei-Kango Stratum (H4)",
    "log_vie_senses": "Vietnamese Polysemy (log, H2a)",
    "log_kor_senses": "Korean Polysemy (log, H2a)",
}


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png & .pdf")


def plot_fig7_1_forest():
    ols = pd.read_csv(DATA_DIR / "step7_ols_model1A_pure_lexical.csv")
    rob = pd.read_csv(DATA_DIR / "step7_robustness_comparison.csv")

    ols = ols[ols["predictor"] != "Intercept"].copy()
    rob = rob[rob["predictor"] != "Intercept"].copy()
    m = ols.merge(rob[["predictor", "Human_Gold_345_beta_std", "Human_Gold_345_p"]], on="predictor")
    m["label"] = m["predictor"].map(lambda x: PRETTY_NAMES.get(x, x))
    m = m.sort_values("beta_std", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.2, 6.8))
    y_pos = np.arange(len(m))

    # Zero reference line
    ax.axvline(0, color="#666666", linestyle="--", linewidth=1.0, zorder=1)

    # AI Model 1A (N=2,351) with 95% CI
    ci_half = 1.96 * m["beta_std_se"].values
    colors_ai = ["#B2182B" if (p < 0.05 and b > 0) else ("#2166AC" if (p < 0.05 and b < 0) else "#888888")
                 for b, p in zip(m["beta_std"], m["p_value"])]

    for i in range(len(m)):
        ax.errorbar(
            m.loc[i, "beta_std"], y_pos[i] + 0.14, xerr=ci_half[i],
            fmt="o", color=colors_ai[i], ecolor=colors_ai[i], elinewidth=1.6,
            capsize=3, markersize=6.0, zorder=3,
            label="Full Corpus OLS HC3 (N=2,351)" if i == 0 else None,
        )
        # Human gold point
        hb = m.loc[i, "Human_Gold_345_beta_std"]
        hp = m.loc[i, "Human_Gold_345_p"]
        marker_style = "D" if hp < 0.05 else "d"
        mfc = "#D95F02" if hp < 0.05 else "white"
        ax.plot(
            hb, y_pos[i] - 0.16, marker=marker_style, color="#D95F02",
            markerfacecolor=mfc, markersize=5.8, markeredgewidth=1.2, zorder=4,
            label="Human Gold Standard OLS (n=345)" if i == 0 else None,
        )

    # Custom legend
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="o", color="#B2182B", lw=1.6, label="Full Corpus (N=2,351): Drift-increasing (p < .05)"),
        Line2D([0], [0], marker="o", color="#2166AC", lw=1.6, label="Full Corpus (N=2,351): Drift-reducing (p < .05)"),
        Line2D([0], [0], marker="o", color="#888888", lw=1.6, label="Full Corpus (N=2,351): Non-significant (p ≥ .05)"),
        Line2D([0], [0], marker="D", color="#D95F02", lw=0, label="Human Gold (n=345): Significant (p < .05)"),
        Line2D([0], [0], marker="d", color="#D95F02", markerfacecolor="white", lw=0, label="Human Gold (n=345): Non-significant"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(m["label"])
    ax.set_xlabel("Standardized Regression Coefficient (β*) with 95% HC3 Confidence Interval")
    ax.set_title("Predictors of Sino-Korean / Sino-Vietnamese Semantic Drift: Full Corpus vs. Human Gold Standard", fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save_fig(fig, "fig7_1_regression_forest_plot")


def plot_fig7_2_shap_perm():
    imp = pd.read_csv(DATA_DIR / "step7_rf_importance_shap.csv")
    npz = np.load(DATA_DIR / "step7_shap_values.npz", allow_pickle=True)
    shap_mat = npz["shap_matrix"]
    X_eval = npz["X_eval"]
    feat_names = list(npz["feature_names"])

    top_k = 12
    top_imp = imp.head(top_k).iloc[::-1].reset_index(drop=True)  # bottom to top
    top_feats = list(top_imp["predictor"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: SHAP Beeswarm-style jittered summary
    rng = np.random.default_rng(42)
    cmap = plt.cm.coolwarm
    ax1.axvline(0, color="#555555", linestyle="--", linewidth=0.9, zorder=1)
    for row_i, fname in enumerate(top_feats):
        fi = feat_names.index(fname)
        sv = shap_mat[:, fi]
        fv = X_eval[:, fi]
        # Normalize feature value to [0, 1] for color mapping
        f_min, f_max = np.percentile(fv, 2), np.percentile(fv, 98)
        if f_max > f_min:
            fv_norm = np.clip((fv - f_min) / (f_max - f_min), 0.0, 1.0)
        else:
            fv_norm = np.full_like(fv, 0.5)
        jitter = rng.normal(0, 0.14, size=len(sv))
        ax1.scatter(sv, np.full_like(sv, row_i) + jitter, c=fv_norm, cmap=cmap, s=11, alpha=0.72, edgecolors="none", zorder=2)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, fraction=0.032, pad=0.02)
    cbar.set_ticks([0.05, 0.95])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature Value", fontsize=8.5)

    ax1.set_yticks(range(top_k))
    ax1.set_yticklabels([PRETTY_NAMES.get(f, f) for f in top_feats])
    ax1.set_xlabel("SHAP Value (Impact on Predicted Semantic Drift z-score)")
    ax1.set_title("(A) Random Forest SHAP Summary (n=400 Stratified)", fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: OOF Permutation Importance (Delta R^2)
    y_pos = np.arange(top_k)
    bars = ax2.barh(
        y_pos, top_imp["perm_importance_r2_mean"], xerr=top_imp["perm_importance_r2_sd"],
        color="#2B5C8F", alpha=0.88, ecolor="#333333", capsize=3, height=0.62,
    )
    for yi, val in zip(y_pos, top_imp["perm_importance_r2_mean"]):
        ax2.text(max(val, 0) + 0.003, yi, f"{val:.3f}", va="center", ha="left", fontsize=8.2, color="#222222")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Out-of-Fold Permutation Importance (ΔR² ± SD)")
    ax2.set_title("(B) 5-Fold CV Permutation Importance", fontweight="bold")
    ax2.set_xlim(0, top_imp["perm_importance_r2_mean"].max() * 1.25)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "fig7_2_shap_permutation_importance")


def plot_fig7_3_pdp():
    with open(DATA_DIR / "step7_modeling_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)
    pdp = res["pdp_curves"]

    specs = [
        ("log_kor_homophones", "(A) Hangul Homophony Count (H2b)", "log(1 + Hangul Homophone Count)", "#B2182B"),
        ("freq_asymmetry", "(B) Cross-Lingual Frequency Asymmetry", "|log(f_kor) − log(f_vie)|", "#D95F02"),
        ("mean_log_freq", "(C) Mean Log Frequency (H1 Conformity)", "Mean Log Frequency: 0.5·log(f_kor · f_vie)", "#2166AC"),
        ("log_kor_senses", "(D) NIKL Dictionary Polysemy (H2a)", "log(1 + Korean Sense Count)", "#5E3C99"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2))
    for ax, (key, title, xlabel, color) in zip(axes.flat, specs):
        d = pdp[key]
        x = np.array(d["grid"])
        y = np.array(d["mean"])
        q25 = np.array(d["q25"])
        q75 = np.array(d["q75"])
        ax.fill_between(x, q25, q75, color=color, alpha=0.16, label="IQR (25th–75th pct)")
        ax.plot(x, y, color=color, linewidth=2.3, label="Mean PDP")
        ax.axhline(0, color="#777777", linestyle="--", linewidth=0.8)
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("Predicted Drift (z-score)", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="best", fontsize=8.0, frameon=True)

    fig.suptitle("Nonlinear Partial Dependence Profiles of Top Continuous Predictors (Random Forest)", fontweight="bold", fontsize=12, y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig7_3_nonlinear_pdp_effects")


def plot_fig7_4_subgroups():
    df = pd.read_csv(DATA_DIR / "step7_predictor_matrix.csv")
    with open(DATA_DIR / "step7_modeling_results.json", "r", encoding="utf-8") as f:
        hyp = json.load(f)["hypotheses"]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.8), gridspec_kw={"width_ratios": [1.0, 1.0, 1.55]})

    # Panel A: H3 Order Reversal
    ax = axes[0]
    order_labels = ["AB–AB\n(n=2,146)", "AB–BA\n(n=205)"]
    df["order_plot"] = np.where(df["is_reversed"] == 1, order_labels[1], order_labels[0])
    sns.boxplot(data=df, x="order_plot", y="ensemble_drift_z", order=order_labels,
                palette=["#4C78A8", "#E45756"], width=0.52, fliersize=2.0, ax=ax)
    ax.axhline(0, color="#666666", linestyle="--", linewidth=0.8)
    d3 = hyp["H3_Order_Reversal"]["cohen_d"]
    ax.set_title(f"(A) H3: Morpheme Order\nCohen's d = +{d3:.2f}, p < 1e-19", fontweight="bold", fontsize=10.2)
    ax.set_xlabel("")
    ax.set_ylabel("Ensemble Semantic Drift (z-score)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel B: H4 Wasei-Kango Stratum
    ax = axes[1]
    w_labels = ["Classical\n(n=2,198)", "Wasei-Kango\n(n=153)"]
    df["wasei_plot"] = np.where(df["is_wasei_kango"] == 1, w_labels[1], w_labels[0])
    sns.boxplot(data=df, x="wasei_plot", y="ensemble_drift_z", order=w_labels,
                palette=["#72B7B2", "#2B5C8F"], width=0.52, fliersize=2.0, ax=ax)
    ax.axhline(0, color="#666666", linestyle="--", linewidth=0.8)
    d4 = hyp["H4_Wasei_Kango"]["cohen_d"]
    ax.set_title(f"(B) H4: Historical Stratum\nCohen's d = {d4:.2f}, p = 2.0e-6", fontweight="bold", fontsize=10.2)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel C: H5 Semantic Domain (ordered by mean drift)
    ax = axes[2]
    dom_order = (
        df.groupby("semantic_domain")["ensemble_drift_z"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    short_dom = {
        "Law_Admin_Politics": "Law & Admin",
        "Science_Tech_Medicine": "Sci-Tech & Med",
        "Culture_Daily_Life": "Culture & Daily",
        "Education_Academic": "Educ & Academic",
        "General_Abstract": "General / Abstract",
        "Psychology_Emotion": "Psych & Emotion",
        "Economy_Finance": "Economy & Fin",
    }
    dom_means = df.groupby("semantic_domain")["ensemble_drift_z"].agg(["mean", "sem", "count"]).loc[dom_order]
    y_pos = np.arange(len(dom_order))
    bar_colors = ["#2166AC" if m < -0.05 else ("#B2182B" if m > 0.08 else "#808080") for m in dom_means["mean"]]
    ax.axvline(0, color="#666666", linestyle="--", linewidth=0.8)
    ax.barh(y_pos, dom_means["mean"], xerr=1.96 * dom_means["sem"], color=bar_colors, alpha=0.86, capsize=3, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{short_dom[d]} (n={int(dom_means.loc[d, 'count'])})" for d in dom_order])
    kw_h = hyp["H5_Semantic_Domain"]["kruskal_H"]
    kw_p = hyp["H5_Semantic_Domain"]["kruskal_p"]
    ax.set_title(f"(C) H5: Semantic Domain (Mean ± 95% CI)\nKruskal-Wallis H = {kw_h:.2f}, p = {kw_p:.4f}", fontweight="bold", fontsize=10.2)
    ax.set_xlabel("Mean Ensemble Semantic Drift (z-score)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout()
    save_fig(fig, "fig7_4_hypotheses_subgroups")


if __name__ == "__main__":
    plot_fig7_1_forest()
    plot_fig7_2_shap_perm()
    plot_fig7_3_pdp()
    plot_fig7_4_subgroups()
    print("All Step 7 figures generated successfully.")
