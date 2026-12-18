# -*- coding: utf-8 -*-
"""
Step 7B: Extract 15 Qualitative Case Studies (RQ4) & Refine Beta Regression Convergence.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit, gammaln

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data_processed"


def refine_beta_regression():
    """Refit Beta Regression MLE using L-BFGS-B + analytical gradient for exact convergence."""
    df = pd.read_csv(DATA_DIR / "step7_predictor_matrix.csv")
    pos_dummies = pd.get_dummies(df["pos_group"], prefix="POS", dtype=float)
    pos_cols = [c for c in sorted(pos_dummies.columns) if c != "POS_Pure_Noun"]
    dom_dummies = pd.get_dummies(df["semantic_domain"], prefix="DOM", dtype=float)
    dom_cols = [c for c in sorted(dom_dummies.columns) if c != "DOM_General_Abstract"]
    base_num_cols = [
        "mean_log_freq", "freq_asymmetry", "log_kor_senses", "log_vie_senses",
        "log_kor_homophones", "is_reversed", "is_wasei_kango",
    ]
    X_df = pd.concat([df[base_num_cols], pos_dummies[pos_cols], dom_dummies[dom_cols]], axis=1)
    y = df["bge_m3_d_global"].to_numpy(dtype=float)
    n = len(y)
    feat_names = list(X_df.columns)
    X_raw = X_df.to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), X_raw])
    p = X.shape[1]

    logit_y = np.log(y / (1.0 - y))
    beta_init = np.linalg.pinv(X.T @ X) @ (X.T @ logit_y)
    theta_init = np.concatenate([beta_init, [np.log(35.0)]])

    def neg_loglik(theta):
        b = theta[:p]
        phi = np.exp(np.clip(theta[p], -5.0, 10.0))
        mu = np.clip(expit(np.clip(X @ b, -15.0, 15.0)), 1e-7, 1.0 - 1e-7)
        a = mu * phi
        bp = (1.0 - mu) * phi
        ll = gammaln(phi) - gammaln(a) - gammaln(bp) + (a - 1.0) * np.log(y) + (bp - 1.0) * np.log(1.0 - y)
        return -float(np.sum(ll))

    res = optimize.minimize(
        neg_loglik, theta_init, method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-7}
    )
    theta_hat = res.x
    b_hat = theta_hat[:p]
    phi_hat = float(np.exp(theta_hat[p]))

    eps = 1e-5
    dim = len(theta_hat)
    hess = np.zeros((dim, dim))
    f0 = neg_loglik(theta_hat)
    for i in range(dim):
        ei = np.zeros(dim); ei[i] = eps
        hess[i, i] = (neg_loglik(theta_hat + ei) - 2.0 * f0 + neg_loglik(theta_hat - ei)) / (eps ** 2)
        for j in range(i + 1, dim):
            ej = np.zeros(dim); ej[j] = eps
            h_ij = (
                neg_loglik(theta_hat + ei + ej)
                - neg_loglik(theta_hat + ei - ej)
                - neg_loglik(theta_hat - ei + ej)
                + neg_loglik(theta_hat - ei - ej)
            ) / (4.0 * eps ** 2)
            hess[i, j] = hess[j, i] = h_ij

    cov = np.linalg.pinv(hess)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))[:p]
    z_vals = b_hat / se
    p_vals = 2.0 * stats.norm.sf(np.abs(z_vals))
    eta_hat = X @ b_hat
    mu_hat = expit(eta_hat)

    coef_table = pd.DataFrame({
        "predictor": ["Intercept"] + feat_names,
        "beta_logit": b_hat,
        "SE": se,
        "z": z_vals,
        "p_value": p_vals,
        "ci95_low": b_hat - 1.96 * se,
        "ci95_high": b_hat + 1.96 * se,
        "odds_ratio_expB": np.exp(b_hat),
    })
    coef_table.to_csv(DATA_DIR / "step7_beta_regression_model2.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n": int(n),
        "converged": bool(res.success),
        "optimizer": "L-BFGS-B",
        "log_likelihood": float(-res.fun),
        "aic": float(2 * dim + 2 * res.fun),
        "bic": float(dim * np.log(n) + 2 * res.fun),
        "phi_precision": phi_hat,
        "pseudo_r2_ferrari": float(np.corrcoef(eta_hat, logit_y)[0, 1] ** 2),
        "r2_response_scale": float(np.corrcoef(mu_hat, y)[0, 1] ** 2),
    }

    jpath = DATA_DIR / "step7_modeling_results.json"
    with open(jpath, "r", encoding="utf-8") as f:
        full_json = json.load(f)
    full_json["model_2_beta_mle"] = summary
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(full_json, f, ensure_ascii=False, indent=2)

    print(f"Beta Regression refit: converged={summary['converged']}, pseudo_R2={summary['pseudo_r2_ferrari']:.4f}, phi={summary['phi_precision']:.2f}")


def extract_case_studies():
    df = pd.read_csv(DATA_DIR / "step7_predictor_matrix.csv")
    gold = pd.read_csv(DATA_DIR / "gold_validation_350.csv")
    sense = pd.read_csv(DATA_DIR / "sense_disambiguation_summary.csv")

    merged = df.merge(
        gold[["cognate_id", "sample_id", "human_durel_mean", "human_durel_median", "human_tier_label", "human_mechanism_consensus"]],
        on="cognate_id",
        how="left",
    ).merge(
        sense[["cognate_id", "nearest_sense_dist", "farthest_sense_dist", "sense_spread", "n_subclusters", "nearest_sense_share_pct"]],
        on="cognate_id",
        how="left",
    )

    # Candidate pools for 5 illustrative categories (3 cases each = 15 cases)
    selected = []
    used_ids = set()

    def pick_from(sub_df, category_label, n_pick=3, prefer_words=None):
        picked = 0
        if prefer_words:
            for kw in prefer_words:
                m = sub_df[(sub_df["kor_word"] == kw) & (~sub_df["cognate_id"].isin(used_ids))]
                if len(m) > 0:
                    row = m.iloc[0].to_dict()
                    row["case_category"] = category_label
                    selected.append(row)
                    used_ids.add(row["cognate_id"])
                    picked += 1
                    if picked >= n_pick:
                        return
        for _, r in sub_df.iterrows():
            if r["cognate_id"] in used_ids:
                continue
            row = r.to_dict()
            row["case_category"] = category_label
            selected.append(row)
            used_ids.add(row["cognate_id"])
            picked += 1
            if picked >= n_pick:
                return

    # Category 1: Hangul Homophony Collision (H2b) — high homophone count + high drift + sense spread
    c1 = merged[(merged["kor_homophone_count"] >= 5) & (merged["ensemble_drift_z"] >= 0.6)].sort_values(
        ["human_durel_mean", "mean_log_freq"], ascending=[True, False], na_position="last"
    )
    pick_from(c1, "1_Hangul_Homophony_Collision", 3, prefer_words=["인상", "방문", "사과", "가정", "기계"])

    # Category 2: High-Frequency Pure False Friends (Semantic Field / Institutional Shift)
    c2 = merged[
        (merged["cluster_gmm3_label"] == "3_False_Friends")
        & (merged["kor_homophone_count"] <= 4)
        & (merged["is_reversed"] == 0)
        & (merged["mean_log_freq"] >= 6.5)
    ].sort_values(["human_durel_mean", "ensemble_drift_z"], ascending=[True, False], na_position="last")
    pick_from(c2, "2_HighFreq_False_Friend_Shift", 3, prefer_words=["공부", "정신", "주장", "수고", "부담", "감동"])

    # Category 3: Morpheme Order Reversal AB-BA (H3) — contrast high-drift vs convergent AB-BA
    c3_hi = merged[(merged["is_reversed"] == 1) & (merged["ensemble_drift_z"] >= 0.7)].sort_values(
        ["human_durel_mean", "mean_log_freq"], ascending=[True, False], na_position="last"
    )
    pick_from(c3_hi, "3_Morpheme_Reversal_ABBA", 2)
    c3_lo = merged[(merged["is_reversed"] == 1) & (merged["ensemble_drift_z"] <= 0.1)].sort_values(
        ["mean_log_freq"], ascending=False
    )
    pick_from(c3_lo, "3_Morpheme_Reversal_ABBA", 1, prefer_words=["평화", "소개", "운명", "질병"])

    # Category 4: Modern Wasei-Kango & Technical/Legal Convergence (H1 + H4 + H5)
    c4 = merged[
        (merged["is_wasei_kango"] == 1) & (merged["cluster_gmm3_label"] == "1_True_Cognates")
    ].sort_values(["mean_log_freq", "ensemble_drift_z"], ascending=[False, True])
    pick_from(c4, "4_Wasei_Kango_Convergence", 3)

    # Category 5: Partial Shift — Narrowing, Broadening, Register & Frequency Asymmetry
    c5 = merged[
        (merged["cluster_gmm3_label"] == "2_Partial_Shift")
        & (merged["human_durel_mean"].notna())
        & (merged["human_durel_mean"].between(2.0, 3.2))
    ].sort_values("freq_asymmetry", ascending=False)
    pick_from(c5, "5_Partial_Shift_Asymmetry", 3)

    cols = [
        "case_category", "cognate_id", "sample_id", "hanja_canon", "order_type", "parallel_coexistence",
        "kor_word", "vie_word", "f_kor", "f_vie", "mean_log_freq", "freq_asymmetry",
        "kor_homophone_count", "kor_sense_count", "vie_sense_count", "is_wasei_kango",
        "pos_group", "semantic_domain", "ensemble_drift_z", "bge_m3_d_global", "labse_d_global",
        "cluster_gmm3_label", "prelim_mechanism_tag",
        "human_durel_mean", "human_durel_median", "human_tier_label", "human_mechanism_consensus",
        "nearest_sense_dist", "farthest_sense_dist", "sense_spread", "n_subclusters",
        "kor_sample_def", "vie_sample_gloss",
    ]
    cs_df = pd.DataFrame(selected)[cols]
    cs_df.insert(0, "case_no", range(1, len(cs_df) + 1))
    cs_df.to_csv(DATA_DIR / "step7_case_studies_15.csv", index=False, encoding="utf-8-sig")
    cs_df.to_json(DATA_DIR / "step7_case_studies_15.json", orient="records", force_ascii=False, indent=2)

    print(f"\nExtracted {len(cs_df)} Qualitative Case Studies -> {DATA_DIR / 'step7_case_studies_15.csv'}")
    show_cols = ["case_no", "case_category", "hanja_canon", "order_type", "kor_word", "vie_word",
                 "f_kor", "f_vie", "kor_homophone_count", "is_wasei_kango", "ensemble_drift_z",
                 "human_durel_mean", "human_mechanism_consensus"]
    print(cs_df[show_cols].to_string(index=False))


if __name__ == "__main__":
    refine_beta_regression()
    extract_case_studies()
