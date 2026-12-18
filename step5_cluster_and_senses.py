"""
Step 5A: Unsupervised Clustering of the Semantic Drift Spectrum (GMM, K-Means, Ward Hierarchical)
+ Usage-Level Sub-Sense Disambiguation (Giulianelli et al., 2020) on Case-Study Cognates.

Inputs:
  - data_processed/drift_scores_all_models.csv
  - data_processed/step4_models/bge_m3_case_usages.npz
  - data_processed/step4_models/bge_m3_centroids.npz
  - data_processed/contexts_kor.jsonl
  - data_processed/contexts_vie.jsonl

Outputs:
  - data_processed/drift_spectrum_clustered.csv
  - data_processed/step5_clustering_eval.json
  - data_processed/sense_disambiguation_cases.json
  - data_processed/sense_disambiguation_summary.csv
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import umap
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

DRIFT_CSV = Path("data_processed/drift_scores_all_models.csv")
BGE_USAGES_NPZ = Path("data_processed/step4_models/bge_m3_case_usages.npz")
BGE_CENTROIDS_NPZ = Path("data_processed/step4_models/bge_m3_centroids.npz")
CTX_KOR_JSONL = Path("data_processed/contexts_kor.jsonl")
CTX_VIE_JSONL = Path("data_processed/contexts_vie.jsonl")

OUT_CLUSTERED = Path("data_processed/drift_spectrum_clustered.csv")
OUT_EVAL = Path("data_processed/step5_clustering_eval.json")
OUT_SENSE_JSON = Path("data_processed/sense_disambiguation_cases.json")
OUT_SENSE_CSV = Path("data_processed/sense_disambiguation_summary.csv")

SEED = 42

CASE_STUDIES = [
    ("인상", "ấn tượng"),
    ("방문", "phỏng vấn"),
    ("정신", "tinh thần"),
    ("경제", "kinh tế"),
    ("사회", "xã hội"),
    ("평화", "hòa bình"),
    ("소개", "giới thiệu"),
    ("시장", "thị trường"),
    ("회사", "xã hội"),
    ("원인", "nhân viên"),
    ("학대", "đại học"),
    ("단계", "giai đoạn"),
    ("제한", "hạn chế"),
    ("성장", "trưởng thành"),
    ("행위", "hành vi"),
    ("학문", "học vấn"),
]

# Feature set spanning Global Drift, Local k-NN Drift, APD, and Polysemy Dispersion across all 3 models
CLUSTER_FEATURES = [
    "bge_m3_d_global",
    "labse_d_global",
    "xlmr_large_d_global",
    "bge_m3_d_local_rbo",
    "labse_d_local_rbo",
    "xlmr_large_d_local_rbo",
    "bge_m3_apd",
    "labse_apd",
    "bge_m3_disp_kor",
    "bge_m3_disp_vie",
]

HANGUL_WORD_RE = re.compile(r"[\uAC00-\uD7A3]{2,}")
KO_NEWS_STOPWORDS = {
    "있다", "있는", "했다", "한다", "대한", "위해", "위한", "통해", "말했다", "밝혔다",
    "것으로", "것이다", "이라고", "라고", "라며", "같은", "등을", "이번", "이날", "지난",
    "이후", "따라", "따르면", "아니라", "가장", "최근", "관련", "대해", "올해", "지난해",
    "당시", "우리", "씨는", "면서", "함께", "등이", "에서", "하는", "되는", "없는", "않는",
    "것은", "것이", "하고", "하며", "되며", "있다고", "했다며", "있도록", "보다", "다른",
    "모든", "이미", "다시", "매우", "특히", "일부", "경우", "정도", "때문", "수준", "현재",
}


def l2_norm(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        return mat / max(float(np.linalg.norm(mat)), 1e-12)
    return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)


def order_labels_by_drift(labels: np.ndarray, drift_values: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """Relabel cluster IDs 0..K-1 in strictly ascending order of mean ensemble drift."""
    uniq = sorted(np.unique(labels).tolist())
    means = {c: float(drift_values[labels == c].mean()) for c in uniq}
    ordered = sorted(uniq, key=lambda c: means[c])
    mapping = {old: new for new, old in enumerate(ordered)}
    relabeled = np.array([mapping[c] for c in labels], dtype=np.int32)
    return relabeled, mapping


def run_spectrum_clustering(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    print("[STEP 5A] Running GMM, K-Means, and Ward Hierarchical Clustering across k=2..6...", flush=True)
    X_raw = df[CLUSTER_FEATURES].to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    drift_ref = df["ensemble_drift_z"].to_numpy(dtype=np.float64)

    eval_rows = []
    fitted_models = {}

    for k in range(2, 7):
        # 1. Gaussian Mixture Model (full covariance)
        gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=10, random_state=SEED)
        gmm_raw = gmm.fit_predict(X)
        gmm_lbl, gmm_map = order_labels_by_drift(gmm_raw, drift_ref)
        gmm_probs_raw = gmm.predict_proba(X)
        inv_map = {new: old for old, new in gmm_map.items()}
        gmm_probs = np.stack([gmm_probs_raw[:, inv_map[c]] for c in range(k)], axis=1)

        # 2. K-Means
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
        km_lbl, _ = order_labels_by_drift(km.fit_predict(X), drift_ref)

        # 3. Ward Hierarchical
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward")
        ward_lbl, _ = order_labels_by_drift(ward.fit_predict(X), drift_ref)

        row = {
            "k": k,
            "gmm_bic": round(float(gmm.bic(X)), 2),
            "gmm_aic": round(float(gmm.aic(X)), 2),
            "gmm_silhouette": round(float(silhouette_score(X, gmm_lbl)), 4),
            "km_silhouette": round(float(silhouette_score(X, km_lbl)), 4),
            "ward_silhouette": round(float(silhouette_score(X, ward_lbl)), 4),
            "gmm_calinski_harabasz": round(float(calinski_harabasz_score(X, gmm_lbl)), 2),
            "gmm_davies_bouldin": round(float(davies_bouldin_score(X, gmm_lbl)), 4),
            "ari_gmm_vs_km": round(float(adjusted_rand_score(gmm_lbl, km_lbl)), 4),
            "ari_gmm_vs_ward": round(float(adjusted_rand_score(gmm_lbl, ward_lbl)), 4),
            "nmi_gmm_vs_km": round(float(normalized_mutual_info_score(gmm_lbl, km_lbl)), 4),
            "gmm_cluster_sizes": [int((gmm_lbl == c).sum()) for c in range(k)],
            "gmm_cluster_mean_z": [round(float(drift_ref[gmm_lbl == c].mean()), 4) for c in range(k)],
        }
        eval_rows.append(row)
        fitted_models[k] = {"gmm_lbl": gmm_lbl, "gmm_probs": gmm_probs, "km_lbl": km_lbl, "ward_lbl": ward_lbl}
        print(
            f"  k={k}: BIC={row['gmm_bic']:.1f} | Sil(GMM/KM/Ward)="
            f"{row['gmm_silhouette']:.4f}/{row['km_silhouette']:.4f}/{row['ward_silhouette']:.4f} | "
            f"ARI(GMM-KM)={row['ari_gmm_vs_km']:.4f} | sizes={row['gmm_cluster_sizes']}",
            flush=True,
        )

    # Also compute 1D/2D core-drift-only GMM (on [ensemble_z_d_global, ensemble_z_d_local, bge_m3_z_apd])
    # to check whether dispersion separates an orthogonal polysemy axis vs pure 3-tier drift spectrum!
    X_core = StandardScaler().fit_transform(
        df[["ensemble_z_d_global", "ensemble_z_d_local", "bge_m3_z_apd", "labse_z_apd"]].to_numpy(dtype=np.float64)
    )
    core_eval = []
    core_fitted = {}
    for k in (2, 3, 4):
        gmm_c = GaussianMixture(n_components=k, covariance_type="full", n_init=10, random_state=SEED)
        lbl_c, map_c = order_labels_by_drift(gmm_c.fit_predict(X_core), drift_ref)
        probs_raw = gmm_c.predict_proba(X_core)
        inv_c = {new: old for old, new in map_c.items()}
        probs_c = np.stack([probs_raw[:, inv_c[c]] for c in range(k)], axis=1)
        km_c, _ = order_labels_by_drift(KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X_core), drift_ref)
        ward_c, _ = order_labels_by_drift(AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_core), drift_ref)
        ce = {
            "k": k,
            "gmm_bic": round(float(gmm_c.bic(X_core)), 2),
            "gmm_silhouette": round(float(silhouette_score(X_core, lbl_c)), 4),
            "km_silhouette": round(float(silhouette_score(X_core, km_c)), 4),
            "ward_silhouette": round(float(silhouette_score(X_core, ward_c)), 4),
            "ari_gmm_vs_km": round(float(adjusted_rand_score(lbl_c, km_c)), 4),
            "ari_gmm_vs_ward": round(float(adjusted_rand_score(lbl_c, ward_c)), 4),
            "sizes": [int((lbl_c == c).sum()) for c in range(k)],
            "mean_z": [round(float(drift_ref[lbl_c == c].mean()), 4) for c in range(k)],
        }
        core_eval.append(ce)
        core_fitted[k] = {"gmm_lbl": lbl_c, "gmm_probs": probs_c, "km_lbl": km_c, "ward_lbl": ward_c}
        print(
            f"  [Core-Drift k={k}] BIC={ce['gmm_bic']:.1f} | Sil(GMM/KM/Ward)="
            f"{ce['gmm_silhouette']:.4f}/{ce['km_silhouette']:.4f}/{ce['ward_silhouette']:.4f} | "
            f"ARI(GMM-KM)={ce['ari_gmm_vs_km']:.4f} | sizes={ce['sizes']}",
            flush=True,
        )

    # Attach both Core-Drift 3-regime labels (clean monotone drift tiers aligned with Blank 1999)
    # and Full-10D 3-regime & 4-regime labels
    df = df.copy()
    c3 = core_fitted[3]
    tier3_names = {
        0: "1_True_Cognates",
        1: "2_Partial_Shift",
        2: "3_False_Friends",
    }
    df["cluster_gmm3_id"] = c3["gmm_lbl"]
    df["cluster_gmm3_label"] = df["cluster_gmm3_id"].map(tier3_names)
    df["gmm3_prob_true"] = np.round(c3["gmm_probs"][:, 0], 4)
    df["gmm3_prob_partial"] = np.round(c3["gmm_probs"][:, 1], 4)
    df["gmm3_prob_false"] = np.round(c3["gmm_probs"][:, 2], 4)
    df["cluster_km3_id"] = c3["km_lbl"]
    df["cluster_ward3_id"] = c3["ward_lbl"]

    f3 = fitted_models[3]
    f4 = fitted_models[4]
    df["cluster_full10d_gmm3_id"] = f3["gmm_lbl"]
    df["cluster_full10d_gmm4_id"] = f4["gmm_lbl"]

    # Sub-classify divergent pairs into Homophony-Confounded vs Pure Semantic Shift
    # High homophony in Korean (>= 3 distinct Hanja in NIKL) often drives surface collision in news
    def prelim_mechanism(row):
        cid = row["cluster_gmm3_id"]
        hom = row["kor_homophone_count"]
        if cid == 0:
            return "True_Cognate_Stable"
        if cid == 1:
            return "Partial_Shift_Polysemy_Homophony" if hom >= 4 else "Partial_Shift_Nuance_Register"
        # cid == 2 (False Friends / Strong Divergence)
        if hom >= 3:
            return "Strong_Drift_Homophony_Involved"
        return "Strong_Drift_Pure_False_Friend"

    df["prelim_mechanism_tag"] = df.apply(prelim_mechanism, axis=1)

    # 2D UMAP projection on full 10D standardized drift+dispersion space
    print("[STEP 5A] Computing 2D UMAP projection of all 2,351 cognate pairs...", flush=True)
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.15, metric="euclidean", random_state=SEED)
    umap_xy = reducer.fit_transform(X)
    df["umap_x"] = np.round(umap_xy[:, 0], 5)
    df["umap_y"] = np.round(umap_xy[:, 1], 5)

    # Summarize 3-tier clusters
    tier_summary = []
    for cid in range(3):
        sub = df[df["cluster_gmm3_id"] == cid]
        tier_summary.append(
            {
                "cluster_id": cid,
                "label": tier3_names[cid],
                "count": int(len(sub)),
                "pct": round(100.0 * len(sub) / len(df), 2),
                "mean_ensemble_z": round(float(sub["ensemble_drift_z"].mean()), 4),
                "mean_bge_d_global": round(float(sub["bge_m3_d_global"].mean()), 4),
                "mean_labse_d_global": round(float(sub["labse_d_global"].mean()), 4),
                "mean_bge_d_local_rbo": round(float(sub["bge_m3_d_local_rbo"].mean()), 4),
                "mean_bge_knn_overlap": round(float(sub["bge_m3_knn_overlap_count"].mean()), 2),
                "mean_disp_kor": round(float(sub["bge_m3_disp_kor"].mean()), 4),
                "mean_kor_homophones": round(float(sub["kor_homophone_count"].mean()), 2),
                "pct_ab_ba": round(100.0 * float(sub["is_reversed"].mean()), 2),
            }
        )

    eval_payload = {
        "n_pairs": int(len(df)),
        "full_10d_features": CLUSTER_FEATURES,
        "full_10d_clustering_eval": eval_rows,
        "core_drift_clustering_eval": core_eval,
        "gmm3_tier_summary": tier_summary,
        "mechanism_counts": df["prelim_mechanism_tag"].value_counts().to_dict(),
    }
    return df, eval_payload


def run_sense_disambiguation(df: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    """Usage-level sub-sense clustering (Giulianelli et al., 2020) on BGE-M3 case-study usages."""
    print("[STEP 5B] Running usage-level sub-sense clustering on 16 flagship case studies...", flush=True)
    usages_npz = np.load(BGE_USAGES_NPZ, allow_pickle=True)
    cent_npz = np.load(BGE_CENTROIDS_NPZ, allow_pickle=True)

    vie_words_arr = cent_npz["vie_words"].tolist()
    vie_cent_mat = cent_npz["vie_centroids"].astype(np.float32)
    vie_cent_map = {w: l2_norm(vie_cent_mat[i]) for i, w in enumerate(vie_words_arr)}

    needed_kor = {kw for kw, _ in CASE_STUDIES}
    needed_vie = {vw for _, vw in CASE_STUDIES}

    kor_sents: dict[str, list[str]] = defaultdict(list)
    with open(CTX_KOR_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj["word"] in needed_kor:
                kor_sents[obj["word"]].append(obj["sentence"])

    vie_sents: dict[str, list[str]] = defaultdict(list)
    with open(CTX_VIE_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj["word"] in needed_vie:
                vie_sents[obj["word"]].append(obj["sentence"])

    cases_json = []
    summary_rows = []

    for kw, vw in CASE_STUDIES:
        sub = df[(df["kor_word"] == kw) & (df["vie_word"] == vw)]
        if len(sub) == 0:
            continue
        row = sub.iloc[0]
        k_key = f"kor__{kw}"
        v_key = f"vie__{vw}"
        if k_key not in usages_npz or vw not in vie_cent_map:
            continue

        embs_k = l2_norm(usages_npz[k_key].astype(np.float32))
        sents_k = kor_sents[kw]
        assert len(embs_k) == len(sents_k), f"Length mismatch for {kw}: {len(embs_k)} vs {len(sents_k)}"

        v_cent = vie_cent_map[vw]
        global_dist = float(1.0 - np.dot(l2_norm(embs_k.mean(axis=0)), v_cent))

        # Choose optimal C in {2, 3, 4} by cosine Silhouette (force C=3 for 인상 to inspect all 3 documented senses!)
        best_c = 2
        best_sil = -1.0
        best_labels = None
        cand_ks = (3,) if kw == "인상" else (2, 3, 4)
        for c in cand_ks:
            km = KMeans(n_clusters=c, n_init=20, random_state=SEED)
            lbls = km.fit_predict(embs_k)
            _, cnts = np.unique(lbls, return_counts=True)
            if cnts.min() < 3 and len(cand_ks) > 1:
                continue
            sil = float(silhouette_score(embs_k, lbls, metric="cosine"))
            if sil > best_sil:
                best_sil = sil
                best_c = c
                best_labels = lbls

        if best_labels is None:
            km = KMeans(n_clusters=2, n_init=20, random_state=SEED)
            best_labels = km.fit_predict(embs_k)
            best_c = 2
            best_sil = float(silhouette_score(embs_k, best_labels, metric="cosine"))

        # Characterize each sub-cluster
        clusters_info = []
        for c in range(best_c):
            idxs = np.where(best_labels == c)[0]
            sub_embs = embs_k[idxs]
            mu_c = l2_norm(sub_embs.mean(axis=0))
            dist_to_vie = float(1.0 - np.dot(mu_c, v_cent))
            # Top 3 prototypical sentences closest to cluster centroid
            sims_to_mu = sub_embs @ mu_c
            top3_local = np.argsort(-sims_to_mu)[:3]
            proto_sents = [sents_k[idxs[j]] for j in top3_local]

            # Distinctive co-occurring Korean content words in this cluster
            tok_counter = Counter()
            for idx in idxs:
                for tok in HANGUL_WORD_RE.findall(sents_k[idx]):
                    if kw not in tok and len(tok) >= 2 and tok not in KO_NEWS_STOPWORDS:
                        tok_counter[tok] += 1
            top_kws = [t for t, _ in tok_counter.most_common(8)]

            clusters_info.append(
                {
                    "subcluster_id": int(c),
                    "n_sents": int(len(idxs)),
                    "share_pct": round(100.0 * len(idxs) / len(embs_k), 1),
                    "dist_to_vie": round(dist_to_vie, 4),
                    "top_context_words": top_kws,
                    "exemplar_sentences": proto_sents,
                }
            )

        # Sort sub-clusters by ascending distance to Vietnamese (closest sense first!)
        clusters_info.sort(key=lambda x: x["dist_to_vie"])
        min_dist = clusters_info[0]["dist_to_vie"]
        max_dist = clusters_info[-1]["dist_to_vie"]
        nearest_share = clusters_info[0]["share_pct"]

        # Joint 2D UMAP for hero cases (when Vietnamese usages are also saved)
        umap_coords = None
        if v_key in usages_npz and kw in ("인상", "방문", "정신", "시장", "경제", "평화"):
            embs_v = l2_norm(usages_npz[v_key].astype(np.float32))
            joint = np.vstack([embs_k, embs_v])
            red = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=SEED)
            xy = red.fit_transform(joint)
            # Remap best_labels to sorted-by-distance subcluster index
            old_to_new = {info["subcluster_id"]: rank for rank, info in enumerate(clusters_info)}
            kor_rank_labels = [old_to_new[int(l)] for l in best_labels]
            umap_coords = {
                "kor_x": np.round(xy[: len(embs_k), 0], 4).tolist(),
                "kor_y": np.round(xy[: len(embs_k), 1], 4).tolist(),
                "kor_subcluster": kor_rank_labels,
                "vie_x": np.round(xy[len(embs_k) :, 0], 4).tolist(),
                "vie_y": np.round(xy[len(embs_k) :, 1], 4).tolist(),
            }

        case_entry = {
            "cognate_id": str(row["cognate_id"]),
            "hanja_canon": str(row["hanja_canon"]),
            "order_type": str(row["order_type"]),
            "kor_word": kw,
            "vie_word": vw,
            "kor_homophone_count": int(row["kor_homophone_count"]),
            "cluster_gmm3_label": str(row["cluster_gmm3_label"]),
            "bge_d_global": round(global_dist, 4),
            "sense_min_dist": round(min_dist, 4),
            "sense_max_dist": round(max_dist, 4),
            "sense_gap": round(global_dist - min_dist, 4),
            "sense_spread": round(max_dist - min_dist, 4),
            "n_subclusters": best_c,
            "silhouette": round(best_sil, 4),
            "nearest_subcluster_share_pct": nearest_share,
            "subclusters": clusters_info,
            "umap_joint": umap_coords,
        }
        cases_json.append(case_entry)
        summary_rows.append(
            {
                "cognate_id": case_entry["cognate_id"],
                "hanja_canon": case_entry["hanja_canon"],
                "order_type": case_entry["order_type"],
                "kor_word": kw,
                "vie_word": vw,
                "kor_homophones": case_entry["kor_homophone_count"],
                "gmm3_tier": case_entry["cluster_gmm3_label"],
                "bge_d_global": case_entry["bge_d_global"],
                "nearest_sense_dist": case_entry["sense_min_dist"],
                "farthest_sense_dist": case_entry["sense_max_dist"],
                "sense_spread": case_entry["sense_spread"],
                "n_subclusters": best_c,
                "silhouette": case_entry["silhouette"],
                "nearest_sense_share_pct": nearest_share,
                "nearest_sense_keywords": ", ".join(clusters_info[0]["top_context_words"][:5]),
                "farthest_sense_keywords": ", ".join(clusters_info[-1]["top_context_words"][:5]),
            }
        )
        print(
            f"  {kw} ({row['hanja_canon']}) <-> {vw}: D_global={global_dist:.4f} | "
            f"C={best_c} (sil={best_sil:.3f}) | min_sense={min_dist:.4f} ({nearest_share:.0f}%) "
            f"vs max_sense={max_dist:.4f}",
            flush=True,
        )

    return cases_json, pd.DataFrame(summary_rows)


def main():
    df = pd.read_csv(DRIFT_CSV)
    df_clustered, eval_payload = run_spectrum_clustering(df)
    df_clustered.to_csv(OUT_CLUSTERED, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    OUT_EVAL.write_text(json.dumps(eval_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {OUT_CLUSTERED} & {OUT_EVAL}", flush=True)

    cases_json, df_senses = run_sense_disambiguation(df_clustered)
    OUT_SENSE_JSON.write_text(json.dumps(cases_json, indent=2, ensure_ascii=False), encoding="utf-8")
    df_senses.to_csv(OUT_SENSE_CSV, index=False, encoding="utf-8-sig")
    print(f"[SAVED] {OUT_SENSE_JSON} & {OUT_SENSE_CSV}", flush=True)


if __name__ == "__main__":
    main()
