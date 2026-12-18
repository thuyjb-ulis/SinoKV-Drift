"""
Step 4 Mathematical Metrics Library (Outline Section 5.3).

Implements all five exact distributional semantic drift measures:
  1. Contextual Centroid v_L(w) (L2-normalized mean of L2-normalized usage embeddings)
  2. Global Cosine Drift: D_global = 1 - cos(v_kor, v_vie)
  3. Average Pairwise Distance (APD, Giulianelli et al., 2020):
     Exact algebraic form over unit usage vectors: APD = 1 - dot(mean_raw_kor, mean_raw_vie)
  4. Intra-lingual Polysemy Dispersion (exact average pairwise cosine distance within M usages):
     Disp_L(w) = (M / (M - 1)) * (1 - ||mean_raw_L||_2^2)
  5. Local k-NN Neighborhood Drift (Hamilton et al., 2016b, k = 25):
     Both Jaccard distance (1 - |A ∩ B| / |A ∪ B|) and Rank-Biased Overlap (1 - RBO(A, B, p=0.9))
     computed over aligned cognate pair indices in each language's semantic space.
  6. Sense-level Min-Distance (Giulianelli et al., 2020):
     K-Means clustering (C in {2, 3, 4}, optimal C via Silhouette score) on Korean usage vectors
     to compute min_c [1 - cos(mu_c, v_vie)] and separate polysemy/homophony from true drift.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def l2_normalize(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows of a 2D array (or a 1D vector) in float32."""
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, eps)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


def summarize_word_usages(unit_embs: np.ndarray) -> dict[str, np.ndarray | float | int]:
    """
    Given M L2-normalized usage embeddings (shape [M, D]) for a single word:
      - mean_raw: (1/M) * sum(e_i)  (NOT re-normalized; used for exact APD & dispersion)
      - centroid: L2-normalized mean_raw  (v_L(w) for Global Cosine Drift & k-NN)
      - dispersion: exact mean pairwise cosine distance across all i != j pairs
      - centroid_norm: ||mean_raw||_2 in [0, 1] (inverse dispersion / semantic concentration)
    """
    embs = l2_normalize(unit_embs)
    m = int(embs.shape[0])
    mean_raw = embs.mean(axis=0, dtype=np.float64).astype(np.float32)
    norm_sq = float(np.dot(mean_raw.astype(np.float64), mean_raw.astype(np.float64)))
    centroid_norm = float(np.sqrt(max(norm_sq, 0.0)))
    centroid = (mean_raw / max(centroid_norm, 1e-12)).astype(np.float32)

    if m > 1:
        dispersion = (m / (m - 1.0)) * max(0.0, 1.0 - norm_sq)
    else:
        dispersion = 0.0

    return {
        "n_usages": m,
        "mean_raw": mean_raw,
        "centroid": centroid,
        "centroid_norm": centroid_norm,
        "dispersion": float(dispersion),
    }


def compute_sense_clusters(
    unit_embs: np.ndarray,
    k_range: tuple[int, ...] = (2, 3, 4),
    random_state: int = 42,
    min_usages: int = 12,
) -> dict[str, np.ndarray | float | int]:
    """
    Partition a word's usage embeddings into C sub-sense centroids via K-Means (best Silhouette).
    Returns optimal cluster centroids (L2-normalized), cluster weights, best_k, and best_silhouette.
    """
    embs = l2_normalize(unit_embs)
    m = embs.shape[0]
    fallback_centroid = l2_normalize(embs.mean(axis=0))[None, :]
    if m < min_usages:
        return {
            "best_k": 1,
            "best_silhouette": 0.0,
            "sense_centroids": fallback_centroid,
            "sense_weights": np.array([1.0], dtype=np.float32),
        }

    best_k = 1
    best_sil = -1.0
    best_centroids = fallback_centroid
    best_weights = np.array([1.0], dtype=np.float32)

    for k in k_range:
        if k >= m - 1:
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(embs)
        unique_labels, counts = np.unique(labels, return_counts=True)
        if len(unique_labels) < 2:
            continue
        # Avoid degenerate singleton-only clusters dominating Silhouette
        if counts.min() < 2:
            continue
        sil = float(silhouette_score(embs, labels, metric="cosine"))
        if sil > best_sil:
            best_sil = sil
            best_k = k
            cents = np.stack(
                [l2_normalize(embs[labels == c].mean(axis=0)) for c in unique_labels],
                axis=0,
            ).astype(np.float32)
            weights = (counts / counts.sum()).astype(np.float32)
            best_centroids = cents
            best_weights = weights

    return {
        "best_k": int(best_k),
        "best_silhouette": float(max(best_sil, 0.0)),
        "sense_centroids": best_centroids,
        "sense_weights": best_weights,
    }


def rbo_score(list_a: list[int], list_b: list[int], p: float = 0.9) -> float:
    """Finite-depth extrapolated Rank-Biased Overlap (Webber et al., 2010) in [0, 1]."""
    k = min(len(list_a), len(list_b))
    if k == 0:
        return 0.0
    set_a: set[int] = set()
    set_b: set[int] = set()
    summation = 0.0
    for d in range(1, k + 1):
        set_a.add(list_a[d - 1])
        set_b.add(list_b[d - 1])
        overlap = len(set_a & set_b)
        summation += (overlap / d) * (p ** (d - 1))
    # Extrapolated RBO (RBO_EXT)
    final_overlap = len(set_a & set_b)
    return float((1.0 - p) * summation + (final_overlap / k) * (p**k))


def compute_local_knn_drift(
    kor_centroids: np.ndarray,
    vie_centroids: np.ndarray,
    kor_words: list[str],
    vie_words: list[str],
    k: int = 25,
) -> dict[str, np.ndarray]:
    """
    Compute Local k-NN Neighborhood Drift (Hamilton et al., 2016b) across N cognate pairs.

    For each cognate pair i:
      - N_k(kor_i): top-k nearest cognate pair indices j != i in Korean centroid space
                    (excluding duplicate kor_word rows so identical Korean words don't fill k-NN)
      - N_k(vie_i): top-k nearest cognate pair indices j != i in Vietnamese centroid space
                    (excluding duplicate vie_word rows)
      - D_local_jaccard = 1 - |N_k(kor_i) ∩ N_k(vie_i)| / |N_k(kor_i) ∪ N_k(vie_i)|
      - D_local_rbo     = 1 - RBO_EXT(N_k(kor_i), N_k(vie_i), p=0.9)
    """
    vk = l2_normalize(kor_centroids)
    vv = l2_normalize(vie_centroids)
    n = vk.shape[0]
    k_eff = min(k, n - 1)

    sim_k = vk @ vk.T
    sim_v = vv @ vv.T

    d_jaccard = np.zeros(n, dtype=np.float32)
    d_rbo = np.zeros(n, dtype=np.float32)
    overlap_cnt = np.zeros(n, dtype=np.int32)

    # Pre-group indices by exact word string to mask duplicate surface forms cleanly
    kor_same_groups: dict[str, list[int]] = {}
    vie_same_groups: dict[str, list[int]] = {}
    for idx, w in enumerate(kor_words):
        kor_same_groups.setdefault(w, []).append(idx)
    for idx, w in enumerate(vie_words):
        vie_same_groups.setdefault(w, []).append(idx)

    for i in range(n):
        row_k = sim_k[i].copy()
        row_k[kor_same_groups[kor_words[i]]] = -2.0

        row_v = sim_v[i].copy()
        row_v[vie_same_groups[vie_words[i]]] = -2.0

        # Extract top-k sorted indices
        top_k_idx = np.argpartition(-row_k, k_eff)[:k_eff]
        top_k_sorted = top_k_idx[np.argsort(-row_k[top_k_idx])].tolist()

        top_v_idx = np.argpartition(-row_v, k_eff)[:k_eff]
        top_v_sorted = top_v_idx[np.argsort(-row_v[top_v_idx])].tolist()

        set_k, set_v = set(top_k_sorted), set(top_v_sorted)
        inter = len(set_k & set_v)
        union = len(set_k | set_v)
        overlap_cnt[i] = inter
        d_jaccard[i] = 1.0 - (inter / union if union > 0 else 0.0)
        d_rbo[i] = 1.0 - rbo_score(top_k_sorted, top_v_sorted, p=0.9)

    return {
        "d_local_jaccard": d_jaccard,
        "d_local_rbo": d_rbo,
        "knn_overlap_count": overlap_cnt,
    }


def compute_pair_metrics(
    active_df,
    kor_stats: dict[str, dict],
    vie_stats: dict[str, dict],
    kor_senses: dict[str, dict] | None = None,
    k_nn: int = 25,
) -> dict[str, np.ndarray]:
    """Compute Global Cosine Drift, exact APD, Dispersions, Local k-NN Drift, and Sense Min-Distance."""
    kor_words = active_df["kor_word"].astype(str).tolist()
    vie_words = active_df["vie_word"].astype(str).tolist()
    n = len(kor_words)

    vk = np.stack([kor_stats[w]["centroid"] for w in kor_words], axis=0)
    vv = np.stack([vie_stats[w]["centroid"] for w in vie_words], axis=0)
    mk = np.stack([kor_stats[w]["mean_raw"] for w in kor_words], axis=0)
    mv = np.stack([vie_stats[w]["mean_raw"] for w in vie_words], axis=0)

    # 1. Global Cosine Drift: 1 - cos(v_kor, v_vie)
    cos_global = np.sum(vk * vv, axis=1)
    d_global = (1.0 - cos_global).astype(np.float32)

    # 2. Exact Average Pairwise Distance (APD): 1 - dot(mean_raw_kor, mean_raw_vie)
    apd = (1.0 - np.sum(mk * mv, axis=1)).astype(np.float32)

    # 3. Intra-lingual Polysemy Dispersions
    disp_kor = np.array([kor_stats[w]["dispersion"] for w in kor_words], dtype=np.float32)
    disp_vie = np.array([vie_stats[w]["dispersion"] for w in vie_words], dtype=np.float32)

    # 4. Local k-NN Neighborhood Drift (k = 25)
    knn = compute_local_knn_drift(vk, vv, kor_words, vie_words, k=k_nn)

    out = {
        "cos_global": cos_global.astype(np.float32),
        "d_global": d_global,
        "apd": apd,
        "disp_kor": disp_kor,
        "disp_vie": disp_vie,
        "d_local_jaccard": knn["d_local_jaccard"],
        "d_local_rbo": knn["d_local_rbo"],
        "knn_overlap_count": knn["knn_overlap_count"],
    }

    # 5. Sense-level Min-Distance (separating homophony/polysemy from complete drift)
    if kor_senses is not None:
        sense_min_drift = np.zeros(n, dtype=np.float32)
        sense_best_k = np.ones(n, dtype=np.int32)
        sense_sil = np.zeros(n, dtype=np.float32)
        sense_best_weight = np.ones(n, dtype=np.float32)

        for i, (kw, vw) in enumerate(zip(kor_words, vie_words)):
            sc = kor_senses[kw]
            cents = sc["sense_centroids"]  # [C, D]
            weights = sc["sense_weights"]  # [C]
            sims = cents @ vv[i]
            best_idx = int(np.argmax(sims))
            sense_min_drift[i] = float(1.0 - sims[best_idx])
            sense_best_k[i] = int(sc["best_k"])
            sense_sil[i] = float(sc["best_silhouette"])
            sense_best_weight[i] = float(weights[best_idx])

        out["sense_min_drift"] = sense_min_drift
        out["sense_drift_gap"] = (d_global - sense_min_drift).astype(np.float32)
        out["kor_sense_best_k"] = sense_best_k
        out["kor_sense_silhouette"] = sense_sil
        out["kor_best_sense_weight"] = sense_best_weight

    return out
