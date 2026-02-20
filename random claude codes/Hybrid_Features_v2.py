"""
Complete Hybrid Pipeline: DP-GMM + Sticky-HMM + Similarity Network

Combines the best of both approaches:
1. Reweight features (structure > texture)
2. DP-GMM clustering (automatic state detection)
3. Sticky-HMM smoothing (temporal coherence)
4. Hybrid network (temporal + similarity edges)
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional, List
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import BayesianGaussianMixture
from sklearn.decomposition import FactorAnalysis
import warnings


def reweight_features_for_structure(
    event_feats: np.ndarray,
    feature_names: List[str],
    harmonic_weight: float = 4.0,
    rhythmic_weight: float = 2.5,
    timbre_weight: float = 0.5,
) -> np.ndarray:
    """
    Reweight features to emphasize STRUCTURE over TEXTURE.
    
    Your features are 61% MFCC (timbre), which makes Chorus 1 ≠ Chorus 2.
    Solution: Drastically amplify harmonic/rhythmic, suppress timbre.
    
    Args:
        event_feats: (n_events, n_features).
        feature_names: Feature name list.
        harmonic_weight: 4.0 = emphasize pitch/chroma heavily.
        rhythmic_weight: 2.5 = emphasize rhythm.
        timbre_weight: 0.5 = suppress MFCC.
    
    Returns:
        Reweighted features.
    """
    X = np.asarray(event_feats, dtype=float)
    X_weighted = X.copy()
    
    for i, name in enumerate(feature_names):
        if 'hpcp' in name or 'chroma' in name:
            X_weighted[:, i] *= harmonic_weight
        elif 'onset' in name or 'tempogram' in name:
            X_weighted[:, i] *= rhythmic_weight
        elif 'mfcc' in name or 'spec_' in name:
            X_weighted[:, i] *= timbre_weight
        elif 'cqt' in name:
            X_weighted[:, i] *= (harmonic_weight * 0.7)
    
    scaler = StandardScaler()
    X_weighted = scaler.fit_transform(X_weighted)
    
    return X_weighted


def cluster_events_dp_gmm(
    event_feats: np.ndarray,
    dp_concentration: float = 1.5,
    max_components: int = 80,
    rare_min_count: int = 3,
    rare_merge_dist: float = 8.0,
    random_state: int = 42,
) -> Tuple[np.ndarray, Optional[BayesianGaussianMixture]]:
    """DP-GMM clustering with rare cluster merging."""
    X = np.asarray(event_feats, dtype=float)
    
    if np.any(~np.isfinite(X)):
        raise ValueError("event_feats contains NaN or Inf")
    
    n_events = X.shape[0]
    if n_events == 0:
        return np.empty((0,), dtype=int), None
    
    bgmm = BayesianGaussianMixture(
        n_components=max_components,
        covariance_type="full",
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=dp_concentration,
        max_iter=1000,
        n_init=1,
        random_state=random_state,
    )
    
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        raw_labels = bgmm.fit_predict(X)
    
    unique_labels, counts = np.unique(raw_labels, return_counts=True)
    comp_counts = dict(zip(unique_labels.tolist(), counts.tolist()))
    comp_means = bgmm.means_
    
    active_comps = sorted(comp_counts.keys())
    active_counts = np.array([comp_counts[c] for c in active_comps], dtype=int)
    
    major_mask = active_counts >= rare_min_count
    major_comps = [c for c, is_major in zip(active_comps, major_mask) if is_major]
    rare_comps = [c for c, is_major in zip(active_comps, major_mask) if not is_major]
    
    labels_merged = raw_labels.copy()
    
    if len(major_comps) > 0 and len(rare_comps) > 0:
        major_means = np.stack([comp_means[c] for c in major_comps], axis=0)
        
        for rc in rare_comps:
            mean_rare = comp_means[rc]
            dists = np.linalg.norm(major_means - mean_rare[None, :], axis=1)
            closest_idx = int(np.argmin(dists))
            closest_major = major_comps[closest_idx]
            min_dist = float(dists[closest_idx])
            
            if min_dist <= rare_merge_dist:
                labels_merged[labels_merged == rc] = closest_major
    
    final_unique = np.sort(np.unique(labels_merged))
    comp_to_new = {old: new for new, old in enumerate(final_unique)}
    final_labels = np.array([comp_to_new[label] for label in labels_merged], dtype=int)
    
    return final_labels, bgmm


def smooth_states_sticky_hmm(
    labels: np.ndarray,
    event_feats: np.ndarray,
    kappa_base: float = 15.0,
    alpha: float = 0.3,
    adaptive_kappa: bool = True,
) -> np.ndarray:
    """Sticky-HMM smoothing with high stickiness."""
    X = np.asarray(event_feats, dtype=float)
    labels = np.asarray(labels, dtype=int)
    
    if np.any(~np.isfinite(X)):
        raise ValueError("event_feats contains NaN or Inf")
    
    n_events = X.shape[0]
    if n_events == 0:
        return np.empty((0,), dtype=int)
    
    unique_labels = np.sort(np.unique(labels))
    label_to_state = {old: new for new, old in enumerate(unique_labels)}
    states_init = np.array([label_to_state[l] for l in labels], dtype=int)
    
    K = len(unique_labels)
    D = X.shape[1]
    EPS = 1e-8
    
    means = np.zeros((K, D), dtype=float)
    vars_diag = np.zeros((K, D), dtype=float)
    
    for k in range(K):
        idx = np.where(states_init == k)[0]
        if idx.size == 0:
            means[k] = 0.0
            vars_diag[k] = 1.0
        else:
            Xk = X[idx]
            means[k] = Xk.mean(axis=0)
            vars_diag[k] = np.maximum(Xk.var(axis=0), 1e-6)
    
    if adaptive_kappa:
        mean_var_per_state = vars_diag.mean(axis=1)
        coherence = 1.0 / (mean_var_per_state + EPS)
        coherence /= (coherence.mean() + EPS)
        kappa = kappa_base * coherence
    else:
        kappa = np.full(K, kappa_base, dtype=float)
    
    trans_weights = np.full((K, K), alpha, dtype=float)
    for k in range(K):
        trans_weights[k, k] += kappa[k]
    
    row_sums = trans_weights.sum(axis=1, keepdims=True)
    A = trans_weights / np.maximum(row_sums, EPS)
    logA = np.log(np.maximum(A, EPS))
    
    counts = np.bincount(states_init, minlength=K).astype(float)
    pi = (counts + 1.0) / (counts.sum() + K)
    log_pi = np.log(np.maximum(pi, EPS))
    
    const_terms = 0.5 * np.sum(np.log(2.0 * np.pi * vars_diag), axis=1)
    
    log_emiss = np.empty((n_events, K), dtype=float)
    for t in range(n_events):
        x = X[t]
        diff_sq = (x[None, :] - means) ** 2
        quad_term = 0.5 * np.sum(diff_sq / vars_diag, axis=1)
        log_emiss[t] = -(const_terms + quad_term)
    
    delta = np.empty((n_events, K), dtype=float)
    psi = np.zeros((n_events, K), dtype=int)
    
    delta[0] = log_pi + log_emiss[0]
    
    for t in range(1, n_events):
        prev_scores = delta[t - 1][:, None] + logA
        psi[t] = np.argmax(prev_scores, axis=0)
        delta[t] = np.max(prev_scores, axis=0) + log_emiss[t]
    
    states = np.empty(n_events, dtype=int)
    states[-1] = int(np.argmax(delta[-1]))
    for t in range(n_events - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]
    
    return states


def build_hybrid_network(
    states: np.ndarray,
    event_feats: np.ndarray,
    similarity_threshold: float = 0.3,
    use_top_k: bool = True,
    top_k: int = 8,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Build hybrid network: TEMPORAL + SIMILARITY edges.
    
    NEW: Uses top-k approach instead of fixed threshold!
    Each state connects to its k most similar neighbors.
    
    Args:
        states: State sequence.
        event_feats: Feature matrix.
        similarity_threshold: Minimum cosine similarity (if not using top-k).
        use_top_k: Use top-k approach (recommended).
        top_k: Number of most similar neighbors to connect.
    
    Returns:
        adjacency: Binary adjacency matrix.
        metadata: Edge statistics.
    """
    states = np.asarray(states, dtype=int)
    X = np.asarray(event_feats, dtype=float)
    
    n_events = states.size
    K = len(np.unique(states))
    
    A_temporal = np.zeros((K, K), dtype=float)
    A_similarity = np.zeros((K, K), dtype=float)
    
    # 1) TEMPORAL EDGES
    for t in range(n_events - 1):
        i, j = states[t], states[t + 1]
        A_temporal[i, j] += 1.0
    
    A_temporal = (A_temporal > 0).astype(float)
    
    # 2) Compute state centroids
    state_centroids = np.zeros((K, X.shape[1]), dtype=float)
    for k in range(K):
        mask = states == k
        if mask.sum() > 0:
            state_centroids[k] = X[mask].mean(axis=0)
    
    # 3) SIMILARITY EDGES
    sim_matrix = cosine_similarity(state_centroids)
    np.fill_diagonal(sim_matrix, -np.inf)  # Exclude self
    
    if use_top_k:
        # Each state connects to top-k most similar states
        for i in range(K):
            similarities = sim_matrix[i]
            # Find top-k indices
            if K > top_k + 1:
                top_k_indices = np.argpartition(similarities, -top_k)[-top_k:]
                A_similarity[i, top_k_indices] = 1.0
            else:
                # If fewer than k states, connect to all
                A_similarity[i, similarities > -np.inf] = 1.0
    else:
        # Threshold-based
        A_similarity = (sim_matrix >= similarity_threshold).astype(float)
    
    np.fill_diagonal(A_similarity, 0)
    
    # 4) COMBINE
    A_combined = np.maximum(A_temporal, A_similarity)
    
    # 5) Statistics
    n_temporal = int(A_temporal.sum())
    n_similarity = int(A_similarity.sum())
    n_both = int(np.sum(np.logical_and(A_temporal > 0, A_similarity > 0)))
    n_total = int(A_combined.sum())
    
    density = n_total / float(K * (K - 1)) if K > 1 else 0.0
    
    # Compute triangles
    A_bool = (A_combined > 0).astype(int)
    A3 = np.linalg.matrix_power(A_bool, 3)
    n_triangles = int(np.trace(A3) / 6)
    
    # Clustering coefficient
    clustering_coeffs = []
    for i in range(K):
        neighbors = np.where(A_bool[i] > 0)[0]
        k_i = len(neighbors)
        if k_i < 2:
            clustering_coeffs.append(0.0)
        else:
            edges_among = A_bool[np.ix_(neighbors, neighbors)].sum() / 2
            possible = k_i * (k_i - 1) / 2
            clustering_coeffs.append(edges_among / possible)
    
    avg_clustering = float(np.mean(clustering_coeffs)) if clustering_coeffs else 0.0
    
    metadata = {
        "n_states": K,
        "n_temporal_edges": n_temporal,
        "n_similarity_edges": n_similarity,
        "n_overlapping_edges": n_both,
        "n_total_edges": n_total,
        "density": density,
        "n_triangles": n_triangles,
        "avg_clustering": avg_clustering,
    }
    
    return A_combined, metadata


def analyze_song_complete(
    event_feats: np.ndarray,
    feature_names: List[str],
    audio_duration_sec: float,
    n_factors: int = 12,
    dp_concentration: float = 1.5,
    max_components: int = 80,
    harmonic_weight: float = 4.0,
    sticky_kappa: float = 15.0,
    similarity_top_k: int = 8,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    COMPLETE PIPELINE: Everything combined!
    
    1. Reweight features (structure > texture)
    2. Factor Analysis (dimensionality reduction)
    3. DP-GMM (automatic clustering)
    4. Sticky-HMM (temporal smoothing)
    5. Hybrid network (temporal + similarity)
    
    Args:
        event_feats: Feature matrix (n_events, n_features).
        feature_names: List of feature names.
        audio_duration_sec: Audio duration.
        n_factors: Latent factors for FA.
        dp_concentration: DP concentration (higher = more clusters).
        max_components: Max clusters for DP-GMM.
        harmonic_weight: Weight for harmonic features (4.0 = strong).
        sticky_kappa: HMM stickiness (15.0 = very sticky).
        similarity_top_k: Connect to k most similar states.
        random_state: Random seed.
    
    Returns:
        Complete analysis results.
    """
    X = np.asarray(event_feats, dtype=float)
    n_events = X.shape[0]
    
    print(f"\n🎵 Complete Hybrid Analysis ({audio_duration_sec/60:.1f} min, {n_events} events)")
    
    # 1) Reweight features
    print(f"📊 Reweighting features (harmonic×{harmonic_weight}, timbre×0.5)...")
    X_weighted = reweight_features_for_structure(
        X, feature_names,
        harmonic_weight=harmonic_weight,
        rhythmic_weight=2.5,
        timbre_weight=0.5,
    )
    
    # 2) Factor Analysis
    print(f"✓ Factor Analysis ({n_factors} factors)...")
    fa = FactorAnalysis(n_components=n_factors, random_state=random_state)
    Z = fa.fit_transform(X_weighted)
    
    # 3) DP-GMM
    print(f"✓ DP-GMM (max={max_components}, concentration={dp_concentration})...")
    raw_labels, bgmm = cluster_events_dp_gmm(
        event_feats=Z,
        dp_concentration=dp_concentration,
        max_components=max_components,
        rare_min_count=3,
        rare_merge_dist=8.0,
        random_state=random_state,
    )
    print(f"  → {len(np.unique(raw_labels))} initial clusters")
    
    # 4) Sticky-HMM
    print(f"✓ Sticky-HMM smoothing (kappa={sticky_kappa})...")
    states = smooth_states_sticky_hmm(
        labels=raw_labels,
        event_feats=Z,
        kappa_base=sticky_kappa,
        alpha=0.3,
        adaptive_kappa=True,
    )
    K = len(np.unique(states))
    print(f"  → {K} smoothed states")
    
    # 5) Hybrid network
    print(f"✓ Building hybrid network (top-{similarity_top_k} similarity)...")
    A, net_meta = build_hybrid_network(
        states=states,
        event_feats=Z,
        use_top_k=True,
        top_k=similarity_top_k,
    )
    
    # 6) Statistics
    unique_states, counts = np.unique(states, return_counts=True)
    occupancies = counts / float(n_events)
    
    out_degrees = A.sum(axis=1)
    
    print(f"\n📈 RESULTS:")
    print(f"   States: {K}")
    print(f"   Temporal edges: {net_meta['n_temporal_edges']}")
    print(f"   Similarity edges: {net_meta['n_similarity_edges']}")
    print(f"   Total edges: {net_meta['n_total_edges']}")
    print(f"   Density: {net_meta['density']:.3f}")
    print(f"   Max occupancy: {occupancies.max():.1%}")
    print(f"   Mean occupancy: {occupancies.mean():.1%}")
    print(f"   Out-degree: min={out_degrees.min():.0f}, max={out_degrees.max():.0f}, "
          f"mean={out_degrees.mean():.1f}")
    print(f"   Triangles: {net_meta['n_triangles']}")
    print(f"   Clustering coeff: {net_meta['avg_clustering']:.3f}\n")
    
    return {
        "states": states,
        "raw_labels": raw_labels,
        "n_states": K,
        "adjacency": A,
        "occupancies": occupancies,
        "network_metadata": net_meta,
        "stats": {
            "n_states": K,
            "n_edges": net_meta['n_total_edges'],
            "density": net_meta['density'],
            "max_occupancy": float(occupancies.max()),
            "mean_occupancy": float(occupancies.mean()),
            "out_degree_mean": float(out_degrees.mean()),
            "out_degree_max": int(out_degrees.max()),
            "n_triangles": net_meta['n_triangles'],
            "avg_clustering": net_meta['avg_clustering'],
        },
        "features_weighted": X_weighted,
        "features_latent": Z,
        "fa_model": fa,
    }