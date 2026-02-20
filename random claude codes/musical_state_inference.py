"""
Complexity-Driven Musical State Inference Pipeline.

This module automatically detects the intrinsic complexity of music from features
and adapts clustering parameters accordingly - NOT based on duration.
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional
from sklearn.mixture import BayesianGaussianMixture
from sklearn.decomposition import FactorAnalysis
from sklearn.cluster import KMeans
from scipy.stats import entropy as scipy_entropy
import warnings


# ============================================
# Intrinsic Complexity Estimation
# ============================================

def estimate_feature_complexity(
    event_feats: np.ndarray,
) -> Dict[str, float]:
    """
    Measure intrinsic complexity from features alone (no time info).
    
    Complexity indicators:
    1. Feature variance (high variance = more diverse)
    2. Feature entropy (distribution spread)
    3. Temporal autocorrelation (repetitive vs chaotic)
    4. Local feature changes (stability vs volatility)
    5. Intrinsic dimensionality (PCA-based)
    
    Args:
        event_feats: Feature matrix (n_events, n_features).
    
    Returns:
        Dictionary of complexity metrics (all normalized 0-1).
    """
    X = np.asarray(event_feats, dtype=float)
    n_events, n_features = X.shape
    
    if n_events < 10:
        return {
            "variance_complexity": 0.5,
            "entropy_complexity": 0.5,
            "temporal_complexity": 0.5,
            "volatility_complexity": 0.5,
            "dimensionality_complexity": 0.5,
            "overall_complexity": 0.5,
        }
    
    # 1) VARIANCE COMPLEXITY
    # Use coefficient of variation (CV) to measure relative spread
    # Works better with pre-normalized features
    means = np.abs(np.mean(X, axis=0)) + 1e-8
    stds = np.std(X, axis=0)
    cvs = stds / means  # Coefficient of variation
    cvs = np.clip(cvs, 0, 5)  # Cap extreme values
    variance_complexity = float(np.mean(cvs) / 5.0)  # Normalize to [0,1]
    
    # 2) ENTROPY COMPLEXITY
    # Measure distribution entropy per feature (using standardized data)
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    entropies = []
    for f in range(n_features):
        # Use standardized range [-3, 3] for binning
        hist, _ = np.histogram(X_std[:, f], bins=30, range=(-3, 3))
        hist = hist + 1  # Smoothing
        prob = hist / hist.sum()
        ent = scipy_entropy(prob)
        entropies.append(ent)
    
    max_entropy = np.log(30)  # Maximum for uniform distribution
    entropy_complexity = float(np.mean(entropies) / max_entropy)
    
    # 3) TEMPORAL AUTOCORRELATION COMPLEXITY
    # Low autocorrelation = more unpredictable (higher complexity)
    # Use standardized features for fair comparison
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    autocorrs = []
    for f in range(min(n_features, 30)):  # Sample features for speed
        if n_events > 20:
            x = X_std[:, f]
            x_centered = x - np.mean(x)
            autocorr = np.correlate(x_centered, x_centered, mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            # Measure decay at lag 5
            lag_5_corr = autocorr[5] / (autocorr[0] + 1e-8) if len(autocorr) > 5 else 0.5
            autocorrs.append(abs(lag_5_corr))
    
    avg_autocorr = float(np.mean(autocorrs)) if autocorrs else 0.5
    temporal_complexity = 1.0 - avg_autocorr  # Low autocorr = high complexity
    
    # 4) VOLATILITY COMPLEXITY
    # Measure local feature changes (first derivative)
    # Use raw features to capture actual magnitude of changes
    if n_events > 1:
        diffs = np.diff(X, axis=0)
        # Normalize by feature std to make comparable
        feature_stds = np.std(X, axis=0) + 1e-8
        normalized_diffs = np.abs(diffs) / feature_stds[None, :]
        volatility = float(np.mean(normalized_diffs))
        volatility_complexity = np.clip(volatility / 2.0, 0.0, 1.0)  # Scale to [0,1]
    else:
        volatility_complexity = 0.5
    
    # 5) DIMENSIONALITY COMPLEXITY
    # How many dimensions needed to explain 90% variance?
    feature_vars_sorted = np.sort(np.var(X, axis=0))[::-1]
    cumsum_var = np.cumsum(feature_vars_sorted) / (feature_vars_sorted.sum() + 1e-8)
    n_dims_90 = int(np.searchsorted(cumsum_var, 0.90) + 1)
    dimensionality_complexity = float(n_dims_90 / n_features)  # More dims = more complex
    
    # OVERALL COMPLEXITY (weighted average)
    # Emphasize temporal and volatility for music (they matter most)
    overall = (
        0.20 * variance_complexity +
        0.15 * entropy_complexity +
        0.30 * temporal_complexity +  # Most important for music
        0.25 * volatility_complexity +  # Second most important
        0.10 * dimensionality_complexity
    )
    
    return {
        "variance_complexity": variance_complexity,
        "entropy_complexity": entropy_complexity,
        "temporal_complexity": temporal_complexity,
        "volatility_complexity": volatility_complexity,
        "dimensionality_complexity": dimensionality_complexity,
        "overall_complexity": overall,
    }


def estimate_optimal_parameters(
    event_feats: np.ndarray,
    audio_duration_sec: float,
    target_min_states: int = 30,
    target_max_states: int = 128,
) -> Dict[str, Any]:
    """
    Estimate parameters based on INTRINSIC COMPLEXITY, with duration as secondary factor.
    
    Philosophy:
    - Complex music (death metal, jazz) → more states
    - Simple music (ambient, minimalist) → fewer states
    - Duration only affects stickiness and pruning, not state count
    
    Args:
        event_feats: Feature matrix (n_events, n_features).
        audio_duration_sec: Duration in seconds (for context only).
        target_min_states: Minimum desired states.
        target_max_states: Maximum desired states.
    
    Returns:
        Dictionary with recommended parameters.
    """
    X = np.asarray(event_feats, dtype=float)
    n_events, n_features = X.shape
    duration_min = audio_duration_sec / 60.0
    
    # MEASURE INTRINSIC COMPLEXITY
    complexity_metrics = estimate_feature_complexity(X)
    complexity = complexity_metrics["overall_complexity"]
    
    print(f"🔍 Complexity analysis:")
    print(f"   Overall: {complexity:.3f} | Variance: {complexity_metrics['variance_complexity']:.3f} | "
          f"Entropy: {complexity_metrics['entropy_complexity']:.3f}")
    print(f"   Temporal: {complexity_metrics['temporal_complexity']:.3f} | "
          f"Volatility: {complexity_metrics['volatility_complexity']:.3f}")
    
    # 1) LATENT FACTORS: Based on dimensionality complexity
    n_dims_90 = int(complexity_metrics['dimensionality_complexity'] * n_features)
    n_factors = np.clip(n_dims_90, 4, 20)
    
    # 2) MAX COMPONENTS: Driven by complexity, modulated by length
    # Base on complexity (30-128 range)
    base_states = target_min_states + complexity * (target_max_states - target_min_states)
    
    # Length modulation (±20%)
    if duration_min < 3:
        length_factor = 0.85  # Shorter songs get slightly fewer states
    elif duration_min > 20:
        length_factor = 1.15  # Longer songs get slightly more states
    else:
        length_factor = 1.0
    
    max_components = int(base_states * length_factor)
    max_components = np.clip(max_components, target_min_states, target_max_states)
    
    # 3) DP CONCENTRATION: Inversely related to desired components
    # We want ~75-85% of max_components to be active (more aggressive)
    # Higher max_components → lower concentration (spread across more)
    concentration_base = 40.0 / max_components  # Normalize around 40 states
    dp_concentration = 0.8 + concentration_base * 2.5
    dp_concentration = np.clip(dp_concentration, 0.5, 4.0)
    
    # 4) RARE CLUSTER HANDLING
    # Scale with number of events - but more lenient
    rare_min_count = max(3, int(0.005 * n_events))  # ~0.5% of events minimum (was 0.8%)
    
    # Merge distance: scale with complexity
    # High complexity → smaller merge distance (keep distinctions)
    rare_merge_dist = 2.0 + (1.0 - complexity) * 8.0  # Range: 2-10
    
    # 5) TEMPORAL SMOOTHING
    # Base stickiness on temporal complexity
    # High temporal complexity (chaotic) → less sticky (allow quick changes)
    # Low temporal complexity (repetitive) → more sticky (enforce stability)
    temporal_complexity = complexity_metrics['temporal_complexity']
    base_kappa = 10.0 + (1.0 - temporal_complexity) * 20.0  # Range: 10-30
    
    # Modulate by duration (longer songs = slightly stickier)
    duration_factor = 1.0 + (duration_min / 30.0) * 0.5  # Up to +50% for 30min
    sticky_kappa = base_kappa * duration_factor
    sticky_kappa = np.clip(sticky_kappa, 5.0, 40.0)
    
    # 6) PRUNING THRESHOLD
    # Complex music → keep more rare states (they're meaningful transitions)
    # Simple music → prune more aggressively (reduce redundancy)
    # MUCH more lenient than before
    base_prune = 0.005 + (1.0 - complexity) * 0.01  # High complexity → 0.5%, low → 1.5%
    prune_fraction = np.clip(base_prune, 0.003, 0.015)  # Range: 0.3% to 1.5%
    
    # 7) TRANSITION THRESHOLD
    T_min_prob = 0.02
    
    return {
        "n_factors": n_factors,
        "dp_concentration": dp_concentration,
        "max_components": max_components,
        "rare_min_count": rare_min_count,
        "rare_merge_dist": rare_merge_dist,
        "sticky_kappa": sticky_kappa,
        "dirichlet_alpha": 0.5,
        "adaptive_kappa": True,
        "prune_min_fraction": prune_fraction,
        "T_min_prob": T_min_prob,
        "_meta": {
            "n_events": n_events,
            "duration_sec": audio_duration_sec,
            "duration_min": duration_min,
            "complexity": complexity,
            "complexity_metrics": complexity_metrics,
        }
    }


# ============================================
# Clustering Methods
# ============================================

def cluster_events_dp_gmm(
    event_feats: np.ndarray,
    dp_concentration: float = 1.0,
    max_components: int = 50,
    rare_min_count: int = 3,
    rare_merge_dist: float = 5.0,
    random_state: int = 42,
) -> Tuple[np.ndarray, Optional[BayesianGaussianMixture]]:
    """Cluster using Bayesian GMM with DP prior."""
    X = np.asarray(event_feats, dtype=float)
    
    if np.any(~np.isfinite(X)):
        raise ValueError("event_feats contains NaN or Inf values")
    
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
    kappa_base: float = 5.0,
    alpha: float = 1.0,
    adaptive_kappa: bool = True,
) -> np.ndarray:
    """Smooth state sequence using Sticky-HMM."""
    X = np.asarray(event_feats, dtype=float)
    labels = np.asarray(labels, dtype=int)
    
    if np.any(~np.isfinite(X)):
        raise ValueError("event_feats contains NaN or Inf values")
    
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


def prune_states_by_fraction(
    states: np.ndarray,
    min_fraction: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove rare states."""
    states = np.asarray(states, dtype=int)
    T = states.size
    
    if T == 0:
        return states, np.array([], dtype=int)
    
    unique_states, counts = np.unique(states, return_counts=True)
    freqs = counts / float(T)
    
    kept = unique_states[freqs >= min_fraction]
    dropped = unique_states[freqs < min_fraction]
    
    if kept.size == 0:
        return states, unique_states
    
    kept_freqs = freqs[freqs >= min_fraction]
    main_state = int(kept[np.argmax(kept_freqs)])
    
    states_new = states.copy()
    for d in dropped:
        states_new[states_new == d] = main_state
    
    final_unique = np.sort(np.unique(states_new))
    mapping = {old: new for new, old in enumerate(final_unique)}
    states_compact = np.array([mapping[s] for s in states_new], dtype=int)
    
    return states_compact, final_unique


def states_for_time_coverage(states: np.ndarray, coverage: float = 0.95) -> int:
    """States needed for coverage."""
    states = np.asarray(states, dtype=int)
    T = states.size
    
    if T == 0:
        return 0
    
    unique_states, counts = np.unique(states, return_counts=True)
    freqs = counts / float(T)
    
    sorted_indices = np.argsort(freqs)[::-1]
    freqs_sorted = freqs[sorted_indices]
    
    cum_coverage = np.cumsum(freqs_sorted)
    n_states = int(np.searchsorted(cum_coverage, coverage) + 1)
    
    return min(n_states, len(unique_states))


def transition_matrix_from_states(
    states: np.ndarray,
    K: Optional[int] = None,
    smoothing: float = 1e-8,
) -> np.ndarray:
    """Build transition matrix."""
    states = np.asarray(states, dtype=int)
    
    if states.size < 2:
        K_eff = int(np.max(states) + 1) if states.size > 0 else (K or 1)
        return np.eye(K_eff)
    
    if K is None:
        K = int(np.max(states) + 1)
    
    T_mat = np.zeros((K, K), dtype=float)
    for t in range(states.size - 1):
        i, j = states[t], states[t + 1]
        if 0 <= i < K and 0 <= j < K:
            T_mat[i, j] += 1.0
    
    T_mat += smoothing
    row_sums = T_mat.sum(axis=1, keepdims=True)
    T_mat /= np.maximum(row_sums, 1e-10)
    
    return T_mat


def adjacency_from_transition(
    T_mat: np.ndarray,
    min_prob: float = 0.01,
    remove_self_loops: bool = True,
) -> np.ndarray:
    """Create adjacency matrix."""
    A = (T_mat >= min_prob).astype(int)
    
    if remove_self_loops:
        np.fill_diagonal(A, 0)
    
    return A


def compute_network_statistics(A: np.ndarray, states: np.ndarray) -> Dict[str, Any]:
    """Compute network stats."""
    K = A.shape[0]
    
    E = int(A.sum())
    density = E / float(K * (K - 1)) if K > 1 else 0.0
    
    out_degrees = A.sum(axis=1)
    in_degrees = A.sum(axis=0)
    
    mutual = int(np.sum(np.logical_and(A, A.T)) / 2)
    
    T = states.size
    unique_states, counts = np.unique(states, return_counts=True)
    occupancy = counts / float(T) if T > 0 else np.zeros(len(unique_states))
    
    return {
        "n_states": K,
        "n_edges": E,
        "density": density,
        "out_degree_min": int(out_degrees.min()) if K > 0 else 0,
        "out_degree_max": int(out_degrees.max()) if K > 0 else 0,
        "out_degree_mean": float(out_degrees.mean()) if K > 0 else 0.0,
        "mutual_edges": mutual,
        "occupancy_mean": float(occupancy.mean()) if len(occupancy) > 0 else 0.0,
        "occupancy_max": float(occupancy.max()) if len(occupancy) > 0 else 0.0,
        "occupancy_std": float(occupancy.std()) if len(occupancy) > 0 else 0.0,
    }


# ============================================
# Main Pipeline
# ============================================

def analyze_song_adaptive(
    event_feats: np.ndarray,
    audio_duration_sec: float,
    target_min_states: int = 30,
    target_max_states: int = 128,
    random_state: int = 42,
    override_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Complexity-driven analysis pipeline.
    
    Parameters are set based on INTRINSIC COMPLEXITY from features,
    not primarily on duration.
    
    Args:
        event_feats: Feature matrix (n_events, n_features).
        audio_duration_sec: Duration for context.
        target_min_states: Min desired states (30-128 range).
        target_max_states: Max desired states.
        random_state: Random seed.
        override_params: Manual parameter overrides.
    
    Returns:
        Analysis results dictionary.
    """
    X = np.asarray(event_feats, dtype=float)
    
    params = estimate_optimal_parameters(
        event_feats=X,
        audio_duration_sec=audio_duration_sec,
        target_min_states=target_min_states,
        target_max_states=target_max_states,
    )
    
    if override_params:
        params.update(override_params)
    
    print(f"\n🎵 Analyzing song ({params['_meta']['duration_min']:.1f} min, "
          f"{params['_meta']['n_events']} events)")
    print(f"📊 Complexity-driven params: max_states={params['max_components']}, "
          f"factors={params['n_factors']}, kappa={params['sticky_kappa']:.1f}")
    
    fa = FactorAnalysis(n_components=params['n_factors'], random_state=random_state)
    Z = fa.fit_transform(X)
    
    raw_labels, _ = cluster_events_dp_gmm(
        event_feats=Z,
        dp_concentration=params['dp_concentration'],
        max_components=params['max_components'],
        rare_min_count=params['rare_min_count'],
        rare_merge_dist=params['rare_merge_dist'],
        random_state=random_state,
    )
    print(f"✓ DP-GMM: {len(np.unique(raw_labels))} clusters")
    
    states_full = smooth_states_sticky_hmm(
        labels=raw_labels,
        event_feats=Z,
        kappa_base=params['sticky_kappa'],
        alpha=params['dirichlet_alpha'],
        adaptive_kappa=params['adaptive_kappa'],
    )
    K_full = len(np.unique(states_full))
    print(f"✓ HMM smoothing: {K_full} states")
    
    states_pruned, kept_states = prune_states_by_fraction(
        states_full,
        min_fraction=params['prune_min_fraction'],
    )
    K_pruned = len(np.unique(states_pruned))
    print(f"✓ After pruning: {K_pruned} states")
    
    T_mat = transition_matrix_from_states(states_pruned, K=K_pruned)
    A = adjacency_from_transition(T_mat, min_prob=params['T_min_prob'], remove_self_loops=True)
    
    network_stats = compute_network_statistics(A, states_pruned)
    coverage_95 = states_for_time_coverage(states_pruned, coverage=0.95)
    
    print(f"📈 Final: {K_pruned} states, {network_stats['n_edges']} edges, "
          f"density={network_stats['density']:.3f}, coverage_95={coverage_95}\n")
    
    return {
        "raw_labels": raw_labels,
        "states_full": states_full,
        "states_pruned": states_pruned,
        "K_full": K_full,
        "K_pruned": K_pruned,
        "kept_states": kept_states,
        "transition_matrix": T_mat,
        "adjacency": A,
        "stats": {
            **network_stats,
            "coverage_95": coverage_95,
        },
        "parameters_used": params,
        "fa_model": fa,
    }