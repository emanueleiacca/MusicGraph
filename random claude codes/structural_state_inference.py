"""
Structural State Inference - Recognizes Musical Repetition.

This approach uses self-similarity and recurrence to identify when
musical sections repeat (Chorus 1 = Chorus 2), not just timbral texture.
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import uniform_filter1d
import warnings


def compute_self_similarity_matrix(
    features: np.ndarray,
    window_size: int = 1,
) -> np.ndarray:
    """
    Compute self-similarity matrix (SSM) between all time points.
    
    The SSM reveals structural repetition: if row i and row j are similar,
    then time point i and j contain similar musical content.
    
    Args:
        features: (n_events, n_features) feature matrix.
        window_size: Smooth features over this many frames (reduces noise).
    
    Returns:
        SSM: (n_events, n_events) similarity matrix, values in [-1, 1].
    """
    X = np.asarray(features, dtype=float)
    
    # Smooth features to reduce micro-variations
    if window_size > 1:
        X_smooth = np.zeros_like(X)
        for f in range(X.shape[1]):
            X_smooth[:, f] = uniform_filter1d(X[:, f], size=window_size, mode='nearest')
        X = X_smooth
    
    # Standardize (important for cosine similarity)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Compute pairwise cosine similarity
    SSM = cosine_similarity(X)
    
    return SSM


def cluster_by_self_similarity(
    SSM: np.ndarray,
    n_clusters: int = 20,
    method: str = "spectral",
) -> np.ndarray:
    """
    Cluster events based on self-similarity matrix.
    
    Events that are similar to the SAME other events get clustered together.
    This captures structural repetition: Chorus 1 and Chorus 2 are similar
    to the same set of other events, so they get the same cluster.
    
    Args:
        SSM: Self-similarity matrix (n_events, n_events).
        n_clusters: Number of clusters (states) to find.
        method: "spectral" or "agglomerative".
    
    Returns:
        labels: (n_events,) cluster assignments.
    """
    n_events = SSM.shape[0]
    
    if method == "spectral":
        # Spectral clustering works well with similarity matrices
        # Convert similarity to affinity (0 to 1 range)
        affinity = (SSM + 1) / 2.0  # Map [-1,1] to [0,1]
        
        clusterer = SpectralClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=42,
        )
        labels = clusterer.fit_predict(affinity)
        
    else:  # agglomerative
        # Convert similarity to distance
        distance = 1.0 - SSM
        distance = np.clip(distance, 0, None)  # Ensure non-negative
        
        clusterer = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="precomputed",
            linkage="average",
        )
        labels = clusterer.fit_predict(distance)
    
    return labels


def estimate_structural_complexity(
    SSM: np.ndarray,
) -> Dict[str, float]:
    """
    Estimate structural complexity from self-similarity matrix.
    
    High repetition = low complexity (pop, techno)
    Low repetition = high complexity (through-composed, experimental)
    
    Args:
        SSM: Self-similarity matrix.
    
    Returns:
        Complexity metrics dict.
    """
    n = SSM.shape[0]
    
    # 1) REPETITION SCORE
    # High off-diagonal similarity = lots of repetition
    # Exclude main diagonal and immediate neighbors
    mask = np.ones_like(SSM, dtype=bool)
    np.fill_diagonal(mask, False)
    for i in range(n):
        if i > 0:
            mask[i, i-1] = False
        if i < n-1:
            mask[i, i+1] = False
    
    off_diag_sim = SSM[mask]
    repetition_score = float(np.mean(off_diag_sim))  # -1 to 1
    repetition_score = (repetition_score + 1) / 2  # Map to 0-1
    
    # 2) BLOCK STRUCTURE SCORE
    # Look for diagonal blocks (repeated sections)
    block_score = 0.0
    window = 10  # Look at 10-frame windows
    if n > window * 2:
        for i in range(0, n - window, window // 2):
            for j in range(i + window, n - window, window // 2):
                block_sim = np.mean(SSM[i:i+window, j:j+window])
                if block_sim > 0.7:  # Strong similarity
                    block_score += 1.0
        block_score /= max(1, (n // window) ** 2)  # Normalize
    
    # 3) HOMOGENEITY
    # How consistent is the similarity across the song?
    row_means = np.mean(SSM, axis=1)
    homogeneity = float(1.0 - np.std(row_means))
    homogeneity = np.clip(homogeneity, 0, 1)
    
    # OVERALL: Lower score = more repetitive (simpler structure)
    structural_complexity = 1.0 - (0.5 * repetition_score + 0.3 * block_score + 0.2 * homogeneity)
    structural_complexity = np.clip(structural_complexity, 0, 1)
    
    return {
        "repetition_score": repetition_score,
        "block_structure": block_score,
        "homogeneity": homogeneity,
        "structural_complexity": structural_complexity,
    }


def adaptive_n_clusters_from_ssm(
    SSM: np.ndarray,
    min_clusters: int = 8,
    max_clusters: int = 40,
) -> int:
    """
    Estimate optimal number of clusters from SSM properties.
    
    High repetition → fewer clusters (8-15 for pop/techno)
    Low repetition → more clusters (25-40 for experimental)
    
    Args:
        SSM: Self-similarity matrix.
        min_clusters, max_clusters: Cluster range.
    
    Returns:
        Optimal n_clusters.
    """
    metrics = estimate_structural_complexity(SSM)
    complexity = metrics["structural_complexity"]
    
    # Map complexity to cluster count
    n_clusters = min_clusters + int(complexity * (max_clusters - min_clusters))
    
    return n_clusters


def smooth_labels_with_hmm_simple(
    labels: np.ndarray,
    SSM: np.ndarray,
    stickiness: float = 5.0,
) -> np.ndarray:
    """
    Smooth cluster labels using HMM-like logic but considering similarity.
    
    Prevents rapid state changes unless SSM shows actual change.
    
    Args:
        labels: Initial cluster labels.
        SSM: Self-similarity matrix.
        stickiness: How much to resist changing states.
    
    Returns:
        Smoothed labels.
    """
    n = len(labels)
    if n < 3:
        return labels
    
    smoothed = labels.copy()
    
    # Simple smoothing: if current state differs from neighbors,
    # check if we're actually dissimilar or if it's noise
    for t in range(1, n - 1):
        prev_label = smoothed[t - 1]
        curr_label = smoothed[t]
        next_label = smoothed[t + 1]
        
        # If isolated (different from both neighbors)
        if curr_label != prev_label and curr_label != next_label:
            # Check similarity to neighbors
            sim_to_prev = SSM[t, t - 1]
            sim_to_next = SSM[t, t + 1]
            
            # If we're actually similar to neighbors, adopt their state
            if (sim_to_prev + sim_to_next) / 2.0 > 0.6:
                # Choose more common neighbor
                if prev_label == next_label:
                    smoothed[t] = prev_label
                elif sim_to_prev > sim_to_next:
                    smoothed[t] = prev_label
                else:
                    smoothed[t] = next_label
    
    return smoothed


def analyze_song_structural(
    event_feats: np.ndarray,
    audio_duration_sec: float,
    smoothing_window: int = 3,
    min_clusters: int = 8,
    max_clusters: int = 40,
    clustering_method: str = "spectral",
    force_n_clusters: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Structural state inference that recognizes repetition.
    
    This approach:
    1. Computes self-similarity matrix (SSM)
    2. Estimates structural complexity (repetition)
    3. Clusters based on SSM (not raw features)
    4. Smooths with similarity-aware logic
    
    Args:
        event_feats: Feature matrix (n_events, n_features).
        audio_duration_sec: Duration in seconds.
        smoothing_window: Window size for feature smoothing.
        min_clusters, max_clusters: Range for automatic cluster detection.
        clustering_method: "spectral" or "agglomerative".
        force_n_clusters: Override automatic cluster count.
    
    Returns:
        Analysis results dictionary.
    """
    X = np.asarray(event_feats, dtype=float)
    n_events = X.shape[0]
    
    print(f"\n🎵 Structural Analysis ({audio_duration_sec/60:.1f} min, {n_events} events)")
    
    # 1) Compute self-similarity matrix
    print("📊 Computing self-similarity matrix...")
    SSM = compute_self_similarity_matrix(X, window_size=smoothing_window)
    
    # 2) Estimate structural complexity
    complexity_metrics = estimate_structural_complexity(SSM)
    print(f"🔍 Structural complexity: {complexity_metrics['structural_complexity']:.3f}")
    print(f"   Repetition: {complexity_metrics['repetition_score']:.3f} "
          f"(higher = more repetitive)")
    print(f"   Block structure: {complexity_metrics['block_structure']:.3f}")
    
    # 3) Determine number of clusters
    if force_n_clusters is not None:
        n_clusters = force_n_clusters
        print(f"✓ Using forced n_clusters = {n_clusters}")
    else:
        n_clusters = adaptive_n_clusters_from_ssm(SSM, min_clusters, max_clusters)
        print(f"✓ Auto-detected n_clusters = {n_clusters}")
    
    # 4) Cluster based on SSM
    print(f"✓ Clustering with {clustering_method}...")
    raw_labels = cluster_by_self_similarity(SSM, n_clusters, method=clustering_method)
    
    # 5) Smooth labels
    print("✓ Smoothing states...")
    states = smooth_labels_with_hmm_simple(raw_labels, SSM, stickiness=5.0)
    
    K = len(np.unique(states))
    print(f"✓ Final: {K} states")
    
    # 6) Compute statistics
    unique_states, counts = np.unique(states, return_counts=True)
    occupancies = counts / float(n_events)
    
    # Transition matrix
    T_mat = np.zeros((K, K), dtype=float)
    for t in range(n_events - 1):
        i, j = states[t], states[t + 1]
        T_mat[i, j] += 1.0
    T_mat += 1e-8
    T_mat /= T_mat.sum(axis=1, keepdims=True)
    
    # Adjacency (include self-loops for repetition!)
    A = (T_mat >= 0.05).astype(int)
    
    # Statistics
    E = int(A.sum())
    density = E / float(K * K) if K > 0 else 0.0
    self_loops = int(np.diag(A).sum())
    
    print(f"📈 Network: {K} states, {E} edges (density={density:.3f})")
    print(f"   Self-loops: {self_loops}/{K} states persist")
    print(f"   Max occupancy: {occupancies.max():.1%}")
    print(f"   Top 3 states: {sorted(occupancies, reverse=True)[:3]}\n")
    
    return {
        "states": states,
        "n_states": K,
        "transition_matrix": T_mat,
        "adjacency": A,
        "SSM": SSM,
        "occupancies": occupancies,
        "complexity_metrics": complexity_metrics,
        "stats": {
            "n_states": K,
            "n_edges": E,
            "density": density,
            "self_loops": self_loops,
            "max_occupancy": float(occupancies.max()),
            "mean_occupancy": float(occupancies.mean()),
        }
    }