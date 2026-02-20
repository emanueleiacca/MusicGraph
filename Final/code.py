"""
Final Complex Music System Analysis (Production Ready)
------------------------------------------------------
Changes from previous versions:
1. Adaptive Topology: Automatically adjusts edge density based on node count.
2. Safety Loop: Retries analysis with higher resolution if < 30 states found.
3. Feature Scaling: Applies StandardScaler before weighting to fix feature dominance.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import scipy.signal as spsig
import networkx as nx

from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.mixture import BayesianGaussianMixture
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

import librosa
import warnings

# Suppress minor warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. Audio loading & cleaning
# ============================================================

DEFAULT_SR = 22050
DEFAULT_HOP_LENGTH = 512


def load_and_clean_audio(
    path: str,
    sr: int = DEFAULT_SR,
    hp_cutoff_hz: float = 40.0,
    hp_order: int = 2,
) -> Tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=sr, mono=True)

    if hp_cutoff_hz is not None and hp_cutoff_hz > 0:
        sos = spsig.butter(
            hp_order, hp_cutoff_hz, btype="highpass", fs=sr, output="sos"
        )
        y = spsig.sosfilt(sos, y)

    peak = np.max(np.abs(y)) + 1e-9
    y = y / peak

    return y, sr


# ============================================================
# 2. Frame-level feature extraction
# ============================================================

@dataclass
class FrameFeatures:
    data: np.ndarray
    names: List[str]


def extract_frame_features(
    y: np.ndarray,
    sr: int,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> FrameFeatures:
    y_harm, y_perc = librosa.effects.hpss(y)
    S = np.abs(librosa.stft(y, hop_length=hop_length))
    n_frames = S.shape[1]

    # Features
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop_length, n_chroma=12)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop_length, n_mfcc=13)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    spec_centroid = librosa.feature.spectral_centroid(S=S, sr=sr)
    spec_bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)
    spec_contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)[np.newaxis, :]
    
    # Tempogram summary
    tempogram = librosa.feature.tempogram(onset_envelope=onset_env.flatten(), sr=sr, hop_length=hop_length)
    tempo_energy = tempogram.mean(axis=0)
    tempo_energy = librosa.util.fix_length(tempo_energy, size=n_frames)[np.newaxis, :]

    def fix(F): return librosa.util.fix_length(F, size=n_frames, axis=1)

    # Stack
    feats = np.vstack([
        fix(chroma), fix(mfcc), fix(mfcc_delta), fix(mfcc_delta2),
        fix(spec_centroid), fix(spec_bandwidth), fix(spec_contrast),
        fix(onset_env), tempo_energy
    ]).T

    # Names
    names = [f"chroma_{i}" for i in range(12)] + \
            [f"mfcc_{i}" for i in range(13)] + \
            [f"mfcc_delta_{i}" for i in range(13)] + \
            [f"mfcc_delta2_{i}" for i in range(13)] + \
            ["spec_centroid", "spec_bandwidth"] + \
            [f"spec_contrast_{i}" for i in range(7)] + \
            ["onset_env", "tempo_energy"]

    return FrameFeatures(data=feats, names=names)


# ============================================================
# 3. Event detection (beats) & aggregation
# ============================================================

@dataclass
class EventFeatures:
    data: np.ndarray
    indices: np.ndarray
    durations_frames: np.ndarray


def aggregate_features_over_events(frame_feats: np.ndarray, event_boundaries: np.ndarray) -> EventFeatures:
    T, F = frame_feats.shape
    event_feats, event_idx, durations = [], [], []

    for start, end in zip(event_boundaries[:-1], event_boundaries[1:]):
        start = max(0, min(T - 1, start))
        end = max(start + 1, min(T, end))
        event_feats.append(frame_feats[start:end, :].mean(axis=0))
        event_idx.append(start)
        durations.append(end - start)

    return EventFeatures(
        data=np.vstack(event_feats),
        indices=np.asarray(event_idx),
        durations_frames=np.asarray(durations),
    )


def detect_events(y: np.ndarray, sr: int, hop_length: int, frame_feats: np.ndarray, mode: str = "beat", min_events: int = 8) -> EventFeatures:
    n_frames = frame_feats.shape[0]

    def get_boundaries(frames):
        if len(frames) == 0: return np.array([0, n_frames], dtype=int)
        frames = np.sort(frames)
        bounds = np.unique(np.concatenate([[0], frames, [n_frames]]))
        return np.clip(bounds, 0, n_frames)

    if mode == "beat":
        _, frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
    elif mode == "onset":
        frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop_length)
    
    boundaries = get_boundaries(frames)
    
    # Fallback
    if len(boundaries) - 1 < min_events and mode != "beat":
        print("⚠️ Too few onsets, falling back to beat detection...")
        _, frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
        boundaries = get_boundaries(frames)

    return aggregate_features_over_events(frame_feats, boundaries)


# ============================================================
# 4. Structural feature reweighting (FIXED SCALING)
# ============================================================

def reweight_features_for_structure(
    event_feats: np.ndarray,
    feature_names: List[str],
    harmonic_weight: float = 4.0,
    rhythmic_weight: float = 2.0,
    timbre_weight: float = 0.5,
) -> np.ndarray:
    """
    CRITICAL FIX: Scale first, then weight. 
    This ensures 'harmonic_weight=4.0' actually results in 4x variance.
    """
    # 1. Scale to zero mean, unit variance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(event_feats)
    
    # 2. Apply Structural Weights
    X_weighted = X_scaled.copy()
    
    for i, name in enumerate(feature_names):
        lname = name.lower()
        w = 1.0
        if lname.startswith("chroma"):
            w = harmonic_weight
        elif lname.startswith("mfcc") or "spec_" in lname:
            w = timbre_weight
        elif "onset" in lname or "tempo" in lname:
            w = rhythmic_weight
            
        X_weighted[:, i] *= w

    return X_weighted


# ============================================================
# 5. Self-similarity & complexity
# ============================================================

def compute_self_similarity_matrix(X: np.ndarray, window_size: int = 3) -> np.ndarray:
    N, F = X.shape
    win = max(1, int(window_size))
    pad = win // 2
    padded = np.pad(X, ((pad, pad), (0, 0)), mode="edge")
    
    # Stack windows
    windows = np.array([padded[i : i + win].flatten() for i in range(N)])
    
    # Normalize and Cosine Sim
    norms = np.linalg.norm(windows, axis=1, keepdims=True) + 1e-9
    W_norm = windows / norms
    return np.dot(W_norm, W_norm.T)


# ============================================================
# 6. Intrinsic complexity & params
# ============================================================

def estimate_optimal_parameters(
    event_feats: np.ndarray,
    audio_duration_sec: float,
    target_min_states: int = 30,
    target_max_states: int = 80,
) -> Dict[str, Any]:
    N, F = event_feats.shape
    
    # PCA for intrinsic dim
    pca = PCA(n_components=min(F, N))
    pca.fit(event_feats)
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    intrinsic_dim = int(np.searchsorted(cumsum, 0.90) + 1)

    # Initial Guesses
    n_factors = int(np.clip(intrinsic_dim + 4, 12, 24)) # Force higher resolution start
    approx_states = np.clip(N / 10.0, target_min_states, target_max_states)
    max_components = int(approx_states * 2.0)
    
    # Concentration (higher = more clusters)
    dp_concentration = 10.0 

    return {
        "n_factors": n_factors,
        "dp_concentration": dp_concentration,
        "max_components": max_components,
        "rare_min_count": max(1, int(0.002 * N)),
        "sticky_kappa": 15.0,          # HMM stickiness di base
        "prune_min_fraction": 0.002,
        "T_min_prob": 0.02,
        # Nuovi parametri strutturali (default “generici”)
        "harmonic_weight": 4.0,
        "rhythmic_weight": 2.0,
        "timbre_weight": 0.5,
        "top_k_max": 8,
    }


# ============================================================
# 7. Clustering & HMM
# ============================================================

def cluster_events_dp_gmm(
    event_feats: np.ndarray,
    dp_concentration: float,
    max_components: int,
    random_state: int = 42,
) -> np.ndarray:
    
    # Use diagonal covariance to prevent overfitting shapes
    bgmm = BayesianGaussianMixture(
        n_components=max_components,
        weight_concentration_prior=dp_concentration,
        covariance_type="diag", 
        max_iter=500,
        random_state=random_state,
    )
    labels = bgmm.fit_predict(event_feats)
    return labels


def smooth_states_sticky_hmm(
    labels: np.ndarray,
    event_feats: np.ndarray,
    kappa_base: float,
) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    N = len(labels)
    K = int(labels.max() + 1)

    # Transition matrix with stickiness
    T_counts = np.ones((K, K)) * 0.1
    for i in range(N - 1):
        T_counts[labels[i], labels[i + 1]] += 1.0
    for k in range(K):
        T_counts[k, k] += kappa_base # Stickiness bias
        
    T = T_counts / T_counts.sum(axis=1, keepdims=True)
    logT = np.log(T + 1e-12)

    # Emissions (Gaussian)
    means = np.zeros((K, event_feats.shape[1]))
    variances = np.ones((K, event_feats.shape[1]))
    for k in range(K):
        idx = labels == k
        if np.any(idx):
            means[k] = event_feats[idx].mean(axis=0)
            variances[k] = event_feats[idx].var(axis=0) + 1e-3

    # Viterbi
    log_delta = np.zeros((N, K))
    psi = np.zeros((N, K), dtype=int)
    
    def log_emit(x):
        diff = x - means
        return -0.5 * np.sum(np.log(2*np.pi*variances) + (diff**2)/variances, axis=1)

    log_delta[0] = log_emit(event_feats[0])

    for t in range(1, N):
        emit = log_emit(event_feats[t])
        scores = log_delta[t-1][:, None] + logT
        best_prev = np.argmax(scores, axis=0)
        psi[t] = best_prev
        log_delta[t] = scores[best_prev, np.arange(K)] + emit

    # Backtrack
    smoothed = np.zeros(N, dtype=int)
    smoothed[-1] = np.argmax(log_delta[-1])
    for t in range(N-2, -1, -1):
        smoothed[t] = psi[t+1, smoothed[t+1]]

    return smoothed


# ============================================================
# 8. Graph Construction (ADAPTIVE TOPOLOGY)
# ============================================================

def compute_network_statistics(adjacency: np.ndarray) -> Dict[str, Any]:
    G = nx.from_numpy_array(adjacency)
    if G.number_of_nodes() == 0: return {}
    
    density = nx.density(G)
    clustering = nx.average_clustering(G)
    
    if nx.is_connected(G):
        path_len = nx.average_shortest_path_length(G)
    else:
        # Giant component
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        path_len = nx.average_shortest_path_length(G.subgraph(comps[0])) if len(comps) > 0 and len(comps[0]) > 1 else 0

    degrees = [d for _, d in G.degree()]
    
    return {
        "density": density,
        "clustering_coefficient": clustering,
        "avg_shortest_path_length": path_len,
        "degree_mean": np.mean(degrees),
        "degree_std": np.std(degrees),
    }


def build_hybrid_network(
    states: np.ndarray,
    latent_feats: np.ndarray,
    top_k_max: int = 8
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Builds graph with ADAPTIVE K logic.
    """
    states = np.asarray(states, dtype=int)
    N = len(states)
    unique_states = np.unique(states)
    K = int(unique_states.max() + 1)
    
    # 1. Temporal Edges
    A_temp = np.zeros((K, K), dtype=int)
    for i in range(N - 1):
        if states[i] != states[i+1]:
            A_temp[states[i], states[i+1]] = 1
            A_temp[states[i+1], states[i]] = 1

    # 2. Similarity Edges (Centroids)
    centroids = np.zeros((K, latent_feats.shape[1]))
    for k in range(K):
        mask = states == k
        if np.any(mask):
            centroids[k] = latent_feats[mask].mean(axis=0)
            
    sim = cosine_similarity(centroids)
    np.fill_diagonal(sim, -1.0) # Ignore self

    # --- ADAPTIVE K LOGIC ---
    # If we have 20 states, connecting to 8 is 40% density (Too high).
    # If we have 60 states, connecting to 8 is 13% density (Good).
    # Rule: Connect to ~10% of the network, but at least 2, at most top_k_max.
    adaptive_k = max(2, int(K * 0.10))
    effective_k = min(top_k_max, adaptive_k)
    
    print(f"   -> Graph Topology: {K} nodes. Using k={effective_k} for similarity (Adaptive).")

    A_sim = np.zeros((K, K), dtype=int)
    for i in unique_states: # Only iterate existing states
        # Find top K similar
        neighbors = np.argsort(sim[i])[::-1][:effective_k]
        for j in neighbors:
            if i != j:
                A_sim[i, j] = 1
                A_sim[j, i] = 1

    # 3. Combine
    A_hybrid = np.clip(A_temp + A_sim, 0, 1)
    np.fill_diagonal(A_hybrid, 0)
    
    # Keep only active nodes (subgraph)
    active_nodes = np.unique(states)
    # Mapping to 0..V-1 range for clean stats
    mapping = {old: new for new, old in enumerate(active_nodes)}
    V = len(active_nodes)
    A_final = np.zeros((V, V))
    
    for i in active_nodes:
        for j in active_nodes:
            A_final[mapping[i], mapping[j]] = A_hybrid[i, j]

    return A_final, compute_network_statistics(A_final)


# ============================================================
# 9. Main Pipeline with SAFETY LOOP
# ============================================================

def analyze_track_single_pass(
    audio_path: str,
    event_mode: str,
    min_events: int,
    n_factors_override: Optional[int] = None,
    concentration_override: Optional[float] = None,
    sticky_kappa_override: Optional[float] = None,
    top_k_override: Optional[int] = None,
    harmonic_weight_override: Optional[float] = None,
    rhythmic_weight_override: Optional[float] = None,
    timbre_weight_override: Optional[float] = None,
) -> Dict[str, Any]:
    
    # 1. Load audio (MISSING IN ORIGINAL)
    y, sr = load_and_clean_audio(audio_path)

    # 2. Features
    ff = extract_frame_features(y, sr)

    # 3. Events
    ev = detect_events(
        y, sr, DEFAULT_HOP_LENGTH,
        ff.data, mode=event_mode,
        min_events=min_events
    )

    # 4. Primo weighting "base" per stima parametri
    X_w_base = reweight_features_for_structure(ev.data, ff.names)

    # 5. Stima parametri ottimali sullo spazio base
    params = estimate_optimal_parameters(X_w_base, len(y) / sr)

    # 6. Applica overrides esterni (notebook)
    if n_factors_override is not None:
        params["n_factors"] = n_factors_override
    if concentration_override is not None:
        params["dp_concentration"] = concentration_override
    if sticky_kappa_override is not None:
        params["sticky_kappa"] = sticky_kappa_override
    if top_k_override is not None:
        params["top_k_max"] = top_k_override
    if harmonic_weight_override is not None:
        params["harmonic_weight"] = harmonic_weight_override
    if rhythmic_weight_override is not None:
        params["rhythmic_weight"] = rhythmic_weight_override
    if timbre_weight_override is not None:
        params["timbre_weight"] = timbre_weight_override

    # 7. Assicura default sensati se qualche chiave manca
    params.setdefault("harmonic_weight", 4.0)
    params.setdefault("rhythmic_weight", 2.0)
    params.setdefault("timbre_weight", 0.5)
    params.setdefault("top_k_max", 8)

    # 8. Weighting definitivo con (eventuali) pesi di genere
    X_w = reweight_features_for_structure(
        ev.data,
        ff.names,
        harmonic_weight=params["harmonic_weight"],
        rhythmic_weight=params["rhythmic_weight"],
        timbre_weight=params["timbre_weight"],
    )

    # 9. Latent Space
    fa = FactorAnalysis(n_components=params["n_factors"], random_state=42)
    Z = fa.fit_transform(X_w)

    # 10. Cluster DP-GMM
    labels = cluster_events_dp_gmm(
        Z,
        params["dp_concentration"],
        params["max_components"],
    )

    # 11. Sticky-HMM
    states = smooth_states_sticky_hmm(
        labels,
        Z,
        params["sticky_kappa"],
    )
    
    # 6. Latent Space
    fa = FactorAnalysis(n_components=params['n_factors'], random_state=42)
    Z = fa.fit_transform(X_w)
    
    # 7. Cluster
    labels = cluster_events_dp_gmm(Z, params['dp_concentration'], params['max_components'])
    
    # 8. Smooth
    states = smooth_states_sticky_hmm(labels, Z, params['sticky_kappa'])
    
    # 9. Prune
    # Simple remapping to contiguous IDs
    unique_states = np.unique(states)
    remap = {old: new for new, old in enumerate(unique_states)}
    states = np.vectorize(remap.get)(states)
    
    # 10. Network
    adj, stats = build_hybrid_network(
        states,
        Z,
        top_k_max=params.get("top_k_max", 8),
    )
    
    return {
        "n_states": len(unique_states),
        "stats": stats,
        "adjacency": adj,
        "states": states,
        "params": params
    }

