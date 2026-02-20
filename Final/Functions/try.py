"""
Complex Music System Analysis
-----------------------------

This script takes an audio file and turns it into a Complex System:

1. Audio -> cleaned waveform
2. Frame-level audio features (timbre + harmony + rhythm)
3. Event-level aggregation (beats)
4. Structural feature reweighting (fix "identity crisis": structure > texture)
5. Self-similarity matrix + structural complexity metrics
6. Intrinsic feature complexity + adaptive hyperparameters
7. Latent space via Factor Analysis
8. Clustering with Bayesian (DP-style) GMM
9. Temporal smoothing with a sticky-like HMM
10. Graph construction:
    - Temporal-only (chain-like)
    - Hybrid: temporal edges + similarity "wormholes"
11. Graph statistics: density, clustering, path length, degree distribution

Dependencies (install with pip):
    pip install numpy scipy librosa scikit-learn networkx

Usage:
    python complex_music_system.py path/to/audio.wav
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Any, Tuple, List

import numpy as np
import scipy.signal as spsig
import networkx as nx

from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.mixture import BayesianGaussianMixture
from sklearn.metrics.pairwise import cosine_similarity

import librosa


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
    """
    Load an audio file, apply a gentle high-pass filter, and peak-normalize.

    Args
    ----
    path : str
        Path to audio file.
    sr : int
        Target sample rate for librosa.load.
    hp_cutoff_hz : float
        High-pass cutoff frequency in Hz.
    hp_order : int
        Order of Butterworth filter.

    Returns
    -------
    y : np.ndarray
        Cleaned mono waveform.
    sr : int
        Sample rate.
    """
    y, sr = librosa.load(path, sr=sr, mono=True)

    # High-pass filter to remove rumble
    if hp_cutoff_hz is not None and hp_cutoff_hz > 0:
        sos = spsig.butter(
            hp_order, hp_cutoff_hz, btype="highpass", fs=sr, output="sos"
        )
        y = spsig.sosfilt(sos, y)

    # Peak normalize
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
    """
    Extract a set of frame-level features combining:
    - Harmonic/percussive separation
    - Chroma (harmony)
    - MFCCs (timbre)
    - Spectral descriptors
    - Onset strength
    - Tempogram summary

    Returns a matrix of shape (n_frames, n_features).
    """
    # Harmonic / percussive separation
    y_harm, y_perc = librosa.effects.hpss(y)

    # STFT for spectral features
    S = np.abs(librosa.stft(y, hop_length=hop_length))

    # Basic sizes: number of frames
    n_frames = S.shape[1]

    # --- Harmonic features: Chroma ---
    chroma = librosa.feature.chroma_cqt(
        y=y_harm,
        sr=sr,
        hop_length=hop_length,
        n_chroma=12,
    )  # (12, T)

    # --- Timbre: MFCCs + deltas ---
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        hop_length=hop_length,
        n_mfcc=13,
    )  # (13, T)

    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # --- Spectral descriptors ---
    spec_centroid = librosa.feature.spectral_centroid(
        S=S,
        sr=sr,
    )  # (1, T)

    spec_bandwidth = librosa.feature.spectral_bandwidth(
        S=S,
        sr=sr,
    )  # (1, T)

    spec_contrast = librosa.feature.spectral_contrast(
        S=S,
        sr=sr,
    )  # (7, T usually)

    # --- Onset strength envelope ---
    onset_env = librosa.onset.onset_strength(
        y=y,
        sr=sr,
        hop_length=hop_length,
    )[np.newaxis, :]  # (1, T)

    # --- Tempogram summary (tempo energy profile) ---
    # We compute tempogram, then average over time to get a per-frame scalar
    # by aligning via interpolation.
    tempogram = librosa.feature.tempogram(
        onset_envelope=onset_env.flatten(),
        sr=sr,
        hop_length=hop_length,
    )  # (n_tempo, T_tempo)

    # Average across tempi -> time series
    tempo_energy = tempogram.mean(axis=0)  # (T_tempo,)
    tempo_energy = librosa.util.fix_length(tempo_energy, size=n_frames)
    tempo_energy = tempo_energy[np.newaxis, :]

    # --- Align everything to n_frames ---
    def fix(F):
        return librosa.util.fix_length(F, size=n_frames, axis=1)

    chroma = fix(chroma)
    mfcc = fix(mfcc)
    mfcc_delta = fix(mfcc_delta)
    mfcc_delta2 = fix(mfcc_delta2)
    spec_centroid = fix(spec_centroid)
    spec_bandwidth = fix(spec_bandwidth)
    spec_contrast = fix(spec_contrast)
    onset_env = fix(onset_env)

    # --- Stack features (rows = features, cols = frames) ---
    feats = np.vstack(
        [
            chroma,
            mfcc,
            mfcc_delta,
            mfcc_delta2,
            spec_centroid,
            spec_bandwidth,
            spec_contrast,
            onset_env,
            tempo_energy,
        ]
    )  # (F, T)

    feats = feats.T  # -> (T, F)
    n_features = feats.shape[1]

    # Construct simple feature names
    names = []
    # Chroma
    for i in range(chroma.shape[0]):
        names.append(f"chroma_{i}")
    # MFCCs
    for i in range(mfcc.shape[0]):
        names.append(f"mfcc_{i}")
    for i in range(mfcc_delta.shape[0]):
        names.append(f"mfcc_delta_{i}")
    for i in range(mfcc_delta2.shape[0]):
        names.append(f"mfcc_delta2_{i}")
    # spectral
    names.append("spec_centroid")
    names.append("spec_bandwidth")
    for i in range(spec_contrast.shape[0]):
        names.append(f"spec_contrast_{i}")
    names.append("onset_env")
    names.append("tempo_energy")

    # Sanity check length
    if len(names) != n_features:
        raise RuntimeError(
            f"Feature name count ({len(names)}) != feature dim ({n_features})"
        )

    return FrameFeatures(data=feats, names=names)


# ============================================================
# 3. Event detection (beats) & aggregation
# ============================================================

@dataclass
class EventFeatures:
    data: np.ndarray
    indices: np.ndarray
    durations_frames: np.ndarray


def aggregate_features_over_events(
    frame_feats: np.ndarray,
    event_boundaries: np.ndarray,
) -> EventFeatures:
    """
    Aggregate frame-level features over event intervals by simple mean.

    Args
    ----
    frame_feats : (T, F)
        Frame features.
    event_boundaries : (n_events+1,)
        Frame indices marking event starts. The last element is the frame
        index of the end (exclusive), typically n_frames.

    Returns
    -------
    EventFeatures
        - data: (n_events, F)
        - indices: (n_events,) start frame index of each event
        - durations_frames: (n_events,) length in frames
    """
    T, F = frame_feats.shape
    event_boundaries = np.asarray(event_boundaries, dtype=int)

    if event_boundaries.ndim != 1 or len(event_boundaries) < 2:
        raise ValueError("event_boundaries should be 1D and length >= 2")

    event_feats = []
    event_idx = []
    durations = []

    for start, end in zip(event_boundaries[:-1], event_boundaries[1:]):
        start = max(0, min(T - 1, start))
        end = max(start + 1, min(T, end))

        seg = frame_feats[start:end, :]
        event_feats.append(seg.mean(axis=0))
        event_idx.append(start)
        durations.append(end - start)

    return EventFeatures(
        data=np.vstack(event_feats),
        indices=np.asarray(event_idx),
        durations_frames=np.asarray(durations),
    )


def detect_events(
    y: np.ndarray,
    sr: int,
    hop_length: int,
    frame_feats: np.ndarray,
    mode: str = "beat",
    min_events: int = 8,
) -> EventFeatures:
    """
    Detect musical events and aggregate frame features over them.

    Modes:
    - "beat": use beat tracking.
    - "onset": onset frames -> then merge into segments.

    If the chosen mode yields fewer than min_events, we fall back to beat mode.
    """
    n_frames = frame_feats.shape[0]

    def beats_to_boundaries(beat_frames: np.ndarray) -> np.ndarray:
        if len(beat_frames) == 0:
            # No beats, treat whole track as one event
            return np.array([0, n_frames], dtype=int)
        beats = np.sort(beat_frames)
        starts = np.concatenate([[0], beats])
        ends = np.concatenate([beats, [n_frames]])
        boundaries = np.unique(np.clip(np.concatenate([starts, ends]), 0, n_frames))
        if boundaries[0] != 0:
            boundaries = np.concatenate([[0], boundaries])
        if boundaries[-1] != n_frames:
            boundaries = np.concatenate([boundaries, [n_frames]])
        return boundaries

    def onset_to_boundaries(onset_frames: np.ndarray) -> np.ndarray:
        if len(onset_frames) == 0:
            return np.array([0, n_frames], dtype=int)
        ons = np.sort(onset_frames)
        starts = np.concatenate([[0], ons])
        ends = np.concatenate([ons, [n_frames]])
        boundaries = np.unique(np.clip(np.concatenate([starts, ends]), 0, n_frames))
        if boundaries[0] != 0:
            boundaries = np.concatenate([[0], boundaries])
        if boundaries[-1] != n_frames:
            boundaries = np.concatenate([boundaries, [n_frames]])
        return boundaries

    # --- Try chosen mode ---
    if mode == "beat":
        tempo, beat_frames = librosa.beat.beat_track(
            y=y,
            sr=sr,
            hop_length=hop_length,
        )
        boundaries = beats_to_boundaries(beat_frames)
    elif mode == "onset":
        onset_frames = librosa.onset.onset_detect(
            y=y,
            sr=sr,
            hop_length=hop_length,
        )
        boundaries = onset_to_boundaries(onset_frames)
    else:
        raise ValueError("mode must be 'beat' or 'onset'")

    n_events = len(boundaries) - 1

    # Fallback if too few events
    if n_events < min_events and mode != "beat":
        tempo, beat_frames = librosa.beat.beat_track(
            y=y,
            sr=sr,
            hop_length=hop_length,
        )
        boundaries = beats_to_boundaries(beat_frames)
        n_events = len(boundaries) - 1

    # Aggregate
    return aggregate_features_over_events(frame_feats, boundaries)


# ============================================================
# 4. Structural feature reweighting
# ============================================================

def reweight_features_for_structure(
    event_feats: np.ndarray,
    feature_names: List[str],
    harmonic_weight: float = 4.0,
    rhythmic_weight: float = 2.0,
    timbre_weight: float = 0.5,
) -> np.ndarray:
    """
    Reweight features so that:
    - Chroma (harmony) is heavily emphasized
    - Onset/tempo features are moderately emphasized
    - MFCC/spectral/timbre features are down-weighted

    This forces the clustering to track COMPOSITION rather than PRODUCTION.
    """
    X = event_feats.copy()
    weights = np.ones(len(feature_names), dtype=float)

    for i, name in enumerate(feature_names):
        lname = name.lower()
        if lname.startswith("chroma"):
            weights[i] *= harmonic_weight
        elif lname.startswith("mfcc"):
            weights[i] *= timbre_weight
        elif "onset" in lname or "tempo" in lname:
            weights[i] *= rhythmic_weight
        elif "spec_contrast" in lname:
            weights[i] *= timbre_weight
        elif "spec_centroid" in lname or "spec_bandwidth" in lname:
            weights[i] *= timbre_weight

    return X * weights[np.newaxis, :]


# ============================================================
# 5. Self-similarity & structural complexity
# ============================================================

def compute_self_similarity_matrix(
    X: np.ndarray,
    window_size: int = 3,
) -> np.ndarray:
    """
    Compute a self-similarity matrix on window-embedded features
    using cosine similarity.

    X : (N, F) event-level features.
    """
    N, F = X.shape
    win = max(1, int(window_size))

    # Build windowed representation
    pad = win // 2
    padded = np.pad(X, ((pad, pad), (0, 0)), mode="edge")
    windows = []
    for i in range(N):
        seg = padded[i : i + win, :].reshape(win * F)
        windows.append(seg)
    W = np.vstack(windows)  # (N, win * F)

    # Normalize
    W_norm = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)

    # Cosine similarity
    SSM = np.dot(W_norm, W_norm.T)
    return SSM


def estimate_structural_complexity(SSM: np.ndarray) -> Dict[str, float]:
    """
    Estimate how structurally complex a piece is based on its
    self-similarity matrix.

    Heuristics:
    - Repetition score: how strong and wide are diagonal stripes?
    - Blockiness score: how strong are mid-range diagonals (motifs)?
    - Structural complexity ~ 1 - repetition_score (bounded [0,1]).

    Returns a small dict of metrics.
    """
    N = SSM.shape[0]
    diag = np.diag(SSM)
    mean_diag = float(np.mean(diag))

    # Off-diagonal similarity (1-step away)
    off_diag_1 = np.diag(SSM, k=1)
    off_diag_minus1 = np.diag(SSM, k=-1)
    mean_off_1 = float((off_diag_1.mean() + off_diag_minus1.mean()) / 2.0)

    # Mid-range diagonal (motifs some distance away)
    k_mid = max(2, N // 8)
    off_mid1 = np.diag(SSM, k=k_mid)
    off_mid2 = np.diag(SSM, k=-k_mid)
    mean_off_mid = float(
        (off_mid1.mean() if off_mid1.size > 0 else 0.0)
        + (off_mid2.mean() if off_mid2.size > 0 else 0.0)
    ) / 2.0

    # Repetition score between 0 and 1
    repetition_score = float(
        np.clip(0.5 * (mean_off_1 + mean_off_mid), 0.0, 1.0)
    )

    structural_complexity = float(1.0 - repetition_score)

    return {
        "mean_diag": mean_diag,
        "mean_off_1": mean_off_1,
        "mean_off_mid": mean_off_mid,
        "repetition_score": repetition_score,
        "structural_complexity": structural_complexity,
    }


# ============================================================
# 6. Intrinsic feature complexity & adaptive params
# ============================================================

def estimate_feature_complexity(X: np.ndarray) -> Dict[str, float]:
    """
    Simple intrinsic complexity metrics on event-level features X (N, F):

    - variance_mean: mean variance across feature dims
    - variance_entropy: entropy of variance distribution
    - temporal_autocorr_lag1: average lag-1 autocorrelation
    - volatility: mean absolute frame-to-frame change
    - intrinsic_dim: # of principal components to reach 90% variance
    - overall_complexity: normalized summary in [0,1]
    """
    N, F = X.shape
    if N < 3:
        return {
            "variance_mean": 0.0,
            "variance_entropy": 0.0,
            "temporal_autocorr_lag1": 0.0,
            "volatility": 0.0,
            "intrinsic_dim": 1.0,
            "overall_complexity": 0.0,
        }

    # Variance per dimension
    var = np.var(X, axis=0)
    variance_mean = float(var.mean())

    # Entropy of variance distribution
    p = var / (var.sum() + 1e-9)
    variance_entropy = float(-(p * np.log2(p + 1e-12)).sum())

    # Lag-1 autocorrelation averaged across features
    X_mean = X - X.mean(axis=0, keepdims=True)
    num = np.sum(X_mean[:-1] * X_mean[1:], axis=0)
    den = np.sum(X_mean ** 2, axis=0) + 1e-9
    ac1 = num / den
    temporal_autocorr_lag1 = float(np.nanmean(ac1))

    # Volatility: mean absolute frame-to-frame change
    dX = np.diff(X, axis=0)
    volatility = float(np.mean(np.linalg.norm(dX, axis=1)))

    # Intrinsic dimensionality via PCA (90% variance)
    n_comp = min(F, max(1, F // 2))
    pca = PCA(n_components=n_comp)
    pca.fit(X)
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    intrinsic_dim = int(1 + np.argmax(cumsum >= 0.9)) if np.any(
        cumsum >= 0.9
    ) else n_comp

    # Combine into a heuristic overall complexity
    # Normalize each component to roughly [0,1]
    vm_norm = np.clip(variance_mean / (variance_mean + 1.0), 0.0, 1.0)
    ve_norm = np.clip(variance_entropy / (np.log2(F + 1e-9)), 0.0, 1.0)
    ac_norm = (1.0 - np.clip(temporal_autocorr_lag1, -1.0, 1.0)) / 2.0
    vol_norm = np.clip(volatility / (volatility + 1.0), 0.0, 1.0)
    id_norm = np.clip(intrinsic_dim / float(F), 0.0, 1.0)

    overall_complexity = float(
        0.2 * vm_norm
        + 0.2 * ve_norm
        + 0.2 * ac_norm
        + 0.2 * vol_norm
        + 0.2 * id_norm
    )

    return {
        "variance_mean": variance_mean,
        "variance_entropy": variance_entropy,
        "temporal_autocorr_lag1": temporal_autocorr_lag1,
        "volatility": volatility,
        "intrinsic_dim": float(intrinsic_dim),
        "overall_complexity": overall_complexity,
    }


def estimate_optimal_parameters(
    event_feats: np.ndarray,
    audio_duration_sec: float,
    target_min_states: int = 30,
    target_max_states: int = 80,
) -> Dict[str, Any]:
    """
    Choose hyperparameters based on intrinsic complexity and duration.

    Goal here: keep a *rich* number of states (30–80 for ~5–6 minutes),
    and avoid over-collapse.
    """
    N, F = event_feats.shape
    comp = estimate_feature_complexity(event_feats)
    intrinsic_dim = comp["intrinsic_dim"]
    overall_complexity = comp["overall_complexity"]

    # Factor analysis dimension: a bit above intrinsic_dim, but capped
    n_factors = int(
        np.clip(
            intrinsic_dim + 2,  # add a couple factors
            4,
            min(F, 24),
        )
    )

    # Desired states ~ events / 10, but clipped into [target_min, target_max]
    approx_states = N / 10.0
    approx_states = np.clip(approx_states, target_min_states, target_max_states)
    max_components = int(np.clip(approx_states * 1.5,
                                 target_min_states,
                                 target_max_states * 2))

    # DP concentration: larger -> more active components
    # keep it reasonably large so we don't undercluster
    dp_concentration = float(5.0 + 10.0 * overall_complexity)  # ~5–15

    # Rare state handling: VERY gentle, only if absurdly tiny
    rare_min_count = int(max(1, 0.002 * N))  # ~1–2 events

    # Rare merge distance is now almost irrelevant, but keep it
    rare_merge_dist = float(10.0)

    # Sticky kappa: smaller than before, to avoid over-smoothing
    # simple tracks: kappa ~ 10, complex: ~5
    sticky_kappa = float(10.0 - 5.0 * overall_complexity)
    dirichlet_alpha = float(0.5 + 0.5 * overall_complexity)
    adaptive_kappa = True

    # Pruning threshold: VERY low, only kill truly microscopic states
    prune_min_fraction = float(0.002)  # ~0.2% of events

    # Transition threshold for temporal adjacency
    T_min_prob = float(0.02)

    return {
        "n_factors": n_factors,
        "dp_concentration": dp_concentration,
        "max_components": max_components,
        "rare_min_count": rare_min_count,
        "rare_merge_dist": rare_merge_dist,
        "sticky_kappa": sticky_kappa,
        "dirichlet_alpha": dirichlet_alpha,
        "adaptive_kappa": adaptive_kappa,
        "prune_min_fraction": prune_min_fraction,
        "T_min_prob": T_min_prob,
    }


# ============================================================
# 7. DP-style GMM clustering & sticky HMM smoothing
# ============================================================

def cluster_events_dp_gmm(
    event_feats: np.ndarray,
    dp_concentration: float,
    max_components: int,
    rare_min_count: int = 1,
    random_state: int = 42,
) -> Tuple[np.ndarray, BayesianGaussianMixture]:
    """
    Cluster event-level features using Bayesian GMM (approx DP-GMM).

    We no longer aggressively merge tiny components here; we let pruning
    + HMM smoothing deal with the worst outliers.
    """
    N, F = event_feats.shape

    bgmm = BayesianGaussianMixture(
        n_components=max_components,
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=dp_concentration,
        covariance_type="full",
        max_iter=500,
        n_init=2,
        random_state=random_state,
    )

    bgmm.fit(event_feats)
    resp = bgmm.predict_proba(event_feats)  # (N, K)
    labels = resp.argmax(axis=1)           # hard labels

    # OPTIONAL: ultra-tiny cluster collapse (like size 1)
    if rare_min_count > 1:
        unique, counts = np.unique(labels, return_counts=True)
        tiny = unique[counts < rare_min_count]
        if len(tiny) > 0:
            major_label = unique[np.argmax(counts)]
            for k in tiny:
                labels[labels == k] = major_label

    # Relabel to 0..K_used-1
    unique = np.unique(labels)
    mapping = {old: new for new, old in enumerate(unique)}
    labels = np.vectorize(mapping.get)(labels)

    return labels, bgmm


def smooth_states_sticky_hmm(
    labels: np.ndarray,
    event_feats: np.ndarray,
    kappa_base: float,
    alpha: float,
    adaptive_kappa: bool = True,
) -> np.ndarray:
    """
    Simple HMM-like smoothing of discrete state labels with sticky bias.

    We:
    1) Estimate transition matrix from hard labels.
    2) Add a stickiness bias to self-transitions.
    3) Estimate Gaussian emissions from event_feats per state.
    4) Run Viterbi decoding to find the most likely state sequence.

    This is not a full-blown HMM training loop, but sufficient to
    enforce temporal continuity and reduce spurious state flips.
    """
    labels = np.asarray(labels, dtype=int)
    N = len(labels)
    K = int(labels.max() + 1)

    # Estimate transition counts
    T_counts = np.full((K, K), alpha)
    for i in range(N - 1):
        T_counts[labels[i], labels[i + 1]] += 1.0

    # Add stickiness to diagonals
    for k in range(K):
        T_counts[k, k] += kappa_base

    # Normalize rows
    T = T_counts / T_counts.sum(axis=1, keepdims=True)  # (K, K)

    # Emission parameters: mean and diag covariance for each state
    means = np.zeros((K, event_feats.shape[1]))
    variances = np.zeros((K, event_feats.shape[1])) + 1e-2  # small floor

    for k in range(K):
        idx = np.where(labels == k)[0]
        if len(idx) > 0:
            xk = event_feats[idx]
            means[k] = xk.mean(axis=0)
            var_k = xk.var(axis=0)
            variances[k] = np.maximum(var_k, 1e-2)

    # Precompute log transition
    logT = np.log(T + 1e-12)

    # Viterbi
    def log_emission_prob(x: np.ndarray) -> np.ndarray:
        """
        Compute log p(x | state=k) for all k, assuming independent
        Gaussian dims (diag cov).
        """
        diff = x[np.newaxis, :] - means  # (K, F)
        inv_var = 1.0 / variances
        log_det = np.sum(np.log(variances), axis=1)  # (K,)
        quad = np.sum(diff * diff * inv_var, axis=1)  # (K,)
        return -0.5 * (log_det + quad)

    log_delta = np.zeros((N, K))  # dynamic table
    psi = np.zeros((N, K), dtype=int)

    # Initialization (uniform prior)
    log_pi = np.zeros(K) - np.log(K)

    log_delta[0] = log_pi + log_emission_prob(event_feats[0])

    # Forward
    for t in range(1, N):
        log_emit = log_emission_prob(event_feats[t])
        for k in range(K):
            # best previous state j -> k
            trans_scores = log_delta[t - 1] + logT[:, k]
            j_star = np.argmax(trans_scores)
            log_delta[t, k] = trans_scores[j_star] + log_emit[k]
            psi[t, k] = j_star

    # Backward (backtracking)
    smoothed = np.zeros(N, dtype=int)
    smoothed[-1] = np.argmax(log_delta[-1])
    for t in range(N - 2, -1, -1):
        smoothed[t] = psi[t + 1, smoothed[t + 1]]

    return smoothed


# ============================================================
# 8. Pruning + temporal transitions + graph stats
# ============================================================

def prune_states_by_fraction(
    states: np.ndarray,
    min_fraction: float = 0.002,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Merge only *extremely* small states (occupancy < min_fraction)
    into nearest larger state. For complex system analysis, you
    usually want min_fraction very small (~0.1–0.2%).
    """
    states = np.asarray(states, dtype=int)
    unique, counts = np.unique(states, return_counts=True)
    N = len(states)
    occ = counts / float(N)

    small = unique[occ < min_fraction]
    large = unique[occ >= min_fraction]

    if len(large) == 0 or len(small) == 0:
        # nothing to merge
        return states, unique

    new_states = states.copy()
    for s in small:
        target = large[np.argmin(np.abs(large - s))]
        new_states[new_states == s] = target

    # Relabel
    unique2 = np.unique(new_states)
    mapping = {old: new for new, old in enumerate(unique2)}
    relabeled = np.vectorize(mapping.get)(new_states)

    return relabeled, unique2


def transition_matrix_from_states(
    states: np.ndarray,
    alpha: float = 1e-3,
) -> np.ndarray:
    """
    Build a (K, K) transition matrix from a sequence of state labels.
    """
    states = np.asarray(states, dtype=int)
    N = len(states)
    K = int(states.max() + 1)
    T_counts = np.full((K, K), alpha)

    for i in range(N - 1):
        T_counts[states[i], states[i + 1]] += 1.0

    T = T_counts / T_counts.sum(axis=1, keepdims=True)
    return T


def adjacency_from_transition(
    T_mat: np.ndarray,
    min_prob: float = 0.02,
    remove_self_loops: bool = True,
) -> np.ndarray:
    """
    Build an adjacency matrix from a transition matrix by thresholding.
    """
    A = (T_mat >= min_prob).astype(int)
    if remove_self_loops:
        np.fill_diagonal(A, 0)
    return A


def compute_network_statistics(
    adjacency: np.ndarray,
    states: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Compute basic graph statistics for an adjacency matrix.

    Returns:
        - density
        - clustering_coefficient (average)
        - avg_shortest_path_length (if connected)
        - degree_mean, degree_std
    """
    K = adjacency.shape[0]
    G = nx.from_numpy_array(adjacency, create_using=nx.DiGraph)

    # For density, convert to undirected to match typical convention
    G_und = G.to_undirected()
    density = nx.density(G_und)

    # Clustering
    clustering = nx.clustering(G_und)
    clustering_coeff = float(np.mean(list(clustering.values()))) if clustering else 0.0

    # Shortest path length (for largest strongly connected component)
    try:
        if G_und.number_of_nodes() > 0 and nx.is_connected(G_und):
            avg_path_len = nx.average_shortest_path_length(G_und)
        else:
            # Fallback: giant component
            comps = list(nx.connected_components(G_und))
            if len(comps) > 0:
                giant = G_und.subgraph(max(comps, key=len)).copy()
                if giant.number_of_nodes() > 1:
                    avg_path_len = nx.average_shortest_path_length(giant)
                else:
                    avg_path_len = float("inf")
            else:
                avg_path_len = float("inf")
    except nx.NetworkXError:
        avg_path_len = float("inf")

    degree_seq = [d for _, d in G_und.degree()]
    degree_mean = float(np.mean(degree_seq)) if degree_seq else 0.0
    degree_std = float(np.std(degree_seq)) if degree_seq else 0.0

    return {
        "density": density,
        "clustering_coefficient": clustering_coeff,
        "avg_shortest_path_length": avg_path_len,
        "degree_mean": degree_mean,
        "degree_std": degree_std,
    }


# ============================================================
# 9. Hybrid network construction
# ============================================================

def build_hybrid_network(
    states: np.ndarray,
    latent_feats: np.ndarray,
    use_top_k: bool = True,
    top_k: int = 8,
    similarity_threshold: float = 0.3,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Build a hybrid network over STATES:

    - Nodes = distinct states
    - Temporal edges: if there is at least one transition i->j in the
      state sequence, we connect i--j.
    - Similarity edges: connect state centroids based on cosine
      similarity in latent space (FactorAnalysis space).

    Args
    ----
    states : (N,)
        Sequence of pruned state labels.
    latent_feats : (N, D)
        Latent features per event (same length as states).
    use_top_k : bool
        If True, connect each state to its top_k most similar others.
        Otherwise use similarity_threshold.
    top_k : int
        Number of neighbors for similarity edges.
    similarity_threshold : float
        Threshold on cosine similarity if not using top_k.

    Returns
    -------
    A : (K, K) np.ndarray
        Hybrid adjacency matrix (undirected, no self-loops).
    meta : dict
        Basic graph statistics for this network.
    """
    states = np.asarray(states, dtype=int)
    N = len(states)
    K = int(states.max() + 1)

    # --- Temporal adjacency from observed transitions ---
    A_temp = np.zeros((K, K), dtype=int)
    for i in range(N - 1):
        s1, s2 = states[i], states[i + 1]
        if s1 != s2:
            A_temp[s1, s2] = 1
            A_temp[s2, s1] = 1  # undirected for structural view

    # --- Similarity adjacency from state centroids in latent space ---
    centroids = np.zeros((K, latent_feats.shape[1]))
    counts = np.zeros(K, dtype=int)
    for s, x in zip(states, latent_feats):
        centroids[s] += x
        counts[s] += 1
    for k in range(K):
        if counts[k] > 0:
            centroids[k] /= counts[k]

    # Cosine similarity between centroids
    sim = cosine_similarity(centroids)  # (K, K)
    np.fill_diagonal(sim, 0.0)

    A_sim = np.zeros((K, K), dtype=int)
    if use_top_k:
        for i in range(K):
            row = sim[i].copy()
            idx = np.argsort(row)[::-1]  # descending
            # top_k valid neighbors
            neighbors = [j for j in idx if j != i][:top_k]
            for j in neighbors:
                A_sim[i, j] = 1
                A_sim[j, i] = 1
    else:
        A_sim[sim >= similarity_threshold] = 1

    # --- Hybrid adjacency is union of temporal + similarity ---
    A_hybrid = np.clip(A_temp + A_sim, 0, 1)
    np.fill_diagonal(A_hybrid, 0)

    stats = compute_network_statistics(A_hybrid, states)
    return A_hybrid, stats


# ============================================================
# 10. End-to-end driver
# ============================================================

def analyze_track_end_to_end(
    audio_path: str,
    event_mode: str = "beat",
    min_events: int = 8,
    target_min_states: int = 30,
    target_max_states: int = 80,
    similarity_top_k: int = 8,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Full pipeline from audio file to Complex System graph.

    Steps:
        1) Load & clean audio
        2) Frame-level features
        3) Event detection & aggregation
        4) Structural reweighting
        5) Self-similarity & structural complexity
        6) Intrinsic feature complexity & adaptive params
        7) FactorAnalysis latent space
        8) DP-style GMM clustering
        9) Sticky-like HMM smoothing
        10) Pruning small states
        11) Temporal-only vs Hybrid network

    Returns a nested dict with:
        - "audio"
        - "features"
        - "complexity"
        - "states"
        - "networks"
    """
    # 1) Audio
    y, sr = load_and_clean_audio(audio_path, sr=DEFAULT_SR)
    duration_sec = len(y) / float(sr)

    # 2) Frame features
    ff = extract_frame_features(y, sr, hop_length=DEFAULT_HOP_LENGTH)
    frame_feats, feature_names = ff.data, ff.names
    n_frames, n_feat = frame_feats.shape

    # 3) Events
    ev = detect_events(
        y=y,
        sr=sr,
        hop_length=DEFAULT_HOP_LENGTH,
        frame_feats=frame_feats,
        mode=event_mode,
        min_events=min_events,
    )
    event_feats_raw = ev.data
    event_idx = ev.indices
    durations_frames = ev.durations_frames
    n_events = event_feats_raw.shape[0]

    # 4) Structural reweighting
    event_feats_weighted = reweight_features_for_structure(
        event_feats=event_feats_raw,
        feature_names=feature_names,
        harmonic_weight=4.0,
        rhythmic_weight=2.5,
        timbre_weight=0.5,
    )

    # 5) SSM & structural complexity
    SSM = compute_self_similarity_matrix(event_feats_weighted, window_size=3)
    structural_complexity = estimate_structural_complexity(SSM)

    # 6) Intrinsic feature complexity & params
    feature_complexity = estimate_feature_complexity(event_feats_weighted)
    params = estimate_optimal_parameters(
        event_feats=event_feats_weighted,
        audio_duration_sec=duration_sec,
        target_min_states=target_min_states,
        target_max_states=target_max_states,
    )

    # 7) FactorAnalysis latent space
    n_factors = int(params["n_factors"])
    fa = FactorAnalysis(
        n_components=n_factors,
        random_state=random_state,
    )
    latent_Z = fa.fit_transform(event_feats_weighted)

    # 8) DP-style GMM clustering
    labels_raw, gmm_model = cluster_events_dp_gmm(
        event_feats=latent_Z,
        dp_concentration=params["dp_concentration"],
        max_components=params["max_components"],
        rare_min_count=params["rare_min_count"],
        random_state=random_state,
    )

    # 9) Sticky HMM smoothing
    states_full = smooth_states_sticky_hmm(
        labels=labels_raw,
        event_feats=latent_Z,
        kappa_base=params["sticky_kappa"],
        alpha=params["dirichlet_alpha"],
        adaptive_kappa=params["adaptive_kappa"],
    )

    # 10) Pruning tiny states
    states_pruned, kept_states = prune_states_by_fraction(
        states_full,
        min_fraction=params["prune_min_fraction"],
    )

    # Occupancies
    unique_states, counts = np.unique(states_pruned, return_counts=True)
    occupancies = counts / float(len(states_pruned))

    # 11a) Temporal-only network
    T_temporal = transition_matrix_from_states(states_pruned)
    A_temporal = adjacency_from_transition(
        T_mat=T_temporal,
        min_prob=params["T_min_prob"],
        remove_self_loops=True,
    )
    temporal_stats = compute_network_statistics(A_temporal, states_pruned)

    # 11b) Hybrid network
    A_hybrid, hybrid_stats = build_hybrid_network(
        states=states_pruned,
        latent_feats=latent_Z,
        use_top_k=True,
        top_k=similarity_top_k,
        similarity_threshold=0.3,
    )

    results: Dict[str, Any] = {
        "audio": {
            "path": audio_path,
            "sr": sr,
            "duration_sec": duration_sec,
            "n_frames": n_frames,
            "n_events": n_events,
        },
        "features": {
            "frame_feats": frame_feats,
            "feature_names": feature_names,
            "event_feats_raw": event_feats_raw,
            "event_feats_weighted": event_feats_weighted,
            "event_idx": event_idx,
            "durations_frames": durations_frames,
            "latent_Z": latent_Z,
        },
        "complexity": {
            "feature_complexity": feature_complexity,
            "structural_complexity": structural_complexity,
            "params": params,
        },
        "states": {
            "labels_raw": labels_raw,
            "states_full": states_full,
            "states_pruned": states_pruned,
            "kept_states": kept_states,
            "occupancies": occupancies,
        },
        "networks": {
            "temporal_only": {
                "transition_matrix": T_temporal,
                "adjacency": A_temporal,
                "stats": temporal_stats,
            },
            "hybrid": {
                "adjacency": A_hybrid,
                "stats": hybrid_stats,
            },
            "SSM": SSM,
        },
    }

    return results

