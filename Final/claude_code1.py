"""
Extended Complex Music System Analysis - Multiple Methodological Options
--------------------------------------------------------------------------
Integra metodi alternativi basati su letteratura MIR:
1. DP-HMM integrato (Qi et al. 2007)
2. Segmentazione basata su novelty/self-similarity (Foote 2000)
3. Feature alternative (log-mel, HPCP, tonnetz)
4. Clustering alternative (K-means, HAC, DBSCAN, Spectral)
5. Network construction alternative (epsilon-threshold, fully connected)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Any, Tuple, List, Optional
from enum import Enum

import numpy as np
import scipy.signal as spsig
import scipy.stats as stats
import networkx as nx
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist, squareform

from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.cluster import KMeans, DBSCAN, SpectralClustering
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

import librosa
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# ENUMERATIONS FOR METHOD SELECTION
# ============================================================

class SegmentationMethod(Enum):
    BEAT = "beat"
    ONSET = "onset"
    NOVELTY = "novelty"  # Foote 2000
    FIXED_WINDOW = "fixed_window"

class FeatureSet(Enum):
    STANDARD = "standard"  # MFCC + chroma + spectral
    LOG_MEL = "log_mel"    # Mel-spectrogram logaritmico
    EXTENDED = "extended"  # + HPCP + tonnetz + rolloff

class ClusteringMethod(Enum):
    DP_GMM = "dp_gmm"           # Bayesian GMM (attuale)
    DP_HMM = "dp_hmm"           # Integrated DP-HMM (Qi 2007)
    KMEANS = "kmeans"
    HAC = "hac"                 # Hierarchical Agglomerative
    DBSCAN = "dbscan"
    SPECTRAL = "spectral"

class NetworkMethod(Enum):
    KNN_ADAPTIVE = "knn_adaptive"      # Attuale
    KNN_FIXED = "knn_fixed"
    EPSILON_THRESHOLD = "epsilon"
    FULLY_CONNECTED = "fully_connected"

class DimensionalityReduction(Enum):
    FACTOR_ANALYSIS = "fa"
    PCA = "pca"
    NONE = "none"

# ============================================================
# CONSTANTS
# ============================================================

DEFAULT_SR = 22050
DEFAULT_HOP_LENGTH = 512

# ============================================================
# 1. Audio Loading (unchanged)
# ============================================================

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
# 2. EXTENDED FEATURE EXTRACTION
# ============================================================

@dataclass
class FrameFeatures:
    data: np.ndarray
    names: List[str]


def extract_frame_features(
    y: np.ndarray,
    sr: int,
    hop_length: int = DEFAULT_HOP_LENGTH,
    feature_set: FeatureSet = FeatureSet.STANDARD,
) -> FrameFeatures:
    """Feature extraction con set configurabili"""
    
    y_harm, y_perc = librosa.effects.hpss(y)
    S = np.abs(librosa.stft(y, hop_length=hop_length))
    n_frames = S.shape[1]
    
    def fix(F): 
        return librosa.util.fix_length(F, size=n_frames, axis=1)
    
    features = []
    names = []
    
    if feature_set == FeatureSet.STANDARD:
        # Original feature set
        chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop_length, n_chroma=12)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop_length, n_mfcc=13)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        spec_centroid = librosa.feature.spectral_centroid(S=S, sr=sr)
        spec_bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)
        spec_contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)[np.newaxis, :]
        
        tempogram = librosa.feature.tempogram(onset_envelope=onset_env.flatten(), sr=sr, hop_length=hop_length)
        tempo_energy = tempogram.mean(axis=0)
        tempo_energy = librosa.util.fix_length(tempo_energy, size=n_frames)[np.newaxis, :]
        
        features = [
            fix(chroma), fix(mfcc), fix(mfcc_delta), fix(mfcc_delta2),
            fix(spec_centroid), fix(spec_bandwidth), fix(spec_contrast),
            fix(onset_env), tempo_energy
        ]
        
        names = (
            [f"chroma_{i}" for i in range(12)] +
            [f"mfcc_{i}" for i in range(13)] +
            [f"mfcc_delta_{i}" for i in range(13)] +
            [f"mfcc_delta2_{i}" for i in range(13)] +
            ["spec_centroid", "spec_bandwidth"] +
            [f"spec_contrast_{i}" for i in range(7)] +
            ["onset_env", "tempo_energy"]
        )
    
    elif feature_set == FeatureSet.LOG_MEL:
        # Log-mel spectrogram (alternativa compatta)
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop_length, n_mels=40)
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)
        
        chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop_length, n_chroma=12)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)[np.newaxis, :]
        
        features = [fix(log_mel), fix(chroma), fix(onset_env)]
        names = [f"log_mel_{i}" for i in range(40)] + [f"chroma_{i}" for i in range(12)] + ["onset_env"]
    
    elif feature_set == FeatureSet.EXTENDED:
        # Extended set con HPCP, tonnetz, rolloff
        chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop_length, n_chroma=12)
        
        # HPCP (Harmonic Pitch Class Profiles) - simile a chroma ma più dettagliato
        hpcp = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop_length, n_chroma=36)
        
        # Tonnetz (Tonal Centroid)
        tonnetz = librosa.feature.tonnetz(y=y_harm, sr=sr)
        
        mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop_length, n_mfcc=13)
        mfcc_delta = librosa.feature.delta(mfcc)
        
        spec_centroid = librosa.feature.spectral_centroid(S=S, sr=sr)
        spec_bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)
        spec_rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop_length)
        
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)[np.newaxis, :]
        
        features = [
            fix(chroma), fix(hpcp), fix(tonnetz),
            fix(mfcc), fix(mfcc_delta),
            fix(spec_centroid), fix(spec_bandwidth), fix(spec_rolloff), fix(zcr),
            fix(onset_env)
        ]
        
        names = (
            [f"chroma_{i}" for i in range(12)] +
            [f"hpcp_{i}" for i in range(36)] +
            [f"tonnetz_{i}" for i in range(6)] +
            [f"mfcc_{i}" for i in range(13)] +
            [f"mfcc_delta_{i}" for i in range(13)] +
            ["spec_centroid", "spec_bandwidth", "spec_rolloff", "zcr", "onset_env"]
        )
    
    feats = np.vstack(features).T
    return FrameFeatures(data=feats, names=names)


# ============================================================
# 3. EXTENDED SEGMENTATION METHODS
# ============================================================

@dataclass
class EventFeatures:
    data: np.ndarray
    indices: np.ndarray
    durations_frames: np.ndarray


def aggregate_features_over_events(
    frame_feats: np.ndarray, 
    event_boundaries: np.ndarray
) -> EventFeatures:
    """Aggregazione con mean pooling"""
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


def novelty_based_segmentation(
    frame_feats: np.ndarray,
    kernel_size: int = 64,
    threshold_percentile: float = 85.0
) -> np.ndarray:
    """
    Segmentazione basata su novelty curve (Foote 2000)
    Usa self-similarity matrix e kernel checkerboard
    """
    # Self-similarity matrix
    norms = np.linalg.norm(frame_feats, axis=1, keepdims=True) + 1e-9
    X_norm = frame_feats / norms
    S = np.dot(X_norm, X_norm.T)
    
    # Novelty kernel (checkerboard)
    kernel = np.ones((kernel_size, kernel_size))
    kernel[:kernel_size//2, kernel_size//2:] = -1
    kernel[kernel_size//2:, :kernel_size//2] = -1
    
    # Convoluzione
    novelty = np.zeros(S.shape[0])
    half = kernel_size // 2
    
    for i in range(half, S.shape[0] - half):
        window = S[i-half:i+half, i-half:i+half]
        novelty[i] = np.sum(window * kernel)
    
    # Peak detection su novelty
    threshold = np.percentile(novelty, threshold_percentile)
    peaks = []
    
    for i in range(1, len(novelty)-1):
        if novelty[i] > threshold and novelty[i] > novelty[i-1] and novelty[i] > novelty[i+1]:
            peaks.append(i)
    
    boundaries = np.unique([0] + peaks + [len(novelty)])
    return boundaries


def detect_events(
    y: np.ndarray,
    sr: int,
    hop_length: int,
    frame_feats: np.ndarray,
    method: SegmentationMethod = SegmentationMethod.BEAT,
    min_events: int = 8,
    fixed_window_sec: float = 2.0,
) -> EventFeatures:
    """Segmentazione con metodi multipli"""
    
    n_frames = frame_feats.shape[0]
    
    def get_boundaries(frames):
        if len(frames) == 0: 
            return np.array([0, n_frames], dtype=int)
        frames = np.sort(frames)
        bounds = np.unique(np.concatenate([[0], frames, [n_frames]]))
        return np.clip(bounds, 0, n_frames)
    
    if method == SegmentationMethod.BEAT:
        _, frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
        boundaries = get_boundaries(frames)
        
    elif method == SegmentationMethod.ONSET:
        frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop_length)
        boundaries = get_boundaries(frames)
        
        # Fallback
        if len(boundaries) - 1 < min_events:
            print("⚠️ Too few onsets, falling back to beat detection...")
            _, frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
            boundaries = get_boundaries(frames)
    
    elif method == SegmentationMethod.NOVELTY:
        boundaries = novelty_based_segmentation(frame_feats)
        print(f"   -> Novelty segmentation: {len(boundaries)-1} segments")
    
    elif method == SegmentationMethod.FIXED_WINDOW:
        # Finestra fissa in secondi
        window_frames = int(fixed_window_sec * sr / hop_length)
        boundaries = np.arange(0, n_frames + window_frames, window_frames)
        boundaries = np.clip(boundaries, 0, n_frames)
        boundaries = np.unique(boundaries)
        print(f"   -> Fixed window: {len(boundaries)-1} segments of ~{fixed_window_sec}s")
    
    return aggregate_features_over_events(frame_feats, boundaries)


# ============================================================
# 4. Feature Reweighting (unchanged)
# ============================================================

def reweight_features_for_structure(
    event_feats: np.ndarray,
    feature_names: List[str],
    harmonic_weight: float = 4.0,
    rhythmic_weight: float = 2.0,
    timbre_weight: float = 0.5,
) -> np.ndarray:
    """Scale first, then weight"""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(event_feats)
    X_weighted = X_scaled.copy()
    
    for i, name in enumerate(feature_names):
        lname = name.lower()
        w = 1.0
        if any(x in lname for x in ["chroma", "hpcp", "tonnetz"]):
            w = harmonic_weight
        elif any(x in lname for x in ["mfcc", "spec_", "mel", "zcr"]):
            w = timbre_weight
        elif any(x in lname for x in ["onset", "tempo"]):
            w = rhythmic_weight
        X_weighted[:, i] *= w

    return X_weighted


# ============================================================
# 5. EXTENDED CLUSTERING METHODS
# ============================================================

def cluster_dp_gmm(
    event_feats: np.ndarray,
    dp_concentration: float,
    max_components: int,
    random_state: int = 42,
) -> np.ndarray:
    """Bayesian GMM (metodo originale)"""
    bgmm = BayesianGaussianMixture(
        n_components=max_components,
        weight_concentration_prior=dp_concentration,
        covariance_type="diag",
        max_iter=500,
        random_state=random_state,
    )
    return bgmm.fit_predict(event_feats)


def cluster_dp_hmm_integrated(
    event_feats: np.ndarray,
    max_components: int,
    kappa: float = 15.0,
    n_iter: int = 100,
    random_state: int = 42,
) -> np.ndarray:
    """
    DP-HMM integrato stile Qi et al. 2007
    Usa sticky HDP-HMM con inferenza approssimata
    """
    np.random.seed(random_state)
    N, D = event_feats.shape
    K = max_components
    
    # Initialize con K-means
    kmeans = KMeans(n_clusters=min(K, N), random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(event_feats)
    
    # Parametri emissione (Gaussian)
    means = np.zeros((K, D))
    covs = np.zeros((K, D))
    
    for k in range(K):
        mask = labels == k
        if np.any(mask):
            means[k] = event_feats[mask].mean(axis=0)
            covs[k] = event_feats[mask].var(axis=0) + 1e-3
        else:
            means[k] = event_feats[np.random.randint(N)]
            covs[k] = 1.0
    
    # Transition matrix con stickiness
    alpha = 1.0
    T = np.ones((K, K)) * alpha / K
    for k in range(K):
        T[k, k] += kappa
    T = T / T.sum(axis=1, keepdims=True)
    
    # Iterative refinement (simplified Gibbs-like)
    for iteration in range(n_iter):
        # E-step: Forward-backward (approximated with Viterbi)
        log_T = np.log(T + 1e-12)
        log_delta = np.zeros((N, K))
        psi = np.zeros((N, K), dtype=int)
        
        def log_emission(x):
            diff = x - means
            return -0.5 * np.sum(np.log(2*np.pi*covs) + (diff**2)/covs, axis=1)
        
        log_delta[0] = log_emission(event_feats[0])
        
        for t in range(1, N):
            emit = log_emission(event_feats[t])
            scores = log_delta[t-1][:, None] + log_T
            best_prev = np.argmax(scores, axis=0)
            psi[t] = best_prev
            log_delta[t] = scores[best_prev, np.arange(K)] + emit
        
        # Backtrack
        labels = np.zeros(N, dtype=int)
        labels[-1] = np.argmax(log_delta[-1])
        for t in range(N-2, -1, -1):
            labels[t] = psi[t+1, labels[t+1]]
        
        # M-step: Update parameters
        for k in range(K):
            mask = labels == k
            if np.any(mask):
                means[k] = event_feats[mask].mean(axis=0)
                covs[k] = event_feats[mask].var(axis=0) + 1e-3
        
        # Update transitions
        T_counts = np.ones((K, K)) * 0.1
        for i in range(N-1):
            T_counts[labels[i], labels[i+1]] += 1.0
        for k in range(K):
            T_counts[k, k] += kappa
        T = T_counts / T_counts.sum(axis=1, keepdims=True)
    
    return labels


def cluster_kmeans(event_feats: np.ndarray, n_clusters: int, random_state: int = 42) -> np.ndarray:
    """K-means standard"""
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    return kmeans.fit_predict(event_feats)


def cluster_hac(event_feats: np.ndarray, n_clusters: int) -> np.ndarray:
    """Hierarchical Agglomerative Clustering"""
    Z = linkage(event_feats, method='ward')
    labels = fcluster(Z, n_clusters, criterion='maxclust') - 1
    return labels


def cluster_dbscan(event_feats: np.ndarray, eps: float = 0.5, min_samples: int = 3) -> np.ndarray:
    """DBSCAN"""
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(event_feats)
    # Remap -1 (noise) to separate cluster
    if np.any(labels == -1):
        labels[labels == -1] = labels.max() + 1
    return labels


def cluster_spectral(event_feats: np.ndarray, n_clusters: int, random_state: int = 42) -> np.ndarray:
    """Spectral Clustering"""
    spectral = SpectralClustering(n_clusters=n_clusters, random_state=random_state, affinity='nearest_neighbors')
    return spectral.fit_predict(event_feats)


def apply_clustering(
    event_feats: np.ndarray,
    method: ClusteringMethod,
    params: Dict[str, Any]
) -> np.ndarray:
    """Dispatch clustering method"""
    
    if method == ClusteringMethod.DP_GMM:
        return cluster_dp_gmm(
            event_feats,
            params['dp_concentration'],
            params['max_components']
        )
    
    elif method == ClusteringMethod.DP_HMM:
        return cluster_dp_hmm_integrated(
            event_feats,
            params['max_components'],
            params.get('sticky_kappa', 15.0)
        )
    
    elif method == ClusteringMethod.KMEANS:
        n_clusters = params.get('n_clusters', 30)
        return cluster_kmeans(event_feats, n_clusters)
    
    elif method == ClusteringMethod.HAC:
        n_clusters = params.get('n_clusters', 30)
        return cluster_hac(event_feats, n_clusters)
    
    elif method == ClusteringMethod.DBSCAN:
        eps = params.get('dbscan_eps', 0.5)
        min_samples = params.get('dbscan_min_samples', 3)
        return cluster_dbscan(event_feats, eps, min_samples)
    
    elif method == ClusteringMethod.SPECTRAL:
        n_clusters = params.get('n_clusters', 30)
        return cluster_spectral(event_feats, n_clusters)
    
    else:
        raise ValueError(f"Unknown clustering method: {method}")


# ============================================================
# 6. HMM Smoothing (optional, può essere skippato)
# ============================================================

def smooth_states_sticky_hmm(
    labels: np.ndarray,
    event_feats: np.ndarray,
    kappa_base: float,
) -> np.ndarray:
    """Sticky HMM smoothing (opzionale)"""
    labels = np.asarray(labels, dtype=int)
    N = len(labels)
    K = int(labels.max() + 1)

    T_counts = np.ones((K, K)) * 0.1
    for i in range(N - 1):
        T_counts[labels[i], labels[i + 1]] += 1.0
    for k in range(K):
        T_counts[k, k] += kappa_base
        
    T = T_counts / T_counts.sum(axis=1, keepdims=True)
    logT = np.log(T + 1e-12)

    means = np.zeros((K, event_feats.shape[1]))
    variances = np.ones((K, event_feats.shape[1]))
    for k in range(K):
        idx = labels == k
        if np.any(idx):
            means[k] = event_feats[idx].mean(axis=0)
            variances[k] = event_feats[idx].var(axis=0) + 1e-3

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

    smoothed = np.zeros(N, dtype=int)
    smoothed[-1] = np.argmax(log_delta[-1])
    for t in range(N-2, -1, -1):
        smoothed[t] = psi[t+1, smoothed[t+1]]

    return smoothed

# ============================================================
# 7. EXTENDED NETWORK CONSTRUCTION METHODS
# ============================================================


def build_network_knn_adaptive(
    states: np.ndarray,
    latent_feats: np.ndarray,
    top_k_max: int = 8
) -> np.ndarray:
    """K-NN con k adattivo: ~10% dei nodi, min=2, max=top_k_max"""
    unique_states = np.unique(states)
    K = len(unique_states)
    mapping = {old: new for new, old in enumerate(unique_states)}
    
    # Temporal edges
    A_temp = np.zeros((K, K), dtype=int)
    for i in range(len(states) - 1):
        if states[i] != states[i+1]:
            s1, s2 = mapping[states[i]], mapping[states[i+1]]
            A_temp[s1, s2] = 1
            A_temp[s2, s1] = 1
    
    # Centroids per similarity
    centroids = np.zeros((K, latent_feats.shape[1]))
    for k in unique_states:
        mask = states == k
        if np.any(mask):
            centroids[mapping[k]] = latent_feats[mask].mean(axis=0)
    
    sim = cosine_similarity(centroids)
    np.fill_diagonal(sim, -1.0)
    
    # Adaptive k
    adaptive_k = max(2, int(K * 0.10))
    effective_k = min(top_k_max, adaptive_k)
    
    A_sim = np.zeros((K, K), dtype=int)
    for i in range(K):
        neighbors = np.argsort(sim[i])[::-1][:effective_k]
        for j in neighbors:
            if i != j:
                A_sim[i, j] = 1
                A_sim[j, i] = 1
    
    A_hybrid = np.clip(A_temp + A_sim, 0, 1)
    np.fill_diagonal(A_hybrid, 0)
    
    return A_hybrid


def build_network_knn_fixed(
    states: np.ndarray,
    latent_feats: np.ndarray,
    k: int = 5
) -> np.ndarray:
    """K-NN con k fisso"""
    unique_states = np.unique(states)
    K = len(unique_states)
    mapping = {old: new for new, old in enumerate(unique_states)}
    
    # Temporal
    A_temp = np.zeros((K, K), dtype=int)
    for i in range(len(states) - 1):
        if states[i] != states[i+1]:
            s1, s2 = mapping[states[i]], mapping[states[i+1]]
            A_temp[s1, s2] = 1
            A_temp[s2, s1] = 1
    
    # Centroids
    centroids = np.zeros((K, latent_feats.shape[1]))
    for k_old in unique_states:
        k_new = mapping[k_old]
        mask = states == k_old
        if np.any(mask):
            centroids[k_new] = latent_feats[mask].mean(axis=0)
    
    sim = cosine_similarity(centroids)
    np.fill_diagonal(sim, -1.0)
    
    # Fixed k
    A_sim = np.zeros((K, K), dtype=int)
    for i in range(K):
        neighbors = np.argsort(sim[i])[::-1][:k]
        for j in neighbors:
            if i != j:
                A_sim[i, j] = 1
                A_sim[j, i] = 1
    
    A_hybrid = np.clip(A_temp + A_sim, 0, 1)
    np.fill_diagonal(A_hybrid, 0)
    
    return A_hybrid


def build_network_epsilon_threshold(
    states: np.ndarray,
    latent_feats: np.ndarray,
    epsilon: float = 0.7
) -> np.ndarray:
    """Grafo epsilon-threshold: connetti se sim > epsilon"""
    unique_states = np.unique(states)
    K = len(unique_states)
    mapping = {old: new for new, old in enumerate(unique_states)}
    
    # Temporal
    A_temp = np.zeros((K, K), dtype=int)
    for i in range(len(states) - 1):
        if states[i] != states[i+1]:
            s1, s2 = mapping[states[i]], mapping[states[i+1]]
            A_temp[s1, s2] = 1
            A_temp[s2, s1] = 1
    
    # Centroids
    centroids = np.zeros((K, latent_feats.shape[1]))
    for k_old in unique_states:
        k_new = mapping[k_old]
        mask = states == k_old
        if np.any(mask):
            centroids[k_new] = latent_feats[mask].mean(axis=0)
    
    sim = cosine_similarity(centroids)
    np.fill_diagonal(sim, 0.0)
    
    # Threshold
    A_sim = (sim > epsilon).astype(int)
    
    A_hybrid = np.clip(A_temp + A_sim, 0, 1)
    np.fill_diagonal(A_hybrid, 0)
    
    return A_hybrid


def build_network_fully_connected(
    states: np.ndarray,
    latent_feats: np.ndarray,
    weight_threshold: float = 0.1
) -> np.ndarray:
    """Grafo completo pesato (poi binarizzato con threshold)"""
    unique_states = np.unique(states)
    K = len(unique_states)
    mapping = {old: new for new, old in enumerate(unique_states)}
    
    # Temporal
    A_temp = np.zeros((K, K))
    for i in range(len(states) - 1):
        if states[i] != states[i+1]:
            s1, s2 = mapping[states[i]], mapping[states[i+1]]
            A_temp[s1, s2] += 1.0
            A_temp[s2, s1] += 1.0
    
    # Normalize temporal
    max_temp = A_temp.max()
    if max_temp > 0:
        A_temp = A_temp / max_temp
    
    # Centroids
    centroids = np.zeros((K, latent_feats.shape[1]))
    for k_old in unique_states:
        k_new = mapping[k_old]
        mask = states == k_old
        if np.any(mask):
            centroids[k_new] = latent_feats[mask].mean(axis=0)
    
    sim = cosine_similarity(centroids)
    np.fill_diagonal(sim, 0.0)
    
    # Weighted combination
    A_weighted = 0.5 * A_temp + 0.5 * sim
    
    # Binarize
    A_binary = (A_weighted > weight_threshold).astype(int)
    np.fill_diagonal(A_binary, 0)
    
    return A_binary


def build_network(
    states: np.ndarray,
    latent_feats: np.ndarray,
    method: NetworkMethod = NetworkMethod.KNN_ADAPTIVE,
    **kwargs
) -> np.ndarray:
    """Dispatcher per metodi di costruzione network"""
    
    if method == NetworkMethod.KNN_ADAPTIVE:
        top_k_max = kwargs.get('top_k_max', 8)
        return build_network_knn_adaptive(states, latent_feats, top_k_max)
    
    elif method == NetworkMethod.KNN_FIXED:
        k = kwargs.get('knn_k', 5)
        return build_network_knn_fixed(states, latent_feats, k)
    
    elif method == NetworkMethod.EPSILON_THRESHOLD:
        epsilon = kwargs.get('epsilon', 0.7)
        return build_network_epsilon_threshold(states, latent_feats, epsilon)
    
    elif method == NetworkMethod.FULLY_CONNECTED:
        weight_threshold = kwargs.get('weight_threshold', 0.1)
        return build_network_fully_connected(states, latent_feats, weight_threshold)
    
    else:
        raise ValueError(f"Unknown network method: {method}")


# ============================================================
# 8. NETWORK METRICS & STATISTICS
# ============================================================

def compute_network_statistics(adjacency: np.ndarray) -> Dict[str, Any]:
    """Calcola metriche topologiche standard"""
    G = nx.from_numpy_array(adjacency)
    
    if G.number_of_nodes() == 0:
        return {
            "density": 0.0,
            "clustering_coefficient": 0.0,
            "avg_shortest_path_length": 0.0,
            "degree_mean": 0.0,
            "degree_std": 0.0,
            "n_nodes": 0,
            "n_edges": 0
        }
    
    density = nx.density(G)
    clustering = nx.average_clustering(G)
    
    # Shortest path (solo su giant component)
    if nx.is_connected(G):
        path_len = nx.average_shortest_path_length(G)
    else:
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        if len(comps) > 0 and len(comps[0]) > 1:
            giant = G.subgraph(comps[0])
            path_len = nx.average_shortest_path_length(giant)
        else:
            path_len = 0.0
    
    degrees = [d for _, d in G.degree()]
    
    return {
        "density": density,
        "clustering_coefficient": clustering,
        "avg_shortest_path_length": path_len,
        "degree_mean": np.mean(degrees) if degrees else 0.0,
        "degree_std": np.std(degrees) if degrees else 0.0,
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges()
    }


def compute_degree_distribution(adjacency: np.ndarray) -> Dict[str, Any]:
    """Analizza distribuzione dei gradi"""
    G = nx.from_numpy_array(adjacency)
    degrees = [d for _, d in G.degree()]
    
    if not degrees:
        return {"degrees": [], "histogram": ([], [])}
    
    hist, bins = np.histogram(degrees, bins='auto')
    
    return {
        "degrees": degrees,
        "histogram": (hist, bins),
        "max_degree": np.max(degrees),
        "min_degree": np.min(degrees)
    }


def compute_centrality_metrics(adjacency: np.ndarray) -> Dict[str, np.ndarray]:
    """Calcola centralità: degree, betweenness, PageRank"""
    G = nx.from_numpy_array(adjacency)
    
    if G.number_of_nodes() == 0:
        return {
            "degree_centrality": np.array([]),
            "betweenness_centrality": np.array([]),
            "pagerank": np.array([])
        }
    
    degree_cent = nx.degree_centrality(G)
    betweenness_cent = nx.betweenness_centrality(G)
    pagerank = nx.pagerank(G, alpha=0.85)
    
    # Convert to arrays (sorted by node index)
    n = G.number_of_nodes()
    degree_arr = np.array([degree_cent[i] for i in range(n)])
    betweenness_arr = np.array([betweenness_cent[i] for i in range(n)])
    pagerank_arr = np.array([pagerank[i] for i in range(n)])
    
    return {
        "degree_centrality": degree_arr,
        "betweenness_centrality": betweenness_arr,
        "pagerank": pagerank_arr
    }


def compare_with_random_models(adjacency: np.ndarray) -> Dict[str, Any]:
    """Confronta con modelli nulli (Erdős-Rényi, Configuration)"""
    G = nx.from_numpy_array(adjacency)
    
    if G.number_of_nodes() < 2:
        return {}
    
    n = G.number_of_nodes()
    m = G.number_of_edges()
    
    # Erdős-Rényi
    p = m / (n * (n - 1) / 2) if n > 1 else 0
    G_er = nx.erdos_renyi_graph(n, p, seed=42)
    
    stats_er = {
        "density": nx.density(G_er),
        "clustering": nx.average_clustering(G_er)
    }
    
    if nx.is_connected(G_er):
        stats_er["avg_path_length"] = nx.average_shortest_path_length(G_er)
    else:
        stats_er["avg_path_length"] = 0.0
    
    # Configuration model (preserva degree sequence)
    degree_seq = [d for _, d in G.degree()]
    try:
        G_conf = nx.configuration_model(degree_seq, seed=42)
        G_conf = nx.Graph(G_conf)  # Remove multi-edges
        G_conf.remove_edges_from(nx.selfloop_edges(G_conf))
        
        stats_conf = {
            "density": nx.density(G_conf),
            "clustering": nx.average_clustering(G_conf)
        }
        
        if nx.is_connected(G_conf):
            stats_conf["avg_path_length"] = nx.average_shortest_path_length(G_conf)
        else:
            stats_conf["avg_path_length"] = 0.0
    except:
        stats_conf = stats_er.copy()
    
    return {
        "erdos_renyi": stats_er,
        "configuration": stats_conf
    }


# ============================================================
# 9. DIMENSIONALITY REDUCTION OPTIONS
# ============================================================

class DimReductionMethod(Enum):
    FACTOR_ANALYSIS = "fa"
    PCA = "pca"
    NONE = "none"


def apply_dimensionality_reduction(
    event_feats: np.ndarray,
    method: DimReductionMethod = DimReductionMethod.FACTOR_ANALYSIS,
    n_components: int = 16
) -> np.ndarray:
    """Applica riduzione dimensionale"""
    
    if method == DimReductionMethod.NONE:
        return event_feats
    
    elif method == DimReductionMethod.PCA:
        pca = PCA(n_components=n_components, random_state=42)
        return pca.fit_transform(event_feats)
    
    elif method == DimReductionMethod.FACTOR_ANALYSIS:
        fa = FactorAnalysis(n_components=n_components, random_state=42)
        return fa.fit_transform(event_feats)
    
    else:
        raise ValueError(f"Unknown dimensionality reduction method: {method}")


# ============================================================
# 10. PARAMETER ESTIMATION
# ============================================================

def estimate_optimal_parameters(
    event_feats: np.ndarray,
    audio_duration_sec: float,
    target_min_states: int = 30,
    target_max_states: int = 80,
) -> Dict[str, Any]:
    """Stima parametri ottimali da feature"""
    N, F = event_feats.shape
    
    # PCA for intrinsic dim
    pca = PCA(n_components=min(F, N))
    pca.fit(event_feats)
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    intrinsic_dim = int(np.searchsorted(cumsum, 0.90) + 1)
    
    # Initial guesses
    n_factors = int(np.clip(intrinsic_dim + 4, 12, 24))
    approx_states = np.clip(N / 10.0, target_min_states, target_max_states)
    max_components = int(approx_states * 2.0)
    
    # Concentration
    dp_concentration = 10.0
    
    return {
        "n_factors": n_factors,
        "dp_concentration": dp_concentration,
        "max_components": max_components,
        "n_clusters": int(approx_states),  # per K-means, HAC, etc.
        "sticky_kappa": 15.0,
        "harmonic_weight": 4.0,
        "rhythmic_weight": 2.0,
        "timbre_weight": 0.5,
        "top_k_max": 8,
        "knn_k": 5,
        "epsilon": 0.7,
        "dbscan_eps": 0.5,
        "dbscan_min_samples": 3,
    }


# ============================================================
# 11. MAIN ANALYSIS PIPELINE
# ============================================================

def analyze_track_extended(
    audio_path: str,
    # Segmentation
    segmentation_method: str = "beat",
    fixed_window_sec: float = 2.0,
    # Features
    feature_set: str = "standard",
    harmonic_weight: float = 4.0,
    rhythmic_weight: float = 2.0,
    timbre_weight: float = 0.5,
    # Dimensionality
    dim_reduction: str = "fa",
    n_factors_override: Optional[int] = None,
    # Clustering
    clustering_method: str = "dp_gmm",
    n_clusters_override: Optional[int] = None,
    concentration_override: Optional[float] = None,
    sticky_kappa_override: Optional[float] = None,
    dbscan_eps: Optional[float] = None,
    dbscan_min_samples: Optional[int] = None,
    apply_hmm_smoothing: bool = True,
    # Network
    network_method: str = "knn_adaptive",
    knn_k: int = 5,
    epsilon: float = 0.7,
    top_k_max: int = 8,
    # Other
    min_events: int = 8,
) -> Dict[str, Any]:
    """
    Pipeline completa con tutte le opzioni configurabili
    
    Parameters:
    -----------
    segmentation_method: "beat" | "onset" | "novelty" | "fixed_window"
    feature_set: "standard" | "log_mel" | "extended"
    dim_reduction: "fa" | "pca" | "none"
    clustering_method: "dp_gmm" | "dp_hmm" | "kmeans" | "hac" | "dbscan" | "spectral"
    network_method: "knn_adaptive" | "knn_fixed" | "epsilon" | "fully_connected"
    """
    
    # Import delle funzioni dalle sezioni 1-6 (assumo siano disponibili)
    from your_module import (
        load_and_clean_audio,
        extract_frame_features,
        detect_events,
        reweight_features_for_structure,
        apply_clustering,
        smooth_states_sticky_hmm,
        SegmentationMethod,
        FeatureSet,
        ClusteringMethod
    )
    
    print(f"🎵 Analyzing: {audio_path}")
    
    # 1. Load audio
    y, sr = load_and_clean_audio(audio_path)
    duration = len(y) / sr
    print(f"   Duration: {duration:.1f}s")
    
    # 2. Extract features
    seg_method = SegmentationMethod(segmentation_method)
    feat_set = FeatureSet(feature_set)
    
    ff = extract_frame_features(y, sr, feature_set=feat_set)
    print(f"   Features: {ff.data.shape[1]} dimensions")
    
    # 3. Detect events
    ev = detect_events(
        y, sr, 512, ff.data,
        method=seg_method,
        min_events=min_events,
        fixed_window_sec=fixed_window_sec
    )
    print(f"   Events: {len(ev.data)}")
    
    # 4. Reweight features
    X_w = reweight_features_for_structure(
        ev.data, ff.names,
        harmonic_weight=harmonic_weight,
        rhythmic_weight=rhythmic_weight,
        timbre_weight=timbre_weight
    )
    
    # 5. Estimate parameters
    params = estimate_optimal_parameters(X_w, duration)
    
    # Apply overrides
    if n_factors_override is not None:
        params["n_factors"] = n_factors_override
    if n_clusters_override is not None:
        params["n_clusters"] = n_clusters_override
    if concentration_override is not None:
        params["dp_concentration"] = concentration_override
    if sticky_kappa_override is not None:
        params["sticky_kappa"] = sticky_kappa_override
    if dbscan_eps is not None:
        params["dbscan_eps"] = dbscan_eps
    if dbscan_min_samples is not None:
        params["dbscan_min_samples"] = dbscan_min_samples
    
    # 6. Dimensionality reduction
    dim_method = DimReductionMethod(dim_reduction)
    Z = apply_dimensionality_reduction(X_w, dim_method, params["n_factors"])
    print(f"   Latent space: {Z.shape[1]} dimensions")
    
    # 7. Clustering
    clust_method = ClusteringMethod(clustering_method)
    labels = apply_clustering(Z, clust_method, params)
    print(f"   Initial clusters: {len(np.unique(labels))}")
    
    # 8. Optional HMM smoothing
    if apply_hmm_smoothing and clustering_method not in ["dp_hmm"]:
        states = smooth_states_sticky_hmm(labels, Z, params["sticky_kappa"])
        print(f"   After smoothing: {len(np.unique(states))} states")
    else:
        states = labels
    
    # 9. Remap to contiguous IDs
    unique_states = np.unique(states)
    remap = {old: new for new, old in enumerate(unique_states)}
    states = np.vectorize(remap.get)(states)
    
    print(f"   Final states: {len(unique_states)}")
    
    # 10. Build network
    net_method = NetworkMethod(network_method)
    adj = build_network(
        states, Z, net_method,
        top_k_max=top_k_max,
        knn_k=knn_k,
        epsilon=epsilon
    )
    
    # 11. Compute statistics
    stats = compute_network_statistics(adj)
    degree_dist = compute_degree_distribution(adj)
    centrality = compute_centrality_metrics(adj)
    random_comparison = compare_with_random_models(adj)
    
    print(f"   Network: {stats['n_nodes']} nodes, {stats['n_edges']} edges")
    print(f"   Density: {stats['density']:.3f}, Clustering: {stats['clustering_coefficient']:.3f}")
    
    return {
        "n_states": len(unique_states),
        "states": states,
        "adjacency": adj,
        "stats": stats,
        "degree_distribution": degree_dist,
        "centrality": centrality,
        "random_comparison": random_comparison,
        "params": params,
        "latent_features": Z,
        "event_times": ev.indices,
        "duration": duration
    }


# ============================================================
# 12. UTILITY: COMPARE METHODS
# ============================================================

def compare_methods(
    audio_path: str,
    methods_config: Dict[str, Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    """
    Confronta più configurazioni metodologiche
    
    Example:
    --------
    configs = {
        "baseline": {
            "segmentation_method": "beat",
            "clustering_method": "dp_gmm",
            "network_method": "knn_adaptive"
        },
        "novelty_dphmm": {
            "segmentation_method": "novelty",
            "clustering_method": "dp_hmm",
            "network_method": "epsilon"
        },
        "hac_kmeans": {
            "segmentation_method": "onset",
            "clustering_method": "hac",
            "network_method": "knn_fixed"
        }
    }
    
    results = compare_methods("track.mp3", configs)
    """
    
    results = {}
    
    for name, config in methods_config.items():
        print(f"\n{'='*60}")
        print(f"Method: {name}")
        print(f"{'='*60}")
        
        try:
            result = analyze_track_extended(audio_path, **config)
            results[name] = result
        except Exception as e:
            print(f"❌ Failed: {e}")
            results[name] = {"error": str(e)}
    
    return results


# ============================================================
# 13. EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    # Example 1: Single analysis
    result = analyze_track_extended(
        "path/to/track.mp3",
        segmentation_method="beat",
        feature_set="standard",
        clustering_method="dp_gmm",
        network_method="knn_adaptive",
        harmonic_weight=4.0,
        rhythmic_weight=2.0,
        timbre_weight=0.5
    )
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"States: {result['n_states']}")
    print(f"Density: {result['stats']['density']:.3f}")
    print(f"Clustering coef: {result['stats']['clustering_coefficient']:.3f}")
    print(f"Avg path length: {result['stats']['avg_shortest_path_length']:.3f}")
    
    # Example 2: Compare methods
    configs = {
        "baseline_dpgmm": {
            "segmentation_method": "beat",
            "clustering_method": "dp_gmm",
            "network_method": "knn_adaptive"
        },
        "integrated_dphmm": {
            "segmentation_method": "beat",
            "clustering_method": "dp_hmm",
            "network_method": "knn_adaptive",
            "apply_hmm_smoothing": False  # Already integrated
        },
        "novelty_hac": {
            "segmentation_method": "novelty",
            "clustering_method": "hac",
            "network_method": "epsilon",
            "epsilon": 0.75
        },
        "kmeans_fixed": {
            "segmentation_method": "onset",
            "clustering_method": "kmeans",
            "n_clusters_override": 40,
            "network_method": "knn_fixed",
            "knn_k": 5
        }
    }
    
    comparison = compare_methods("path/to/track.mp3", configs)
    
    # Print comparison table
    print("\n" + "="*80)
    print("METHOD COMPARISON")
    print("="*80)
    print(f"{'Method':<20} {'States':<10} {'Density':<10} {'Clustering':<12} {'AvgPath':<10}")
    print("-"*80)
    
    for name, res in comparison.items():
        if "error" not in res:
            print(f"{name:<20} {res['n_states']:<10} "
                  f"{res['stats']['density']:<10.3f} "
                  f"{res['stats']['clustering_coefficient']:<12.3f} "
                  f"{res['stats']['avg_shortest_path_length']:<10.3f}")