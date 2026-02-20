"""
Advanced Non-Parametric Music Analysis Pipeline for Complex Systems
=====================================================================

Key improvements from state-of-the-art research:
1. Novelty-based segmentation via SSM + checkerboard kernel (Foote method)
2. HDBSCAN density-based clustering (no predefined K)
3. Adaptive thresholding using local statistics (median/percentile)
4. Genre-adaptive feature weighting (classical/techno/pop)
5. Multi-scale analysis for boundary detection
6. Minimal arbitrary parameters

References:
- Foote (2000): Novelty detection with checkerboard kernels
- Serra et al. (2014): Structure features for unsupervised segmentation
- Hernández-Oliván et al. (2023): Graph-based music structure analysis
- Nieto & Bello (2016): Adaptive thresholding for peak picking
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Any, Tuple, List, Optional
from enum import Enum

import numpy as np
import scipy.signal as spsig
from scipy.ndimage import gaussian_filter, median_filter
import networkx as nx

from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import BayesianGaussianMixture
from sklearn.mixture import GaussianMixture


import librosa
import librosa.display
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# GENRE CONFIGURATIONS
# ============================================================

class MusicGenre(Enum):
    """Supported music genres with different analysis strategies"""
    CLASSICAL = "classical"
    TECHNO = "techno"
    POP = "pop"
    GENERIC = "generic"  # Default balanced approach


@dataclass
class GenreConfig:
    """Genre-specific configuration for feature weighting and analysis"""
    name: str
    
    # Feature weights (multiplicative factors after standardization)
    harmonic_weight: float  # Chroma, tonal features
    rhythmic_weight: float  # Onset, tempo, percussive
    timbre_weight: float    # MFCC, spectral features
    
    # Segmentation parameters
    novelty_kernel_size_sec: float  # Checkerboard kernel size in seconds
    min_segment_duration_sec: float  # Minimum segment length
    
    # Onset detection sensitivity (0.0-1.0, higher = more sensitive)
    onset_sensitivity: float
    
    # HDBSCAN parameters
    min_cluster_size_ratio: float  # Fraction of total events (adaptive)
    min_samples_ratio: float       # Fraction for HDBSCAN min_samples


GENRE_CONFIGS: Dict[str, GenreConfig] = {
    # 🎻 CLASSICAL / piano / jazz-like
    "classical": GenreConfig(
        name="Classical",
        harmonic_weight=5.0,
        rhythmic_weight=1.0,
        timbre_weight=2.5,
        novelty_kernel_size_sec=4.0,
        min_segment_duration_sec=0.5,
        onset_sensitivity=0.25,
        min_cluster_size_ratio=0.03,
        min_samples_ratio=0.015,
    ),

    # 🎤 POP / ROCK / MAINSTREAM
    "pop": GenreConfig(
        name="Pop",
        harmonic_weight=2.5,
        rhythmic_weight=3.5,
        timbre_weight=3.0,
        novelty_kernel_size_sec=3.0,
        min_segment_duration_sec=0.7,
        onset_sensitivity=0.5,
        min_cluster_size_ratio=0.03,
        min_samples_ratio=0.015,
    ),

    # 🎧 TECHNO / EDM / DANCE
    "techno": GenreConfig(
        name="Techno",
        harmonic_weight=1.5,
        rhythmic_weight=5.0,
        timbre_weight=3.5,
        novelty_kernel_size_sec=2.5,
        min_segment_duration_sec=0.5,
        onset_sensitivity=0.8,
        min_cluster_size_ratio=0.03,
        min_samples_ratio=0.015,
    ),

    # 🧰 GENERIC fallback
    "generic": GenreConfig(
        name="Generic",
        harmonic_weight=3.0,
        rhythmic_weight=3.0,
        timbre_weight=3.0,
        novelty_kernel_size_sec=3.0,
        min_segment_duration_sec=0.7,
        onset_sensitivity=0.5,
        min_cluster_size_ratio=0.03,
        min_samples_ratio=0.015,
    ),
}



# ============================================================
# AUDIO LOADING
# ============================================================

DEFAULT_SR = 22050
DEFAULT_HOP_LENGTH = 512


def load_and_preprocess_audio(
    path: str,
    sr: int = DEFAULT_SR,
    hp_cutoff_hz: float = 40.0,
) -> Tuple[np.ndarray, int]:
    """Load audio with optional highpass filter and normalization"""
    y, sr = librosa.load(path, sr=sr, mono=True)
    
    # Highpass filter to remove DC and very low frequencies
    if hp_cutoff_hz > 0:
        sos = spsig.butter(2, hp_cutoff_hz, btype="highpass", fs=sr, output="sos")
        y = spsig.sosfilt(sos, y)
    
    # Normalize
    y = librosa.util.normalize(y)
    
    return y, sr


# ============================================================
# FEATURE EXTRACTION (TRANSPARENT FEATURES)
# ============================================================

@dataclass
class AudioFeatures:
    """Container for extracted audio features"""
    data: np.ndarray              # (n_frames, n_features)
    names: List[str]              # Feature names
    frame_times: np.ndarray       # Time stamps for frames
    
    # Separated components for genre-adaptive weighting
    harmonic_indices: List[int]   # Indices of harmonic features
    rhythmic_indices: List[int]   # Indices of rhythmic features
    timbre_indices: List[int]     # Indices of timbral features


def extract_transparent_features(
    y: np.ndarray,
    sr: int,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> AudioFeatures:
    """
    Extract physically interpretable features from audio signal.
    Returns features with clear semantic meaning for complex systems analysis.
    """
    # ============================================================
    # 0. HARMONIC / PERCUSSIVE SEPARATION + STFT
    # ============================================================
    # Separate harmonic and percussive components
    y_harm, y_perc = librosa.effects.hpss(y, margin=2.0)
    
    # Compute STFT for spectral features
    S = np.abs(librosa.stft(y, hop_length=hop_length))
    S_harm = np.abs(librosa.stft(y_harm, hop_length=hop_length))
    S_perc = np.abs(librosa.stft(y_perc, hop_length=hop_length))
    
    n_frames = S.shape[1]
    frame_times = librosa.frames_to_time(
        np.arange(n_frames), sr=sr, hop_length=hop_length
    )
    
    features = []
    names = []
    harmonic_idx = []
    rhythmic_idx = []
    timbre_idx = []
    
    current_idx = 0

    # ============================================================
    # 1. HARMONIC FEATURES
    # ============================================================
    # --- 1.1 Chroma (12 pitch classes) ---
    chroma = librosa.feature.chroma_cqt(
        y=y_harm, sr=sr, hop_length=hop_length, n_chroma=12
    )
    chroma = librosa.util.fix_length(chroma, size=n_frames, axis=1)
    features.append(chroma.T)
    for i in range(12):
        names.append(f"chroma_{i}")
        harmonic_idx.append(current_idx)
        current_idx += 1
    
    # --- 1.2 Tonnetz (tonal centroid features) ---
    tonnetz = librosa.feature.tonnetz(y=y_harm, sr=sr)
    tonnetz = librosa.util.fix_length(tonnetz, size=n_frames, axis=1)
    features.append(tonnetz.T)
    for i in range(6):
        names.append(f"tonnetz_{i}")
        harmonic_idx.append(current_idx)
        current_idx += 1

    # --- 1.3 Fundamental frequency (f0) + voiced confidence (pYIN) ---
    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y_harm,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
            hop_length=hop_length,
        )
        f0 = librosa.util.fix_length(f0, size=n_frames)
        voiced_probs = librosa.util.fix_length(voiced_probs, size=n_frames)
        f0 = np.nan_to_num(f0, nan=0.0)
        voiced_probs = np.nan_to_num(voiced_probs, nan=0.0)
    except Exception:
        f0 = np.zeros(n_frames, dtype=float)
        voiced_probs = np.zeros(n_frames, dtype=float)

    f0_feats = np.vstack([f0, voiced_probs]).T
    features.append(f0_feats)
    names.extend(["f0_hz", "f0_confidence"])
    harmonic_idx.extend([current_idx, current_idx + 1])
    current_idx += 2

    # ============================================================
    # 2. RHYTHMIC FEATURES
    # ============================================================
    # --- 2.1 Onset strength envelope ---
    onset_env = librosa.onset.onset_strength(
        y=y_perc, sr=sr, hop_length=hop_length
    )
    onset_env = librosa.util.fix_length(onset_env, size=n_frames)
    features.append(onset_env.reshape(-1, 1))
    names.append("onset_strength")
    rhythmic_idx.append(current_idx)
    current_idx += 1
    
    # --- 2.2 Tempogram (riassunto in mean/std per frame) ---
    tempogram = librosa.feature.tempogram(
        onset_envelope=onset_env, sr=sr, hop_length=hop_length
    )
    tempo_mean = tempogram.mean(axis=0)
    tempo_std = tempogram.std(axis=0)
    tempo_mean = librosa.util.fix_length(tempo_mean, size=n_frames)
    tempo_std = librosa.util.fix_length(tempo_std, size=n_frames)
    features.append(np.vstack([tempo_mean, tempo_std]).T)
    names.extend(["tempo_mean", "tempo_std"])
    for _ in range(2):
        rhythmic_idx.append(current_idx)
        current_idx += 1
    
    # --- 2.3 Percussive energy (RMS sulla componente percussiva) ---
    perc_energy = librosa.feature.rms(y=y_perc, hop_length=hop_length)
    perc_energy = librosa.util.fix_length(perc_energy, size=n_frames, axis=1)
    features.append(perc_energy.T)
    names.append("percussive_energy")
    rhythmic_idx.append(current_idx)
    current_idx += 1

    # ============================================================
    # 3. TIMBRAL FEATURES (MFCC + SPECTRAL + COMPLEXITY)
    # ============================================================
    # --- 3.1 MFCC (13 coefficients) ---
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=13, hop_length=hop_length
    )
    mfcc = librosa.util.fix_length(mfcc, size=n_frames, axis=1)
    features.append(mfcc.T)
    for i in range(13):
        names.append(f"mfcc_{i}")
        timbre_idx.append(current_idx)
        current_idx += 1

    # --- 3.2 Spectral complexity: entropy & flux ---
    power_spec = S ** 2
    power_norm = power_spec / (np.sum(power_spec, axis=0, keepdims=True) + 1e-10)

    # Spectral entropy (normalizzata [0,1])
    spec_entropy = -np.sum(
        power_norm * np.log(power_norm + 1e-10), axis=0
    )
    spec_entropy = spec_entropy / np.log(power_spec.shape[0])

    # Spectral flux (frame-wise change)
    diff = np.diff(power_norm, axis=1)
    spec_flux = np.sqrt((diff ** 2).sum(axis=0))
    spec_flux = np.concatenate([[0.0], spec_flux])  # pad per allineare a n_frames

    spec_entropy_fix = librosa.util.fix_length(spec_entropy, size=n_frames)
    spec_flux_fix = librosa.util.fix_length(spec_flux, size=n_frames)

    # --- 3.3 Spectral features standard ---
    spec_centroid = librosa.feature.spectral_centroid(S=S, sr=sr)
    spec_bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)
    spec_rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)
    spec_flatness = librosa.feature.spectral_flatness(S=S)
    spec_contrast = librosa.feature.spectral_contrast(
        S=S, sr=sr, n_bands=6
    )

    spec_feats = np.vstack([
        librosa.util.fix_length(spec_centroid, size=n_frames, axis=1),
        librosa.util.fix_length(spec_bandwidth, size=n_frames, axis=1),
        librosa.util.fix_length(spec_rolloff, size=n_frames, axis=1),
        librosa.util.fix_length(spec_flatness, size=n_frames, axis=1),
        spec_entropy_fix.reshape(1, -1),
        spec_flux_fix.reshape(1, -1),
        librosa.util.fix_length(spec_contrast, size=n_frames, axis=1),
    ]).T

    features.append(spec_feats)
    spec_names = [
        "spec_centroid",
        "spec_bandwidth",
        "spec_rolloff",
        "spec_flatness",
        "spec_entropy",
        "spec_flux",
    ] + [f"spec_contrast_{i}" for i in range(6)]
    names.extend(spec_names)
    for _ in spec_names:
        timbre_idx.append(current_idx)
        current_idx += 1

    # --- 3.4 Harmonic / Percussive energy ratio ---
    E_harm = np.sum(S_harm ** 2, axis=0)
    E_perc = np.sum(S_perc ** 2, axis=0)
    E_total = E_harm + E_perc + 1e-10

    harmonic_ratio = E_harm / E_total
    percussive_ratio = E_perc / E_total

    harm_perc_feats = np.vstack([harmonic_ratio, percussive_ratio]).T
    features.append(harm_perc_feats)
    names.extend(["harmonic_ratio", "percussive_ratio"])
    for _ in range(2):
        timbre_idx.append(current_idx)
        current_idx += 1

    # --- 3.5 Zero-crossing rate ---
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop_length)
    zcr = librosa.util.fix_length(zcr, size=n_frames, axis=1)
    features.append(zcr.T)
    names.append("zcr")
    timbre_idx.append(current_idx)
    current_idx += 1

    # ============================================================
    # 4. CONCATENA TUTTO + CLEAN
    # ============================================================
    feature_matrix = np.hstack(features)

    # Handle NaN/Inf
    feature_matrix = np.nan_to_num(
        feature_matrix, nan=0.0, posinf=0.0, neginf=0.0
    )
    
    return AudioFeatures(
        data=feature_matrix,
        names=names,
        frame_times=frame_times,
        harmonic_indices=harmonic_idx,
        rhythmic_indices=rhythmic_idx,
        timbre_indices=timbre_idx,
    )

# ============================================================
# NOVELTY-BASED SEGMENTATION (Foote Method + Adaptive Peaks)
# ============================================================

def compute_self_similarity_matrix(
    features: np.ndarray,
    metric: str = "cosine",
    bandwidth: Optional[int] = None,
) -> np.ndarray:
    """
    Compute Self-Similarity Matrix (SSM) using cosine similarity.
    Optionally apply bandwidth constraint for local structure.
    """
    # Normalize features
    norms = np.linalg.norm(features, axis=1, keepdims=True) + 1e-9
    features_norm = features / norms
    
    # Compute similarity
    S = np.dot(features_norm, features_norm.T)
    
    # Apply bandwidth constraint (focus on local structure)
    if bandwidth is not None:
        mask = np.abs(np.subtract.outer(np.arange(S.shape[0]), np.arange(S.shape[0]))) <= bandwidth
        S = S * mask
    
    return S


def checkerboard_kernel(L: int, gaussian_sigma: Optional[float] = None) -> np.ndarray:
    """
    Create checkerboard kernel for novelty detection (Foote, 2000).
    
    Args:
        L: Kernel size (should be odd)
        gaussian_sigma: Optional Gaussian smoothing
    
    Returns:
        Checkerboard kernel of shape (2*L+1, 2*L+1)
    """
    size = 2 * L + 1
    kernel = np.zeros((size, size))
    
    # Create checkerboard pattern
    kernel[:L, :L] = 1        # Top-left: positive
    kernel[:L, L+1:] = -1     # Top-right: negative
    kernel[L+1:, :L] = -1     # Bottom-left: negative
    kernel[L+1:, L+1:] = 1    # Bottom-right: positive
    
    # Apply Gaussian smoothing if requested
    if gaussian_sigma is not None:
        kernel = gaussian_filter(kernel, sigma=gaussian_sigma)
    
    # Normalize
    kernel = kernel / np.abs(kernel).sum()
    
    return kernel


def compute_novelty_curve(
    ssm: np.ndarray,
    kernel_size: int,
    gaussian_sigma: float = 1.0,
) -> np.ndarray:
    """
    Compute novelty curve from SSM using checkerboard kernel convolution.
    """
    kernel = checkerboard_kernel(kernel_size, gaussian_sigma)
    
    # Convolve kernel over SSM diagonal
    N = ssm.shape[0]
    novelty = np.zeros(N)
    
    for i in range(N):
        # Extract local region
        i_start = max(0, i - kernel_size)
        i_end = min(N, i + kernel_size + 1)
        j_start = max(0, i - kernel_size)
        j_end = min(N, i + kernel_size + 1)
        
        region = ssm[i_start:i_end, j_start:j_end]
        
        # Adjust kernel to match region size
        k_i = kernel_size - (i - i_start)
        k_j = kernel_size - (i - j_start)
        k_i_end = kernel_size + (i_end - i) + 1
        k_j_end = kernel_size + (j_end - i) + 1
        
        if k_i >= 0 and k_j >= 0:
            k = kernel[k_i:k_i_end, k_j:k_j_end]
            if k.shape == region.shape:
                novelty[i] = np.sum(k * region)
    
    return novelty


def adaptive_peak_picking(
    novelty: np.ndarray,
    frame_times: np.ndarray,
    min_duration_sec: float = 2.0,
    percentile_threshold: float = 75.0,
    median_filter_size: int = 9,
) -> np.ndarray:
    """
    Adaptive peak picking using local statistics (Nieto & Bello, 2016).
    
    - Uses median filter for adaptive thresholding
    - Percentile-based threshold eliminates need for fixed threshold
    - Minimum distance constraint ensures segments aren't too short
    """
    # Smooth novelty curve
    novelty_smooth = median_filter(novelty, size=median_filter_size)
    
    # Adaptive threshold: local median + percentile offset
    window_size = max(15, len(novelty) // 20)  # Adaptive window
    threshold = np.zeros_like(novelty_smooth)
    
    for i in range(len(novelty_smooth)):
        start = max(0, i - window_size // 2)
        end = min(len(novelty_smooth), i + window_size // 2)
        local_region = novelty_smooth[start:end]
        threshold[i] = np.percentile(local_region, percentile_threshold)
    
    # Find peaks above adaptive threshold
    peaks = []
    for i in range(1, len(novelty_smooth) - 1):
        if (novelty_smooth[i] > novelty_smooth[i-1] and 
            novelty_smooth[i] > novelty_smooth[i+1] and
            novelty_smooth[i] > threshold[i]):
            peaks.append(i)
    
    peaks = np.array(peaks)
    
    # Enforce minimum distance (duration) between peaks
    if len(peaks) > 0:
        filtered_peaks = [peaks[0]]
        for peak in peaks[1:]:
            time_diff = frame_times[peak] - frame_times[filtered_peaks[-1]]
            if time_diff >= min_duration_sec:
                filtered_peaks.append(peak)
        peaks = np.array(filtered_peaks)
    
    return peaks

def merge_boundaries_multiscale(
    boundaries_list: List[np.ndarray],
    merge_min_gap_sec: float,
    sr: int,
    hop_length: int
) -> np.ndarray:
    """
    Unisce boundary da più scale:
      - se due boundary sono più vicini di merge_min_gap_sec → tieni uno solo
      - ordina
      - rimuovi duplicati
    """
    # Unione grezza
    all_b = np.concatenate(boundaries_list)
    all_b = np.unique(all_b)

    # Converti a tempo per filtraggio
    times = librosa.frames_to_time(all_b, sr=sr, hop_length=hop_length)
    min_gap = merge_min_gap_sec

    # Ordina
    sorted_idx = np.argsort(times)
    times = times[sorted_idx]
    all_b = all_b[sorted_idx]

    # Filtra duplicati vicini
    final_b = [all_b[0]]
    for i in range(1, len(all_b)):
        if times[i] - times[i - 1] >= min_gap:
            final_b.append(all_b[i])

    return np.array(final_b, dtype=int)

def segment_audio_by_novelty_multiscale(
    features: AudioFeatures,
    genre_config: GenreConfig,
    sr: int,
    hop_length: int,
    kernels_sec: List[float] = None,
    merge_min_gap_sec: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Multi-scale novelty segmentation:
      1) Compute SSM
      2) Compute novelty curves at multiple kernel sizes
      3) Extract boundaries for each scale
      4) Merge boundaries intelligently (remove near-duplicates)
    """
    if kernels_sec is None:
        # Default: macro + micro scale
        kernels_sec = [
            genre_config.novelty_kernel_size_sec,      # macro (es. 4s per classical)
            max(1.5, genre_config.novelty_kernel_size_sec / 2.0),  # micro (~2s)
        ]

    # 1) SSM
    ssm = compute_self_similarity_matrix(features.data)
    n_frames = features.data.shape[0]

    all_boundaries = []
    all_novelties = []

    # 2–3) novelty per scala + boundaries
    for ks in kernels_sec:
        k_frames = int(ks * sr / hop_length / 2)
        k_frames = max(3, k_frames)

        novelty = compute_novelty_curve(ssm, k_frames)
        boundaries = adaptive_peak_picking(
            novelty,
            features.frame_times,
            min_duration_sec=genre_config.min_segment_duration_sec,
        )

        # include start/end
        boundaries = np.unique(np.concatenate([[0], boundaries, [n_frames - 1]]))

        all_boundaries.append(boundaries)
        all_novelties.append(novelty)

    # 4) MERGE boundaries multiscala
    merged = merge_boundaries_multiscale(
        all_boundaries,
        merge_min_gap_sec,
        sr,
        hop_length,
    )

    info = {
        "kernel_sizes": kernels_sec,
        "n_segments": len(merged) - 1,
        "n_scales": len(kernels_sec),
        "fallback": False,
    }

    # Usa novelty della scala principale come default
    return merged, all_novelties[0], info

def segment_audio_by_novelty(
    features: AudioFeatures,
    genre_config: GenreConfig,
    sr: int,
    hop_length: int,
    min_segments: int = 4,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Segment audio using novelty-based approach with genre-adaptive parameters.

    Genere-adattivo:
      - Classical: SSM su (harmonic + timbre), onset con peso basso,
                   min duration ≈ 4 beat (frase) se tempo disponibile.
      - Pop:       SSM su tutte le feature, onset con peso medio,
                   min duration ≈ 4 beat.
      - Techno:    SSM su (rhythmic + timbre), onset con peso alto,
                   min duration ≈ 8 beat.

    Se novelty/peak picking produce troppo pochi segmenti,
    aggiunge cut uniformi (non sostituisce quelli musicali).

    Ritorna:
        boundaries: indici di frame dei confini
        novelty: curva di novelty frame-wise (per plotting)
        info: metadati
    """
    import numpy as np
    import librosa

    X = features.data
    n_frames = X.shape[0]
    frame_times = features.frame_times

    # ------------------------------------------------------------
    # 0) Setup per-genere (soft rules, NON rigide)
    # ------------------------------------------------------------
    gname = genre_config.name.lower()

    if "classical" in gname:
        ssm_mode = "harmonic_timbre"
        beats_per_segment = 2.0      # ~una frase su 4 beat
        onset_weight = min(genre_config.onset_sensitivity, 0.3)
    elif "techno" in gname or "edm" in gname:
        ssm_mode = "rhythmic_timbre"
        beats_per_segment = 4.0      # ~8 beat per sezione
        onset_weight = max(genre_config.onset_sensitivity, 0.6)
    elif "pop" in gname or "rock" in gname:
        ssm_mode = "all"
        beats_per_segment = 2.0
        onset_weight = 0.5 if genre_config.onset_sensitivity == 0 else genre_config.onset_sensitivity
    else:
        # default ibrido
        ssm_mode = "all"
        beats_per_segment = 4.0
        onset_weight = genre_config.onset_sensitivity

    # forziamo onset_weight in [0,1]
    onset_weight = float(np.clip(onset_weight, 0.0, 1.0))

    # ------------------------------------------------------------
    # 1) SSM su feature scelte (per genere)
    # ------------------------------------------------------------
    harm_idx = np.array(features.harmonic_indices, dtype=int)
    timb_idx = np.array(features.timbre_indices, dtype=int)
    rhyt_idx = np.array(features.rhythmic_indices, dtype=int)

    if ssm_mode == "harmonic_timbre":
        ssm_indices = np.concatenate([harm_idx, timb_idx])
    elif ssm_mode == "rhythmic_timbre":
        ssm_indices = np.concatenate([rhyt_idx, timb_idx])
    else:  # "all"
        ssm_indices = np.arange(X.shape[1], dtype=int)

    ssm_feats = X[:, ssm_indices]
    ssm = compute_self_similarity_matrix(ssm_feats)

    # ------------------------------------------------------------
    # 2) Curva di novelty frame-wise
    # ------------------------------------------------------------
    kernel_size_frames = int(
        genre_config.novelty_kernel_size_sec * sr / hop_length / 2
    )
    kernel_size_frames = max(3, kernel_size_frames)

    novelty = compute_novelty_curve(ssm, kernel_size_frames)
    if np.max(novelty) > 0:
        novelty_norm = novelty / np.max(novelty)
    else:
        novelty_norm = novelty

    # ------------------------------------------------------------
    # 3) Integra onset_strength nella curva per i boundary (se serve)
    # ------------------------------------------------------------
    onset_norm = None
    if "onset_strength" in features.names:
        onset_idx = features.names.index("onset_strength")
        onset_strength = X[:, onset_idx]
        max_on = np.max(onset_strength)
        if max_on > 0:
            onset_norm = onset_strength / max_on
        else:
            onset_norm = onset_strength

    if onset_norm is not None and onset_weight > 0.0:
        boundary_curve = (1.0 - onset_weight) * novelty_norm + onset_weight * onset_norm
    else:
        boundary_curve = novelty_norm

    # ------------------------------------------------------------
    # 4) Empirical min duration from boundary curve (no beats_per_segment)
    # ------------------------------------------------------------
    boundary_curve = boundary_curve  # already computed above

    # find all candidate local maxima on boundary_curve
    cand_idx = []
    for i in range(1, len(boundary_curve) - 1):
        if boundary_curve[i] > boundary_curve[i - 1] and boundary_curve[i] > boundary_curve[i + 1]:
            cand_idx.append(i)
    cand_idx = np.array(cand_idx, dtype=int)

    # default fallback
    dynamic_min_duration_sec = genre_config.min_segment_duration_sec

    if len(cand_idx) > 1:
        times = frame_times[cand_idx]
        gaps = np.diff(times)

        # robust characteristic gap: median minus a bit (to not undersegment)
        gap_med = float(np.median(gaps))
        gap_q25 = float(np.percentile(gaps, 25))

        base_scale = max(0.3, min(gap_med, 2.0 * gap_q25))

        # clamp relative to kernel size to avoid extremes
        dynamic_min_duration_sec = float(
            np.clip(
                base_scale,
                0.3,
                max(0.3, genre_config.novelty_kernel_size_sec * 2.0),
            )
        )
    # if there are 0/1 candidates, we stay with genre_config.min_segment_duration_sec

    # ------------------------------------------------------------
    # 5) Peak picking adattivo
    # ------------------------------------------------------------
    boundaries = adaptive_peak_picking(
        boundary_curve,
        frame_times,
        min_duration_sec=dynamic_min_duration_sec,
    )

    # Always include start and end
    boundaries = np.unique(
        np.concatenate([[0], boundaries, [n_frames - 1]])
    )

    n_segments = len(boundaries) - 1

    info: Dict[str, Any] = {
        "kernel_size_frames": kernel_size_frames,
        "ssm_shape": ssm.shape,
        "fallback_uniform": False,
        "dynamic_min_duration_sec": dynamic_min_duration_sec,
        "ssm_mode": ssm_mode,
        "onset_weight_used": onset_weight,
        "n_segments_initial": n_segments,
    }

    # ------------------------------------------------------------
    # 6) Fallback morbido: se troppo pochi segmenti,
    #    aggiunge cut uniformi (NON sostituisce i confini musicali).
    # ------------------------------------------------------------
    if n_segments < min_segments:
        step_frames = int(dynamic_min_duration_sec * sr / hop_length)
        step_frames = max(1, min(step_frames, n_frames // 2))

        uniform_bounds = np.arange(0, n_frames, step_frames)
        if uniform_bounds[-1] != n_frames - 1:
            uniform_bounds = np.append(uniform_bounds, n_frames - 1)

        boundaries = np.unique(
            np.concatenate([boundaries, uniform_bounds])
        )
        n_segments = len(boundaries) - 1
        info["fallback_uniform"] = True

    info["n_segments"] = n_segments

    return boundaries, novelty, info


# ============================================================
# SEGMENT FEATURE AGGREGATION
# ============================================================

@dataclass
class SegmentFeatures:
    """Features aggregated over segments"""
    data: np.ndarray              # (n_segments, n_features)
    boundaries: np.ndarray        # Segment boundary frame indices
    durations_sec: np.ndarray     # Duration of each segment
    center_times_sec: np.ndarray  # Center time of each segment


def aggregate_segment_features(
    features: AudioFeatures,
    boundaries: np.ndarray,
    sr: int,
    hop_length: int,
) -> SegmentFeatures:
    """
    Aggrega le feature frame-level in feature a livello di segmento.

    Per ogni segmento, calcola:
    - mean per feature (stato medio)
    - std per feature (variabilità interna)
    - range per feature (max - min, ampiezza di variazione)

    In questo modo, features come:
    - spec_entropy, spec_flux
    - harmonic_ratio, percussive_ratio
    - f0_hz, f0_confidence
    contribuiscono con:
    - quanto sono alte in media,
    - quanto fluttuano,
    - quanto escursione hanno dentro al segmento.
    """
    import numpy as np

    # --- 1. Sanitizza boundaries (devono essere indici interi di frame) ---
    boundaries = np.asarray(boundaries)

    if np.issubdtype(boundaries.dtype, np.floating):
        boundaries = np.rint(boundaries).astype(int)
    else:
        boundaries = boundaries.astype(int)

    n_frames = features.data.shape[0]

    # Clip ai limiti validi
    boundaries = np.clip(boundaries, 0, n_frames - 1)

    # Ordina e rendi univoci
    boundaries = np.unique(boundaries)

    # Assicura che ci sia 0 e l'ultimo frame
    if boundaries[0] != 0:
        boundaries = np.insert(boundaries, 0, 0)
    if boundaries[-1] != n_frames - 1:
        boundaries = np.append(boundaries, n_frames - 1)

    # --- 2. Aggregazione per segmento ---
    n_segments = len(boundaries) - 1
    seg_features = []
    durations = []
    centers = []

    X = features.data  # (n_frames, n_features)

    for i in range(n_segments):
        start, end = boundaries[i], boundaries[i + 1]

        # attenzione: se due boundaries coincidono, segmento vuoto
        if end <= start:
            continue

        segment_data = X[start:end, :]  # (n_seg_frames, n_features)

        # Mean, std, range per ogni feature
        seg_mean = segment_data.mean(axis=0)
        seg_std = segment_data.std(axis=0)
        seg_range = segment_data.max(axis=0) - segment_data.min(axis=0)

        # concateniamo [mean, std, range] -> dimensione = 3 * n_features
        seg_feat = np.concatenate([seg_mean, seg_std, seg_range])
        seg_features.append(seg_feat)

        # durata e centro temporale del segmento (in secondi)
        duration = (end - start) * hop_length / sr
        center_time = features.frame_times[start] + duration / 2.0

        durations.append(duration)
        centers.append(center_time)

    seg_features = np.array(seg_features)
    durations = np.array(durations)
    centers = np.array(centers)

    return SegmentFeatures(
        data=seg_features,
        boundaries=boundaries,
        durations_sec=durations,
        center_times_sec=centers,
    )


# ============================================================
# GENRE-ADAPTIVE FEATURE WEIGHTING
# ============================================================

def apply_genre_weights(
    segment_features: SegmentFeatures,
    audio_features: AudioFeatures,
    genre_config: GenreConfig,
) -> np.ndarray:
    """
    Apply genre-specific weights to features AFTER standardization.

    Non assume più esplicitamente [mean, std] o [mean, std, range],
    ma pesa tutti i blocchi che derivano dalle feature originali:

        col i, i + n_original, i + 2*n_original, ...

    per tutte le feature armoniche / ritmiche / timbriche.
    """
    from sklearn.preprocessing import StandardScaler
    import numpy as np

    X = segment_features.data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_original = len(audio_features.names)
    n_seg_features = X.shape[1]

    X_weighted = X_scaled.copy()

    harm_set = set(audio_features.harmonic_indices)
    rytm_set = set(audio_features.rhythmic_indices)
    timb_set = set(audio_features.timbre_indices)

    for i in range(n_original):
        # Decidi il peso in base al tipo di feature originale i
        if i in harm_set:
            w = genre_config.harmonic_weight
        elif i in rytm_set:
            w = genre_config.rhythmic_weight
        elif i in timb_set:
            w = genre_config.timbre_weight
        else:
            w = 1.0

        if w == 1.0:
            continue

        # Applica il peso a tutte le "repliche" di quella feature
        # (mean, std, range, ...), qualunque sia il numero di blocchi.
        j = i
        while j < n_seg_features:
            X_weighted[:, j] *= w
            j += n_original

    return X_weighted

# ============================================================
# DP-GMM CLUSTERING + STICKY HMM SMOOTHING (NON-PARAMETRIC)
# ============================================================
def cluster_segments_variable_k_gmm_sticky(
    features: np.ndarray,
    genre_config: GenreConfig,
    random_state: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Clustering dei segmenti con GMM a K variabile + sticky HMM,
    SENZA usare min_states.

    Logica:
      - K_target ≈ 0.8 * n_segments
      - 2 <= K_target <= min(max_states_cfg, n_segments)

    Ritorna:
        states: etichette di stato (dopo sticky HMM, rimappate 0..K-1)
        info:   dict con info sul clustering (n_clusters, target_k, ecc.)
    """
    from sklearn.mixture import GaussianMixture

    X = np.asarray(features)
    n_segments = X.shape[0]

    # Caso banale: 0 o 1 segmenti
    if n_segments <= 1:
        states = np.zeros(n_segments, dtype=int)
        info = {
            "n_clusters": int(n_segments),
            "target_k": int(n_segments),
            "max_states": getattr(genre_config, "max_states", None),
            "kappa_base": None,
        }
        return states, info

    # --- 1) Determina K_target senza min_states ---
    max_states_cfg = getattr(genre_config, "max_states", None)

    if max_states_cfg is not None:
        k_max = min(max_states_cfg, n_segments)
    else:
        k_max = n_segments

    # aiming ~80% of segments as initial number of mixture components
    target_raw = int(round(0.8 * n_segments))
    # vincola tra [2, k_max]
    target_k = max(2, min(target_raw, k_max))

    # --- 2) GMM con K fisso = target_k ---
    gmm = GaussianMixture(
        n_components=target_k,
        covariance_type="diag",
        max_iter=500,
        random_state=random_state,
    )
    raw_labels = gmm.fit_predict(X)

    # --- 3) Sticky HMM per smoothing temporale ---
    gname = genre_config.name.lower()
    if "classical" in gname:
        kappa_base = 30.0
    elif "techno" in gname or "edm" in gname:
        kappa_base = 5.0
    else:
        kappa_base = 10.0

    smoothed = smooth_states_sticky_hmm(
        labels=raw_labels,
        event_feats=X,
        kappa_base=kappa_base,
    )

    # --- 4) Rimappa etichette a 0..K-1 ---
    unique_labels = np.unique(smoothed)
    label_map = {old: new for new, old in enumerate(unique_labels)}
    states = np.vectorize(label_map.get)(smoothed)

    info = {
        "n_clusters": int(len(unique_labels)),
        "target_k": int(target_k),
        "max_states": max_states_cfg,
        "kappa_base": kappa_base,
    }
    return states, info

def cluster_events_gmm_variable_k(
    event_feats: np.ndarray,
    min_states: int = 30,
    max_states: int = 128,
    random_state: int = 42,
) -> Tuple[np.ndarray, int]:
    ...
    n_segments = event_feats.shape[0]
    if n_segments == 0:
        return np.array([], dtype=int), 0

    effective_max = min(max_states, n_segments)

    # 🔴 NUOVA LOGICA PER IL MINIMO
    if n_segments >= min_states:
        lower = min_states
    else:
        # per brani corti, il minimo è solo "2" (o 3), non 30
        lower = 2

    # Heuristic: aim for ~0.8 * n_segments states
    target_raw = int(round(0.8 * n_segments))
    target_k = int(np.clip(target_raw, lower, effective_max))

    gmm = GaussianMixture(
        n_components=target_k,
        covariance_type="diag",
        max_iter=500,
        random_state=random_state,
    )
    labels = gmm.fit_predict(event_feats)
    return labels, target_k


def cluster_events_dp_gmm(
    event_feats: np.ndarray,
    dp_concentration: float,
    max_components: int,
    random_state: int = 42,
) -> np.ndarray:
    """
    Dirichlet Process Gaussian Mixture (via BayesianGaussianMixture).

    Handles edge cases:
    - 0 samples  -> empty labels
    - 1 sample   -> single cluster label [0]
    - n_samples >= 2 -> standard DP-GMM with n_components <= n_samples
    """
    event_feats = np.asarray(event_feats)
    n_samples = event_feats.shape[0]

    # No data
    if n_samples == 0:
        return np.array([], dtype=int)

    # Single segment: trivial 1-cluster assignment
    if n_samples == 1:
        return np.array([0], dtype=int)

    # For n_samples >= 2, cap components at n_samples
    n_components = min(max_components, n_samples)

    bgmm = BayesianGaussianMixture(
        n_components=n_components,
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
    """
    Simple sticky-HMM Viterbi smoothing over DP-GMM labels.
    """
    labels = np.asarray(labels, dtype=int)
    N = len(labels)
    if N == 0:
        return labels

    K = int(labels.max() + 1)

    # Transition matrix with stickiness
    T_counts = np.ones((K, K)) * 0.1
    for i in range(N - 1):
        T_counts[labels[i], labels[i + 1]] += 1.0
    for k in range(K):
        T_counts[k, k] += kappa_base  # Stickiness bias

    T = T_counts / T_counts.sum(axis=1, keepdims=True)
    logT = np.log(T + 1e-12)

    # Emissions (diagonal Gaussian per state)
    means = np.zeros((K, event_feats.shape[1]))
    variances = np.ones((K, event_feats.shape[1]))
    for k in range(K):
        idx = labels == k
        if np.any(idx):
            means[k] = event_feats[idx].mean(axis=0)
            variances[k] = event_feats[idx].var(axis=0) + 1e-3

    def log_emit(x):
        diff = x - means
        return -0.5 * np.sum(
            np.log(2 * np.pi * variances) + (diff ** 2) / variances,
            axis=1,
        )

    # Viterbi
    log_delta = np.zeros((N, K))
    psi = np.zeros((N, K), dtype=int)

    log_delta[0] = log_emit(event_feats[0])

    for t in range(1, N):
        emit = log_emit(event_feats[t])
        scores = log_delta[t - 1][:, None] + logT
        best_prev = np.argmax(scores, axis=0)
        psi[t] = best_prev
        log_delta[t] = scores[best_prev, np.arange(K)] + emit

    # Backtrack
    smoothed = np.zeros(N, dtype=int)
    smoothed[-1] = np.argmax(log_delta[-1])
    for t in range(N - 2, -1, -1):
        smoothed[t] = psi[t + 1, smoothed[t + 1]]

    return smoothed


def cluster_segments_dp_gmm_sticky(
    features: np.ndarray,
    genre_config: GenreConfig,
    dp_concentration: float = 0.1,
    max_components: int = 128,
    random_state: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Non-parametric clustering of segments:
    - Dirichlet Process GMM (BayesianGaussianMixture)
    - Sticky HMM smoothing
    - No fixed K, it emerges from the data.
    """
    X = np.asarray(features)
    n_segments = X.shape[0]

    if n_segments == 0:
        return np.array([], dtype=int), {
            "n_clusters": 0,
            "dp_concentration": dp_concentration,
            "max_components": 0,
            "kappa_base": None,
        }

    # 1) DP-GMM clustering (cap components at n_segments)
    max_components = min(max_components, n_segments)
    raw_labels = cluster_events_dp_gmm(
        event_feats=X,
        dp_concentration=dp_concentration,
        max_components=max_components,
        random_state=random_state,
    )

    # 2) Genre-dependent stickiness
    gname = genre_config.name.lower()
    if "classical" in gname:
        kappa_base = 40.0  # lower than 30 to avoid over-merging
    elif "techno" in gname or "edm" in gname:
        kappa_base = 5.0
    else:
        kappa_base = 10.0

    smoothed = smooth_states_sticky_hmm(
        labels=raw_labels,
        event_feats=X,
        kappa_base=kappa_base,
    )

    # 3) Remap labels to 0..K-1
    unique_labels = np.unique(smoothed)
    label_map = {old: new for new, old in enumerate(unique_labels)}
    states = np.vectorize(label_map.get)(smoothed)

    info = {
        "n_clusters": int(len(unique_labels)),
        "dp_concentration": float(dp_concentration),
        "max_components": int(max_components),
        "kappa_base": float(kappa_base),
    }
    return states, info


# ============================================================
# MAIN PIPELINE
# ============================================================

def analyze_music_track(
    audio_path: str,
    genre: MusicGenre = MusicGenre.GENERIC,
    sr: int = DEFAULT_SR,
    hop_length: int = DEFAULT_HOP_LENGTH,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Complete analysis pipeline for a music track.
    
    Args:
        audio_path: Path to audio file
        genre: Music genre for adaptive processing
        sr: Sample rate
        hop_length: STFT hop length
        verbose: Print progress information
    
    Returns:
        Dictionary containing:
        - states: Segment cluster labels
        - adjacency: Network adjacency matrix
        - network_stats: Complex network measures
        - segment_features: Segment-level features
        - audio_features: Frame-level features
        - novelty: Novelty curve
        - boundaries: Segment boundaries
        - genre_config: Applied configuration
    """
    if verbose:
        # If it's an Enum, show its value; if it's a string, show it directly
        genre_str_for_print = genre.value if isinstance(genre, MusicGenre) else str(genre)
        print(f"🎵 Analyzing: {audio_path}")
        print(f"📊 Genre: {genre_str_for_print}\n")

    # Normalize genre → string key for GENRE_CONFIGS
    if isinstance(genre, MusicGenre):
        genre_key = genre.value.lower()
    else:
        genre_key = str(genre).lower()

    # Fallback to "generic" if something weird is passed
    if genre_key not in GENRE_CONFIGS:
        genre_key = "generic"

    config = GENRE_CONFIGS[genre_key]
    
    # 1. Load audio
    if verbose:
        print("1️⃣  Loading and preprocessing audio...")
    y, sr = load_and_preprocess_audio(audio_path, sr=sr)
    duration_sec = len(y) / sr
    
    # 2. Extract features
    if verbose:
        print(f"2️⃣  Extracting transparent features...")
    audio_features = extract_transparent_features(y, sr, hop_length)
    if verbose:
        print(f"   → {len(audio_features.names)} features extracted")
        print(f"   → {audio_features.data.shape[0]} frames ({duration_sec:.1f}s)")
    
    # 3. Novelty-based segmentation
    if verbose:
        print(f"3️⃣  Segmenting via novelty detection (kernel={config.novelty_kernel_size_sec}s)...")
    boundaries, novelty, seg_info = segment_audio_by_novelty(
        audio_features, config, sr, hop_length
    )
    if verbose:
        print(f"   → {seg_info['n_segments']} segments detected")
    
    # 4. Aggregate segment features
    if verbose:
        print(f"4️⃣  Aggregating segment features...")
    segment_features = aggregate_segment_features(
        audio_features, boundaries, sr, hop_length
    )
    
    # 5. Apply genre-adaptive weighting
    if verbose:
        print(f"5️⃣  Applying genre weights (H={config.harmonic_weight}, R={config.rhythmic_weight}, T={config.timbre_weight})...")
    weighted_features = apply_genre_weights(
        segment_features, audio_features, config
    )
    
    # 6. Clustering (DP-GMM + sticky HMM)
    if verbose:
        print("6️⃣  Clustering (DP-GMM, sticky HMM)...")

    states, cluster_info = cluster_segments_dp_gmm_sticky(
        weighted_features,
        config,
        dp_concentration=1.0,    # or whatever you're using
        max_components=256,
    )

    if verbose:
        print(
            f"   → {cluster_info['n_clusters']} clusters discovered "
            f"(dp_concentration={cluster_info.get('dp_concentration')}, "
            f"max_components={cluster_info.get('max_components')}, "
            f"kappa={cluster_info.get('kappa_base')})"
        )
        
    # 7. Build transition network
    if verbose:
        print(f"7️⃣  Building hybrid transition network...")
    adjacency, net_stats = build_transition_network(states, weighted_features)
    if verbose:
        print(f"   → {net_stats['n_nodes']} nodes, {net_stats['n_edges']} edges")
        print(f"   → Density: {net_stats['density']:.3f}, Clustering: {net_stats['clustering_coefficient']:.3f}")
    
    if verbose:
        print(f"\n✅ Analysis complete!")
    
    return {
        "states": states,
        "adjacency": adjacency,
        "network_stats": net_stats,
        "segment_features": segment_features,
        "audio_features": audio_features,
        "novelty": novelty,
        "boundaries": boundaries,
        "genre_config": config,
        "cluster_info": cluster_info,
        "segmentation_info": seg_info,
        "duration_sec": duration_sec,
    }


# ============================================================
# CLI INTERFACE
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Non-parametric music analysis for complex systems research"
    )
    parser.add_argument("audio_path", help="Path to audio file")
    parser.add_argument(
        "--genre",
        choices=[g.value for g in MusicGenre],
        default="generic",
        help="Music genre for adaptive processing"
    )
    parser.add_argument("--sr", type=int, default=DEFAULT_SR, help="Sample rate")
    parser.add_argument("--output", "-o", help="Save results to JSON file")
    
    args = parser.parse_args()
    
    genre = MusicGenre(args.genre)
    
    results = analyze_music_track(
        args.audio_path,
        genre=genre,
        sr=args.sr,
        verbose=True,
    )
    
    # Print summary
    print("\n" + "="*60)
    print("ANALYSIS SUMMARY")
    print("="*60)
    print(f"Duration: {results['duration_sec']:.1f}s")
    print(f"Segments: {len(results['states'])}")
    print(f"States/Clusters: {results['network_stats']['n_nodes']}")
    print(f"Network Edges: {results['network_stats']['n_edges']}")
    print(f"Clustering Coefficient: {results['network_stats']['clustering_coefficient']:.4f}")
    print(f"Avg Degree: {results['network_stats']['degree_mean']:.2f} ± {results['network_stats']['degree_std']:.2f}")
    
    if args.output:
        import json
        # Convert numpy arrays to lists for JSON serialization
        output_data = {
            "states": results["states"].tolist(),
            "adjacency": results["adjacency"].tolist(),
            "network_stats": results["network_stats"],
            "duration_sec": results["duration_sec"],
        }
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\n💾 Results saved to: {args.output}")


if __name__ == "__main__":
    main()