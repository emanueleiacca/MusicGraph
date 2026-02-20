import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.feature
import networkx as nx
from scipy.signal import butter, filtfilt 
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass, field
from typing import Dict, Any, Tuple, List, Optional
import warnings
from matplotlib import cm, colors
from sklearn.decomposition import PCA
from sklearn.decomposition import FactorAnalysis

warnings.filterwarnings('ignore')

# ============================================
# Step 1: # PREPROCESSING AUDIO (pulizia minima)
# ============================================

# Configurazioni globali per frame
SR = 22050
HOP_LENGTH = 512
N_FFT = 2048
N_BINS_CQT = 84  # 7 ottave

# Configurazioni per pulizia audio
HPF_CUTOFF_HZ = 25.0     # taglio passa-alto per togliere rumble
HPF_ORDER = 2            # ordine filtro passa-alto (dolce)
PEAK_NORM_TARGET = 0.99  # target per normalizzazione di picco

def highpass_filter(
    y: np.ndarray,
    sr: int,
    lowcut: float = HPF_CUTOFF_HZ,
    order: int = HPF_ORDER,
) -> np.ndarray:
    """
    Filtro passa-alto 'gentile' per rimuovere rumble/DC senza alterare la banda musicale.

    - Accetta:
        - mono:  np.ndarray shape (n_samples,)
        - stereo: np.ndarray shape (n_channels, n_samples)
    - lowcut: frequenza di taglio in Hz (tipicamente 20–30 Hz per techno).
    """
    if y.size == 0:
        return y

    nyq = 0.5 * sr
    # Normalizza e clamp per evitare problemi numerici
    norm_cut = max(lowcut / nyq, 1e-4)
    if norm_cut >= 0.999:
        # in casi patologici: non filtra
        return y

    b, a = butter(order, norm_cut, btype="high", analog=False)

    # Mono
    if y.ndim == 1:
        return filtfilt(b, a, y)

    # Stereo: (n_channels, n_samples)
    if y.ndim == 2:
        y_filt = np.empty_like(y)
        for ch in range(y.shape[0]):
            y_filt[ch] = filtfilt(b, a, y[ch])
        return y_filt

    # Formato non supportato
    raise ValueError(
        f"highpass_filter: atteso array 1D (mono) o 2D (n_channels, n_samples), trovato ndim={y.ndim}"
    )

def normalize_peak(
    y: np.ndarray,
    peak_target: float = PEAK_NORM_TARGET,
) -> np.ndarray:
    """
    Normalizza il segnale in modo che il valore assoluto massimo sia peak_target.

    - Non introduce clipping: scala semplicemente il segnale.
    - Funziona per mono (1D) e stereo (2D: n_channels, n_samples).
    """
    if y.size == 0:
        return y

    peak = np.max(np.abs(y))

    # Se il segnale è tutto zero o non numerico, non fare niente
    if not np.isfinite(peak) or peak == 0.0:
        return y

    scale = peak_target / peak
    return y * scale

def load_and_clean_audio(
    audio_path: str,
    sr: int = SR,
    mono: bool = True,
    apply_highpass: bool = True,
    highpass_cutoff: float = HPF_CUTOFF_HZ,
    highpass_order: int = HPF_ORDER,
    peak_target: float = PEAK_NORM_TARGET,
) -> Tuple[np.ndarray, int]:
    """
    Step 1: carica il file audio e applica una pulizia MINIMA pensata
    per l'analisi di sistemi complessi (non per mastering).

    Operazioni:
      1. Caricamento con sample rate fissato (sr) e mono opzionale.
      2. Rimozione dell'offset DC.
      3. (Opzionale) filtro passa-alto gentile per togliere rumore < ~25–30 Hz.
      4. Normalizzazione di picco a 'peak_target'.

    Args:
        audio_path: path al file audio (wav, flac, ecc.).
        sr:        sample rate di destinazione (coerente con il resto della pipeline).
        mono:      se True, mixa in mono (consigliato per l'analisi).
        apply_highpass: applica o meno il filtro passa-alto.
        highpass_cutoff: taglio del passa-alto in Hz.
        highpass_order: ordine del filtro passa-alto.
        peak_target: picco massimo dopo normalizzazione (es. 0.99).

    Returns:
        y:  np.ndarray audio pulito.
        sr: sample rate effettivo usato.
    """
    # 1) Caricamento (librosa si occupa del resampling)
    y, sr = librosa.load(audio_path, sr=sr, mono=mono)

    if y.size == 0:
        # File vuoto o non valido: lo ritorniamo così com'è
        return y, sr

    # 2) Rimozione offset DC
    if y.ndim == 1:
        # mono
        y = y - float(np.mean(y))
    else:
        # stereo (n_channels, n_samples): rimuovi DC per canale
        mean_per_ch = np.mean(y, axis=-1, keepdims=True)
        y = y - mean_per_ch

    # 3) High-pass gentile per togliere rumble
    if apply_highpass:
        y = highpass_filter(y, sr, lowcut=highpass_cutoff, order=highpass_order)

    # 4) Normalizzazione di picco
    y = normalize_peak(y, peak_target=peak_target)

    return y, sr

# ============================================
# Step 2: # frame-level feature extraction
# ============================================

EPS = 1e-8  # piccola costante per evitare divisioni per zero

EPS = 1e-8  # piccola costante per evitare divisioni per zero


def extract_frame_features(
    y: np.ndarray,
    sr: int,
    hop_length: int = 512,
    n_fft: int = 2048,
    n_bins_cqt: int = 84,
    n_mfcc: int = 13,
) -> Tuple[np.ndarray, List[str]]:
    """
    Step 2: estrazione di feature frame-level per analisi di sistemi complessi.

    Costruisce una traiettoria di feature ricca combinando:
      - componente armonica/percussiva (HPSS)
      - HPCP (chroma da CQT)
      - MFCC + delta + delta-delta
      - envelope percussivo (onset strength)
      - shape spettrali (centroid, bandwidth, rolloff)
      - tempogram (prime bande ritmiche)
      - centroide su CQT (texture armonica)

    Tutte le feature sono poi normalizzate frame-wise tramite StandardScaler.

    Args:
        y:           segnale audio mono, già pulito (step 1).
        sr:          sample rate del segnale.
        hop_length:  hop in campioni per STFT/CQT/onset/tempogram.
        n_fft:       dimensione FFT per STFT.
        n_bins_cqt:  numero di bin per CQT (es. 84 = 7 ottave da 12 semitoni).
        n_mfcc:      numero di coefficienti MFCC di base.

    Returns:
        frame_feats:   matrice (n_frames, n_features) normalizzata.
        feature_names: lista di nomi delle feature (len = n_features).
    """
    # ---------- protezione su input vuoto ----------
    if y.size == 0:
        return np.empty((0, 0), dtype=float), []

    # ---------- 1) HPSS sul segnale ----------
    # y_h: componente armonica, y_p: percussiva
    y_h, y_p = librosa.effects.hpss(y)

    # ---------- 2) STFT e CQT ----------
    S_h = np.abs(librosa.stft(y_h, n_fft=n_fft, hop_length=hop_length))
    S_p = np.abs(librosa.stft(y_p, n_fft=n_fft, hop_length=hop_length))

    # CQT globale per invarianza di pitch
    C = np.abs(
        librosa.cqt(
            y,
            sr=sr,
            hop_length=hop_length,
            n_bins=n_bins_cqt,
        )
    )

    # ---------- 3) HPCP (chroma da CQT) ----------
    hpcp = librosa.feature.chroma_cqt(C=C, sr=sr, n_chroma=12)
    # normalizza L2 per frame
    hpcp = hpcp / (np.linalg.norm(hpcp, axis=0, keepdims=True) + EPS)  # (12, T)

    # ---------- 4) MFCC + delta + delta-delta ----------
    S_db = librosa.power_to_db(S_h**2 + EPS)
    mfcc = librosa.feature.mfcc(S=S_db, sr=sr, n_mfcc=n_mfcc)               # (n_mfcc, T)
    mfcc_delta = librosa.feature.delta(mfcc, order=1)                       # (n_mfcc, T)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)                      # (n_mfcc, T)

    # ---------- 5) Onset envelope (percussivo) ----------
    onset_env = librosa.onset.onset_strength(y=y_p, sr=sr, hop_length=hop_length)
    onset_env = onset_env[None, :]                                          # (1, T)

    # ---------- 6) Spectral shape ----------
    spec_cent = librosa.feature.spectral_centroid(S=S_h, sr=sr)             # (1, T)
    spec_bw = librosa.feature.spectral_bandwidth(S=S_h, sr=sr)              # (1, T)
    spec_rolloff = librosa.feature.spectral_rolloff(S=S_h, sr=sr)           # (1, T)

    # ---------- 7) Tempogram ----------
    oenv = onset_env.squeeze()
    tempogram = librosa.feature.tempogram(
        onset_envelope=oenv,
        sr=sr,
        hop_length=hop_length,
        win_length=384,
    )                                                                       # (n_tempo, T)
    # Prendi alcune bande ritmiche (es. prime 8)
    tempo_bands = tempogram[:8, :]                                          # (8, T)

    # ---------- 8) CQT spectral centroid (texture armonica) ----------
    # centroide in "bin CQT" (non Hz): pesata sull'energia della CQT
    cqt_bins = np.arange(C.shape[0])[:, None]                               # (n_bins, 1)
    cqt_cent = np.sum(C * cqt_bins, axis=0, keepdims=True)                  # (1, T)
    cqt_cent = cqt_cent / (np.sum(C, axis=0, keepdims=True) + EPS)         # (1, T)

    # ---------- 9) Stack delle feature con pesi ----------
    # Qui i pesi servono solo a bilanciare scale relative
    feats = np.vstack(
        [
            0.35 * hpcp,          # 12
            0.25 * mfcc,          # n_mfcc
            0.15 * mfcc_delta,    # n_mfcc
            0.10 * mfcc_delta2,   # n_mfcc
            0.20 * onset_env,     # 1
            0.10 * spec_cent,     # 1
            0.10 * spec_bw,       # 1
            0.10 * spec_rolloff,  # 1
            0.30 * tempo_bands,   # 8
            0.15 * cqt_cent,      # 1
        ]
    ).T  # shape finale: (T, F)

    # ---------- 10) Normalizzazione robusta ----------
    scaler = StandardScaler()
    feats_norm = scaler.fit_transform(feats)

    # ---------- 11) Nomi delle feature ----------
    n_frames = feats_norm.shape[0]
    F = feats_norm.shape[1]

    feature_names: List[str] = []

    # HPCP (12)
    for i in range(12):
        feature_names.append(f"hpcp_{i}")

    # MFCC e derivate
    for i in range(n_mfcc):
        feature_names.append(f"mfcc_{i+1}")
    for i in range(n_mfcc):
        feature_names.append(f"mfcc_delta_{i+1}")
    for i in range(n_mfcc):
        feature_names.append(f"mfcc_delta2_{i+1}")

    # Onset envelope
    feature_names.append("onset_env")

    # Spectral shape
    feature_names.append("spec_centroid")
    feature_names.append("spec_bandwidth")
    feature_names.append("spec_rolloff")

    # Tempogram bands
    for i in range(tempo_bands.shape[0]):
        feature_names.append(f"tempogram_band_{i}")

    # CQT centroid
    feature_names.append("cqt_centroid")

    # Sanity check: lunghezza liste
    if len(feature_names) != F:
        raise RuntimeError(
            f"extract_frame_features: numero feature_names ({len(feature_names)}) "
            f"≠ numero colonne features ({F})"
        )

    return feats_norm, feature_names

# ============================================
# Step 3: # event detection / aggregation: beat vs onset
# ============================================

def _build_event_segments(
    event_frames: np.ndarray,
    n_frames: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Costruisce segmenti [start, end) in unità di frame a partire da una lista
    di frame-evento (beat o onset).

    Args:
        event_frames:
            Array 1D di indici di frame dove cade un evento (es. beat, onset).
        n_frames:
            Numero totale di frame delle feature (frame_feats.shape[0]).

    Returns:
        start_frames:
            Array 1D con i frame di inizio di ciascun segmento.
        end_frames:
            Array 1D con i frame di fine (non incluso) di ciascun segmento.

    Nota:
        - I segmenti coprono l'intero range [0, n_frames).
        - Se event_frames è vuoto, viene creato un unico segmento [0, n_frames).
    """
    if n_frames <= 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    # pulizia e ordinamento
    event_frames = np.asarray(event_frames, dtype=int)
    event_frames = event_frames[(event_frames >= 0) & (event_frames < n_frames)]
    event_frames = np.unique(event_frames)

    # caso nessun evento: un segmento unico
    if event_frames.size == 0:
        return np.array([0], dtype=int), np.array([n_frames], dtype=int)

    # assicurati che copriamo dall'inizio
    if event_frames[0] != 0:
        event_frames = np.concatenate([[0], event_frames])

    # costruiamo le coppie [start, end)
    start_frames = event_frames
    end_frames = np.empty_like(start_frames)

    # tutti tranne l'ultimo finiscono al frame successivo
    end_frames[:-1] = event_frames[1:]
    # l'ultimo segmento arriva fino all'ultimo frame disponibile
    end_frames[-1] = n_frames

    # rimuovi eventuali segmenti di lunghezza zero
    mask = end_frames > start_frames
    start_frames = start_frames[mask]
    end_frames = end_frames[mask]

    return start_frames, end_frames

def _aggregate_event_features(
    frame_feats: np.ndarray,
    start_frames: np.ndarray,
    end_frames: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggrega le feature frame-level su segmenti [start, end).

    Per ogni segmento fa una media sui frame corrispondenti.

    Args:
        frame_feats:
            Matrice (n_frames, n_features) di feature frame-level.
        start_frames:
            Array 1D con gli indici di frame di inizio segmento.
        end_frames:
            Array 1D con gli indici di frame di fine segmento (non incluso).

    Returns:
        event_feats:
            Matrice (n_events, n_features) con la media delle feature
            su ciascun segmento.
        event_idx:
            Array 1D (n_events,) con i frame di inizio di ciascun evento.
        durations:
            Array 1D (n_events,) con la durata in frame di ciascun evento.
    """
    n_frames, n_features = frame_feats.shape

    start_frames = np.asarray(start_frames, dtype=int)
    end_frames = np.asarray(end_frames, dtype=int)

    if start_frames.size == 0:
        return (
            np.empty((0, n_features), dtype=float),
            np.empty((0,), dtype=int),
            np.empty((0,), dtype=int),
        )

    event_feats_list = []
    durations = []

    for s, e in zip(start_frames, end_frames):
        s_clamped = int(max(0, min(s, n_frames)))
        e_clamped = int(max(0, min(e, n_frames)))

        if e_clamped <= s_clamped:
            continue

        seg = frame_feats[s_clamped:e_clamped]
        event_feats_list.append(seg.mean(axis=0))
        durations.append(e_clamped - s_clamped)

    if len(event_feats_list) == 0:
        return (
            np.empty((0, n_features), dtype=float),
            np.empty((0,), dtype=int),
            np.empty((0,), dtype=int),
        )

    event_feats = np.vstack(event_feats_list)
    event_idx = start_frames[: event_feats.shape[0]]
    durations = np.asarray(durations, dtype=int)

    return event_feats, event_idx, durations

def detect_events(
    y: np.ndarray,
    frame_feats: np.ndarray,
    sr: int,
    hop_length: int,
    mode: str = "onset",
    min_events: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Step 3: rilevamento eventi + aggregazione delle feature frame-level.

    A seconda di `mode`, usa:
      - "onset": onset percussivi con backtracking
      - "beat":  beat tracking globale

    Poi:
      - costruisce segmenti [start, end) in frame,
      - aggrega le feature per segmento (media),
      - restituisce feature evento-level + info temporali.

    Args:
        y:
            Segnale audio mono (stesso usato per le frame-features).
        frame_feats:
            Matrice (n_frames, n_features) di feature frame-level.
        sr:
            Sample rate del segnale.
        hop_length:
            Hop in campioni usato per estrarre le feature (e per gli eventi).
        mode:
            "onset" (default) o "beat".
        min_events:
            Numero minimo di eventi per accettare il rilevamento onset; se
            gli onset sono meno di così, si fa fallback ai beat.

    Returns:
        event_feats:
            Matrice (n_events, n_features) con feature aggregate per evento.
        event_idx:
            Array 1D (n_events,) con gli indici di frame di inizio di ciascun evento.
        durations:
            Array 1D (n_events,) con la durata in frame di ciascun evento.
    """
    n_frames = frame_feats.shape[0]

    if n_frames == 0:
        return (
            np.empty((0, frame_feats.shape[1]), dtype=float),
            np.empty((0,), dtype=int),
            np.empty((0,), dtype=int),
        )

    # --------- 1) Rilevamento eventi grezzi (frame) ---------
    if mode == "onset":
        onset_frames = librosa.onset.onset_detect(
            y=y,
            sr=sr,
            hop_length=hop_length,
            backtrack=True,
        )
        onset_frames = np.asarray(onset_frames, dtype=int)

        # fallback a beat se troppo pochi onset
        if onset_frames.size < min_events:
            # Beat tracking come backup
            tempo, beat_frames = librosa.beat.beat_track(
                y=y,
                sr=sr,
                hop_length=hop_length,
                trim=False,
            )
            event_frames = beat_frames
        else:
            event_frames = onset_frames

    elif mode == "beat":
        tempo, beat_frames = librosa.beat.beat_track(
            y=y,
            sr=sr,
            hop_length=hop_length,
            trim=False,
        )
        event_frames = beat_frames

    else:
        raise ValueError(f"detect_events: mode sconosciuto '{mode}', usa 'onset' o 'beat'.")

    # --------- 2) Costruzione segmenti [start, end) ---------
    start_frames, end_frames = _build_event_segments(event_frames, n_frames=n_frames)

    # --------- 3) Aggregazione feature per evento ---------
    event_feats, event_idx, durations = _aggregate_event_features(
        frame_feats=frame_feats,
        start_frames=start_frames,
        end_frames=end_frames,
    )

    return event_feats, event_idx, durations