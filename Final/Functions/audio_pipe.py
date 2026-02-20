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

# ============================================
# Step 4: # Clustering DP-GMM
# ============================================

def cluster_events_dp_gmm(
    event_feats: np.ndarray,
    dp_concentration: float = 10.0,
    max_components: int = 50,
    rare_min_count: int = 3,
    rare_merge_dist: float = 5.0,
    random_state: int = 42,
) -> Tuple[np.ndarray, BayesianGaussianMixture]:
    """
    Step 4a: clustering non parametrico sugli eventi tramite BayesianGaussianMixture
    (Dirichlet Process-like).

    - Fit di un DP-GMM con `max_components` componenti possibili.
    - Rimozione / merge dei cluster troppo piccoli (rare_min_count):
      i cluster rari vengono fusi con il cluster più vicino (in spazio delle mean),
      solo se la distanza è <= rare_merge_dist; altrimenti restano separati.
    - Le etichette finali vengono ricompattate in [0, K-1].

    Args:
        event_feats:
            Matrice (n_events, n_features) di feature evento-level.
        dp_concentration:
            Peso della concentrazione Dirichlet process (più alto = più cluster attivi).
        max_components:
            Numero massimo di componenti del mixture model.
        rare_min_count:
            Soglia minima di punti per considerare un cluster "non raro".
        rare_merge_dist:
            Distanza massima (Euclidea) per fondere un cluster raro con il
            cluster non-raro più vicino.
        random_state:
            Seed per riproducibilità.

    Returns:
        labels:
            Array 1D (n_events,) con le etichette di cluster finali (0..K-1).
        bgmm:
            Oggetto BayesianGaussianMixture addestrato.
    """
    X = np.asarray(event_feats, dtype=float)
    n_events, n_features = X.shape

    if n_events == 0:
        return np.empty((0,), dtype=int), None  # type: ignore

    # --------- 1) Fit del DP-GMM ----------
    bgmm = BayesianGaussianMixture(
        n_components=max_components,
        covariance_type="full",
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=dp_concentration,
        max_iter=1000,
        n_init=1,
        random_state=random_state,
    )
    raw_labels = bgmm.fit_predict(X)

    # Conteggi per componente del modello (NON ancora ricompattati)
    unique, counts = np.unique(raw_labels, return_counts=True)
    comp_counts = dict(zip(unique.tolist(), counts.tolist()))

    # Mean per componente (direttamente dal modello)
    comp_means = bgmm.means_  # shape (max_components, n_features)

    # --------- 2) Identifica cluster attivi e rari ----------
    active_comps = sorted(comp_counts.keys())
    active_counts = np.array([comp_counts[c] for c in active_comps], dtype=int)

    # cluster non-rari (major) e rari
    major_mask = active_counts >= rare_min_count
    major_comps = [c for c, is_major in zip(active_comps, major_mask) if is_major]
    rare_comps = [c for c, is_major in zip(active_comps, major_mask) if not is_major]

    labels_merged = raw_labels.copy()

    # --------- 3) Merge dei cluster rari con i più vicini (se possibile) ----------
    if len(major_comps) > 0 and len(rare_comps) > 0:
        major_means = np.stack([comp_means[c] for c in major_comps], axis=0)

        for rc in rare_comps:
            mean_r = comp_means[rc]
            # distanza da tutti i cluster major
            dists = np.linalg.norm(major_means - mean_r[None, :], axis=1)
            j = int(np.argmin(dists))
            closest_major = major_comps[j]
            min_dist = float(dists[j])

            # se abbastanza vicino, fondi
            if min_dist <= rare_merge_dist:
                labels_merged[labels_merged == rc] = closest_major
            # altrimenti lo lasciamo come cluster separato

    # --------- 4) Ricompatta le etichette in [0, K-1] ----------
    final_unique = np.sort(np.unique(labels_merged))
    comp_to_new = {c: i for i, c in enumerate(final_unique)}

    final_labels = np.array([comp_to_new[c] for c in labels_merged], dtype=int)

    return final_labels, bgmm

def smooth_states_sticky_hmm(
    labels: np.ndarray,
    event_feats: np.ndarray,
    kappa_base: float = 5.0,
    alpha: float = 1.0,
    adaptive_kappa: bool = True,
) -> np.ndarray:
    """
    Step 4b: smoothing della sequenza di etichette tramite uno sticky-HMM.

    - Gli stati nascosti sono gli stessi cluster del DP-GMM (labels uniche).
    - Le emissioni sono gaussiane diagonali sulle feature evento-level,
      stimate per ogni stato.
    - La matrice di transizione ha una bias sui self-transition (stickyness),
      controllata da kappa_base.
    - Se adaptive_kappa=True, la stickyness per stato dipende dalla
      "coerenza" del cluster (varianza media più bassa ⇒ stato più stabile).

    Args:
        labels:
            Array 1D (n_events,) con le etichette di cluster grezze (0..K-1).
        event_feats:
            Matrice (n_events, n_features) di feature evento-level.
        kappa_base:
            Intesità di base del bias sulle self-transition.
        alpha:
            Parametro di smoothing per la parte non-diagonale della matrice
            di transizione (Dirichlet prior).
        adaptive_kappa:
            Se True, kappa per stato viene scalata in base alla coerenza
            del cluster (1 / varianza media).

    Returns:
        states:
            Array 1D (n_events,) con la sequenza di stati smussata.
    """
    X = np.asarray(event_feats, dtype=float)
    labels = np.asarray(labels, dtype=int)

    n_events = X.shape[0]
    if n_events == 0:
        return np.empty((0,), dtype=int)

    # --------- 1) Ricompatta labels in [0, K-1] ----------
    unique = np.sort(np.unique(labels))
    label_to_state = {old: i for i, old in enumerate(unique)}
    states_init = np.array([label_to_state[l] for l in labels], dtype=int)

    K = len(unique)
    D = X.shape[1]
    EPS = 1e-8

    # --------- 2) Stima parametri delle gaussiane per ogni stato ----------
    means = np.zeros((K, D), dtype=float)
    vars_diag = np.zeros((K, D), dtype=float)

    for k in range(K):
        idx = np.where(states_init == k)[0]
        if idx.size == 0:
            # fallback: mean=0, var=1 per stati vuoti (non dovrebbero capitare)
            means[k] = 0.0
            vars_diag[k] = 1.0
        else:
            Xk = X[idx]
            means[k] = Xk.mean(axis=0)
            vars_diag[k] = Xk.var(axis=0) + 1e-6  # varianza minima

    # --------- 3) Coerenza e kappa adattivi ----------
    if adaptive_kappa:
        # coerenza = 1 / varianza media
        mean_var_per_state = vars_diag.mean(axis=1)  # (K,)
        coherence = 1.0 / (mean_var_per_state + EPS)
        # normalizza coerenza a media 1
        coherence /= (coherence.mean() + EPS)
        kappa = kappa_base * coherence
    else:
        kappa = np.full(K, kappa_base, dtype=float)

    # --------- 4) Matrice di transizione con sticky bias ----------
    trans_weights = np.full((K, K), alpha, dtype=float)
    for k in range(K):
        trans_weights[k, k] += kappa[k]
    A = trans_weights / (trans_weights.sum(axis=1, keepdims=True) + EPS)
    logA = np.log(A + EPS)

    # --------- 5) Distribuzione iniziale ----------
    counts = np.bincount(states_init, minlength=K).astype(float)
    pi = (counts + 1.0) / (counts.sum() + K)  # smoothing
    log_pi = np.log(pi + EPS)

    # --------- 6) Log-emission (gaussiane diagonali) ----------
    # log N(x | mu, var) = -0.5 * [ sum log(2π var) + sum (x-mu)^2 / var ]
    const_terms = 0.5 * np.sum(np.log(2.0 * np.pi * vars_diag), axis=1)  # (K,)

    # Prealloc
    log_emiss = np.empty((n_events, K), dtype=float)

    for t in range(n_events):
        x = X[t]
        diff2 = (x[None, :] - means) ** 2  # (K, D)
        quad = 0.5 * np.sum(diff2 / vars_diag, axis=1)  # (K,)
        log_emiss[t] = -(const_terms + quad)

    # --------- 7) Viterbi ----------
    delta = np.empty((n_events, K), dtype=float)
    psi = np.zeros((n_events, K), dtype=int)

    # t=0
    delta[0] = log_pi + log_emiss[0]

    # t>0
    for t in range(1, n_events):
        # per ogni stato j, scegli stato i precedente che massimizza
        # delta[t-1, i] + logA[i, j]
        prev = delta[t - 1][:, None] + logA  # shape (K, K)
        psi[t] = np.argmax(prev, axis=0)
        delta[t] = prev[psi[t], np.arange(K)] + log_emiss[t]

    # backtracking
    states = np.empty(n_events, dtype=int)
    states[-1] = int(np.argmax(delta[-1]))
    for t in range(n_events - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]

    return states

def prune_states_by_fraction(
    states: np.ndarray,
    min_fraction: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mantiene solo gli stati che occupano almeno `min_fraction` del tempo.
    Gli stati rari vengono mappati allo stato più frequente.

    Args:
        states: array (T,) con la sequenza di stati (0..K-1).
        min_fraction: soglia minima di occupazione (es. 0.01 = 1% degli eventi).

    Returns:
        states_pruned: nuova sequenza T, con meno stati (ricompattati).
        kept_states:   array degli stati originari che sono stati mantenuti.
    """
    states = np.asarray(states, dtype=int)
    T = states.size
    if T == 0:
        return states, np.array([], dtype=int)

    unique, counts = np.unique(states, return_counts=True)
    freqs = counts / float(T)

    # stati da tenere
    kept = unique[freqs >= min_fraction]
    # stati rari
    dropped = unique[freqs < min_fraction]

    if kept.size == 0:
        # fallback: se la soglia è troppo alta, tieni tutto
        return states, unique

    # stato di fallback: il più frequente tra quelli tenuti
    main_state = int(kept[np.argmax(freqs[freqs >= min_fraction])])

    states_new = states.copy()
    for d in dropped:
        states_new[states_new == d] = main_state

    # ricompatta etichette
    final_unique = np.sort(np.unique(states_new))
    mapping = {old: i for i, old in enumerate(final_unique)}
    states_compact = np.array([mapping[s] for s in states_new], dtype=int)

    return states_compact, final_unique


def infer_states_fa(
    event_feats: np.ndarray,
    n_factors: int = 16,
    dp_concentration: float = 10.0,
    max_components: int = 128,
    rare_min_count: int = 3,
    rare_merge_dist: float = 5.0,
    sticky_kappa: float = 5.0,
    dirichlet_alpha: float = 1.0,
    adaptive_kappa: bool = True,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, FactorAnalysis]:
    """
    Variante di infer_states che usa Factor Analysis (FA) globale
    al posto della PCA.

    Step:
      1) FA globale -> proiezione in spazio latente Z (N x q)
      2) DP-GMM su Z -> raw_labels
      3) sticky-HMM su Z -> states smussati

    Returns:
        raw_labels: etichette DP-GMM (0..K_raw-1) nello spazio latente
        states:    sequenza di stati smussata (0..K_HMM-1)
        fa:        oggetto FactorAnalysis addestrato (per interpretazioni / inversi)
    """
    X = np.asarray(event_feats, dtype=float)
    if X.shape[0] == 0:
        return np.empty((0,), dtype=int), np.empty((0,), dtype=int), None  # type: ignore

    # 1) Factor Analysis globale
    fa = FactorAnalysis(
        n_components=n_factors,
        random_state=random_state,
    )
    Z = fa.fit_transform(X)   # shape (n_events, n_factors)

    # 2) DP-GMM sullo spazio latente
    raw_labels, bgmm = cluster_events_dp_gmm(
        event_feats=Z,
        dp_concentration=dp_concentration,
        max_components=max_components,
        rare_min_count=rare_min_count,
        rare_merge_dist=rare_merge_dist,
        random_state=random_state,
    )

    # 3) sticky-HMM sulle stesse feature latenti
    states = smooth_states_sticky_hmm(
        labels=raw_labels,
        event_feats=Z,
        kappa_base=sticky_kappa,
        alpha=dirichlet_alpha,
        adaptive_kappa=adaptive_kappa,
    )

    return raw_labels, states, fa

def states_for_time_coverage(
    states: np.ndarray,
    coverage: float = 0.95
) -> int:
    """
    Quanti stati servono per coprire 'coverage' (es. 0.95) della sequenza?

    Utile per analisi diagnostica come quelle che hai già fatto:
    'States for 95% time-coverage: X'
    """
    states = np.asarray(states, dtype=int)
    T = states.size
    if T == 0:
        return 0

    unique, counts = np.unique(states, return_counts=True)
    freqs = counts / float(T)
    # ordina per frequenza decrescente
    order = np.argsort(freqs)[::-1]
    freqs_sorted = freqs[order]

    cum = np.cumsum(freqs_sorted)
    return int(np.searchsorted(cum, coverage) + 1)

def transition_matrix_from_states(
    states: np.ndarray,
    K: Optional[int] = None,
    smoothing: float = 1e-8,
) -> np.ndarray:
    """
    Costruisce la matrice di transizione empirica da una sequenza di stati.

    Args:
        states: array (T,) con stati 0..K-1 (possono essere non compatti).
        K: numero di stati. Se None, usa max(states)+1.
        smoothing: smoothing additivo per evitare zeri.

    Returns:
        T_mat: matrice (K, K) con P(j | i).
    """
    states = np.asarray(states, dtype=int)
    if states.size < 2:
        K_eff = int(np.max(states) + 1) if states.size > 0 else (K or 0)
        return np.eye(K_eff)

    if K is None:
        K = int(np.max(states) + 1)

    T_mat = np.zeros((K, K), dtype=float)
    for t in range(states.size - 1):
        i = states[t]
        j = states[t + 1]
        if 0 <= i < K and 0 <= j < K:
            T_mat[i, j] += 1.0

    # smoothing e normalizzazione riga per riga
    T_mat += smoothing
    row_sums = T_mat.sum(axis=1, keepdims=True)
    T_mat /= row_sums
    return T_mat

def adjacency_from_transition(
    T_mat: np.ndarray,
    min_prob: float = 0.01,
    remove_self_loops: bool = True,
) -> np.ndarray:
    """
    Crea una matrice di adiacenza binaria a partire dalla matrice di transizione.

    Args:
        T_mat: matrice (K, K) di transizione.
        min_prob: soglia minima di probabilità per considerare un arco.
        remove_self_loops: se True, mette 0 sulla diagonale.

    Returns:
        A: matrice (K, K) binaria (0/1).
    """
    A = (T_mat >= min_prob).astype(int)
    if remove_self_loops:
        np.fill_diagonal(A, 0)
    return A

def analyze_song_with_fa_hmm(
    event_feats: np.ndarray,
    n_factors: int = 16,
    dp_concentration: float = 10.0,
    max_components: int = 128,
    rare_min_count: int = 3,
    rare_merge_dist: float = 5.0,
    sticky_kappa: float = 5.0,
    dirichlet_alpha: float = 1.0,
    adaptive_kappa: bool = True,
    prune_min_fraction: float = 0.01,
    T_min_prob: float = 0.01,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Pipeline completa per UNA canzone:
      - FA globale
      - DP-GMM + merge
      - sticky-HMM
      - pruning stati rari
      - costruzione rete e statistiche base

    Ritorna un dict con:
      - raw_labels, states_full, states_pruned
      - K_full, K_pruned
      - transition_matrix, adjacency
      - stats di rete
    """
    X = np.asarray(event_feats, dtype=float)

    # 1) Stati (FA + DP-GMM + sticky-HMM)
    raw_labels, states_full, fa = infer_states_fa(
        event_feats=X,
        n_factors=n_factors,
        dp_concentration=dp_concentration,
        max_components=max_components,
        rare_min_count=rare_min_count,
        rare_merge_dist=rare_merge_dist,
        sticky_kappa=sticky_kappa,
        dirichlet_alpha=dirichlet_alpha,
        adaptive_kappa=adaptive_kappa,
        random_state=random_state,
    )

    K_full = len(np.unique(states_full))

    # 2) Pruning stati poco occupati
    states_pruned, kept_states = prune_states_by_fraction(
        states_full,
        min_fraction=prune_min_fraction,
    )
    K_pruned = len(np.unique(states_pruned))

    # 3) Matrice di transizione e adiacenza sul modello "pruned"
    T_mat = transition_matrix_from_states(states_pruned, K=K_pruned)
    A = adjacency_from_transition(T_mat, min_prob=T_min_prob, remove_self_loops=True)

    # 4) Statistiche basic della rete (pruned)
    V = K_pruned
    E = int(A.sum())  # numero di archi (direzionati)
    density = E / float(V * (V - 1)) if V > 1 else 0.0

    out_degrees = A.sum(axis=1)
    out_min = int(out_degrees.min()) if V > 0 else 0
    out_max = int(out_degrees.max()) if V > 0 else 0
    out_mean = float(out_degrees.mean()) if V > 0 else 0.0

    # mutual edges (i->j e j->i)
    mutual = 0
    for i in range(V):
        for j in range(i + 1, V):
            if A[i, j] == 1 and A[j, i] == 1:
                mutual += 1

    # stats di occupazione
    T_len = states_pruned.size
    unique_p, counts_p = np.unique(states_pruned, return_counts=True)
    occ = counts_p / float(T_len)
    occ_mean = float(occ.mean()) if occ.size > 0 else 0.0
    occ_max = float(occ.max()) if occ.size > 0 else 0.0

    # states needed for 95% coverage (su full e pruned)
    coverage_full = states_for_time_coverage(states_full, coverage=0.95)
    coverage_pruned = states_for_time_coverage(states_pruned, coverage=0.95)

    return {
        "raw_labels": raw_labels,
        "states_full": states_full,
        "states_pruned": states_pruned,
        "K_full": K_full,
        "K_pruned": K_pruned,
        "kept_states_original_ids": kept_states,
        "transition_matrix": T_mat,
        "adjacency": A,
        "stats": {
            "V": V,
            "E": E,
            "density": density,
            "out_degree_min": out_min,
            "out_degree_max": out_max,
            "out_degree_mean": out_mean,
            "mutual_edges": mutual,
            "node_occupancy_mean": occ_mean,
            "node_occupancy_max": occ_max,
            "coverage_full_95": coverage_full,
            "coverage_pruned_95": coverage_pruned,
        },
        "fa_model": fa,
    }

# ====================================================
# Step 5: # Visualization of the Graph using NetworkX
# ====================================================

def build_state_graph(
    states: np.ndarray,
    durations: np.ndarray,
    event_feats: np.ndarray,
    event_idx: np.ndarray,
    sr: int,
    hop_length: int,
) -> nx.DiGraph:
    """
    Costruisce un grafo orientato di stati a partire dalla sequenza
    di stati HMM + info temporali/timbriche degli eventi.

    Nodi = stati discreti (0..K-1).
    Archi = transizioni tra stati consecutivi (a -> b, a != b).

    Node attributes:
        - visit_count: numero di eventi in quello stato
        - occupancy:  frazione del tempo totale trascorso in quello stato
        - avg_duration, std_duration: in secondi
        - temporal_position: posizione media nella traccia (0-1)
        - energy: RMS medio delle feature evento-level
        - timbre_variance: varianza media sulle feature evento-level

    Edge attributes:
        - weight: numero di transizioni a -> b
        - mutual: True se esiste anche b -> a
        - prob:   peso normalizzato rispetto al totale in uscita da a
    """
    states = np.asarray(states, dtype=int)
    durations = np.asarray(durations, dtype=float)
    event_feats = np.asarray(event_feats, dtype=float)
    event_idx = np.asarray(event_idx, dtype=int)

    n_events = states.shape[0]
    if n_events == 0:
        return nx.DiGraph()

    # Timeline in secondi per ogni evento
    times = event_idx * hop_length / sr  # (n_events,)
    total_time = float(times[-1] - times[0]) if n_events > 1 else float(durations.sum() * hop_length / sr)
    if total_time <= 0:
        total_time = 1.0

    # Sanity lengths
    assert len(durations) == n_events
    assert event_feats.shape[0] == n_events

    G = nx.DiGraph()

    # --------------------------------
    # 1) Attributi dei nodi (stati)
    # --------------------------------
    unique_states = np.unique(states)
    total_duration_frames = float(durations.sum())
    if total_duration_frames <= 0:
        total_duration_frames = 1.0

    for s in unique_states:
        idx = np.where(states == s)[0]
        if idx.size == 0:
            continue

        visit_count = idx.size

        dur_frames = durations[idx]                    # in frame
        dur_sec = dur_frames * hop_length / sr         # in secondi
        state_time_frames = float(dur_frames.sum())

        # occupazione come frazione di tempo totale (in frame)
        occupancy = state_time_frames / total_duration_frames

        t_state = times[idx]                           # tempi in secondi
        temporal_position = float(
            (t_state.mean() - times[0]) / (total_time + 1e-8)
        )

        feats_state = event_feats[idx]
        energy = float(np.sqrt(np.mean(feats_state**2))) if feats_state.size > 0 else 0.0
        timbre_var = float(np.mean(np.var(feats_state, axis=0))) if feats_state.shape[0] > 1 else 0.0

        G.add_node(
            int(s),
            visit_count=int(visit_count),
            occupancy=float(occupancy),
            avg_duration=float(dur_sec.mean()),
            std_duration=float(dur_sec.std()),
            temporal_position=float(np.clip(temporal_position, 0.0, 1.0)),
            energy=energy,
            timbre_variance=timbre_var,
        )

    # --------------------------------
    # 2) Attributi degli archi
    # --------------------------------
    from collections import Counter

    trans_counter = Counter()
    for a, b in zip(states[:-1], states[1:]):
        if a == b:
            continue
        trans_counter[(int(a), int(b))] += 1

    # aggiungi archi con weight
    for (a, b), w in trans_counter.items():
        G.add_edge(a, b, weight=float(w))

    # mutualità
    for u, v in list(G.edges()):
        G[u][v]["mutual"] = ((v, u) in G.edges())

    # normalizza weight per outgoing (probabilità)
    for u in G.nodes():
        out_edges = list(G.out_edges(u, data=True))
        if not out_edges:
            continue
        total_w = sum(d["weight"] for _, _, d in out_edges)
        if total_w <= 0:
            for _, v, d in out_edges:
                d["prob"] = 0.0
        else:
            for _, v, d in out_edges:
                d["prob"] = d["weight"] / total_w

    return G

import numpy as np
import networkx as nx
from typing import Dict, Any
from math import log


# ============================
# 6.1 Mean node entropy (per nodo)
# ============================

def compute_mean_node_entropy(G: nx.DiGraph) -> float:
    """
    Entropia media normalizzata dei nodi (stile Di Marco):
      - per ogni nodo i prendo i pesi w_ij sugli archi uscenti
      - p_ij = w_ij / sum_j w_ij
      - H_i = -sum_j p_ij log(p_ij) / log(k_out_i)   (normalizzato in [0,1])
      - ritorno la media su tutti i nodi con k_out > 1
    """
    H_list = []

    for u in G.nodes():
        out_edges = list(G.out_edges(u, data=True))
        k_out = len(out_edges)
        if k_out <= 1:
            continue  # entropia poco informativa

        weights = np.array(
            [d.get("weight", 1.0) for _, _, d in out_edges],
            dtype=float,
        )
        W = weights.sum()
        if W <= 0:
            continue

        p = weights / W
        mask = p > 0
        if not np.any(mask):
            continue

        H = -np.sum(p[mask] * np.log(p[mask]))  # log naturale
        H_norm = H / log(k_out)  # normalizza in [0,1]
        H_list.append(H_norm)

    if not H_list:
        return 0.0

    return float(np.mean(H_list))


# ============================
# 6.2 Weighted reciprocity
# ============================

def compute_weighted_reciprocity(G: nx.DiGraph) -> float:
    """
    Weighted reciprocity r = W<-> / W:
      - W = somma totale dei pesi
      - W<-> = somma, su tutte le coppie (i,j), del minimo(w_ij, w_ji)
    """
    W = 0.0
    W_mut = 0.0

    for u, v, data in G.edges(data=True):
        w = float(data.get("weight", 1.0))
        W += w
        if G.has_edge(v, u):
            w_back = float(G[v][u].get("weight", 1.0))
            W_mut += min(w, w_back)

    if W <= 0:
        return 0.0

    return float(W_mut / W)


# ============================
# 6.3 Global efficiency (unweighted & weighted)
# ============================

def compute_global_efficiencies(G: nx.DiGraph) -> Dict[str, float]:
    """
    Global efficiency:
      - 'efficiency'       : non pesata (considera solo la topologia, non il peso)
                             calcolata su grafo NON orientato (standard in letteratura).
      - 'weighted_efficiency': pesata usando i pesi come costi sul grafo orientato.
    """
    n_nodes = G.number_of_nodes()
    if n_nodes <= 1:
        return {"efficiency": 0.0, "weighted_efficiency": 0.0}

    # --- efficienza non pesata su grafo non orientato
    G_und = G.to_undirected()
    try:
        E_unw = nx.global_efficiency(G_und)
    except Exception:
        E_unw = 0.0

    # --- efficienza pesata su grafo orientato
    # definiamo E = (1 / (n(n-1))) * sum_{i≠j} 1/d_ij, dove d_ij è la
    # shortest path length con weight="weight"
    nodes = list(G.nodes())
    lengths = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))

    eff_sum = 0.0
    count = 0

    for i, u in enumerate(nodes):
        dist_u = lengths.get(u, {})
        for j, v in enumerate(nodes):
            if i == j:
                continue
            d = dist_u.get(v, None)
            if d is None or d <= 0:
                continue
            eff_sum += 1.0 / d
            count += 1

    if count == 0:
        E_w = 0.0
    else:
        E_w = eff_sum / count  # che è equivalente a 1/(n(n-1)) * sum 1/d_ij

    return {"efficiency": float(E_unw), "weighted_efficiency": float(E_w)}


# ============================
# 6.4 Network entropy (Markov + distribuzione stazionaria)
# ============================

def compute_network_entropy(
    G: nx.DiGraph,
    alpha: float = 0.05,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> float:
    """
    'Network entropy' stile: entropia di un processo di Markov sui nodi.

    Passi:
      1) Costruisco la matrice di transizione P normalizzando i pesi uscenti.
      2) Applico damping type PageRank:
           P̄ = (1-α) P + α * (1/n) * 1
      3) Calcolo la distribuzione stazionaria π con power iteration.
      4) Calcolo H_i = entropia di riga i di P̄ (log naturale).
      5) H_net = ∑_i π_i H_i.
    """
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return 0.0

    idx = {u: i for i, u in enumerate(nodes)}
    W = np.zeros((n, n), dtype=float)

    for u, v, data in G.edges(data=True):
        i = idx[u]
        j = idx[v]
        W[i, j] += float(data.get("weight", 1.0))

    row_sums = W.sum(axis=1, keepdims=True)
    P = np.zeros_like(W)
    mask = row_sums[:, 0] > 0
    P[mask] = W[mask] / row_sums[mask]

    # damping / teleportation
    P_bar = (1.0 - alpha) * P + alpha * (1.0 / n)

    # distribuzione stazionaria π tramite power iteration
    pi = np.ones(n, dtype=float) / n
    for _ in range(max_iter):
        pi_new = pi @ P_bar
        if np.linalg.norm(pi_new - pi, 1) < tol:
            pi = pi_new
            break
        pi = pi_new

    # entropia di riga H_i
    H_i = np.zeros(n, dtype=float)
    for i in range(n):
        p_row = P_bar[i]
        m = p_row > 0
        if not np.any(m):
            H_i[i] = 0.0
            continue
        H_i[i] = -np.sum(p_row[m] * np.log(p_row[m]))

    H_net = float(np.sum(pi * H_i))
    return H_net


# ============================
# 6.5 Wrapper principale: tutte le metriche
# ============================

def compute_complexity_metrics_di_marco(
    G: nx.DiGraph,
) -> Dict[str, Any]:
    """
    Calcola un set di misure di complessità in stile
    "Decoding Musical Evolution Through Network Science"
    a partire dal grafo di stati (orientato, pesato).

    Restituisce un dizionario con:

      - density
      - efficiency, weighted_efficiency
      - weighted_reciprocity
      - mean_node_entropy
      - network_entropy
      - avg_clustering               (su grafo non orientato)
      - degree_assortativity         (su grafo non orientato)
    """
    metrics: Dict[str, Any] = {}

    # densità (diretta)
    metrics["density"] = float(nx.density(G))

    # efficienze
    effs = compute_global_efficiencies(G)
    metrics.update(effs)

    # reciprocity pesata
    metrics["weighted_reciprocity"] = compute_weighted_reciprocity(G)

    # entropia media dei nodi (normalizzata)
    metrics["mean_node_entropy"] = compute_mean_node_entropy(G)

    # network entropy (Markov + π)
    metrics["network_entropy"] = compute_network_entropy(G)

    # --- misure su grafo NON orientato (clustering, assortatività) ---
    if G.number_of_nodes() > 1 and G.number_of_edges() > 0:
        G_und = G.to_undirected()

        # clustering
        clustering = nx.clustering(G_und, weight="weight")
        metrics["avg_clustering"] = float(np.mean(list(clustering.values())))

        # assortatività per grado
        try:
            assort = nx.degree_assortativity_coefficient(G_und)
        except Exception:
            assort = float("nan")
        metrics["degree_assortativity"] = float(assort)
    else:
        metrics["avg_clustering"] = 0.0
        metrics["degree_assortativity"] = float("nan")

    return metrics

def plot_state_graph(
    G: nx.DiGraph,
    max_nodes: int = 40,
    node_cmap_name: str = "plasma",
    edge_cmap_name: str = "Greys",
    node_size_base: float = 3000.0,
    edge_width_base: float = 1.5,
    figsize: Tuple[int, int] = (10, 8),
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Visualizza il grafo degli stati usando networkx + matplotlib.

    - Nodi:
        - colore = temporal_position (0=early, 1=late) con colormap continua
        - size   = occupancy (stati più "importanti" più grandi)
    - Archi:
        - colore = peso (weight) normalizzato
        - spessore = log(1 + weight)

    Se il grafo ha molti nodi, puoi limitarlo ai top 'max_nodes'
    per occupancy (gli stati più rilevanti).

    Returns:
        fig, ax: figure e axes di matplotlib, così puoi salvarli o modificarli.
    """
    if G.number_of_nodes() == 0:
        raise ValueError("plot_state_graph: grafo vuoto, niente da visualizzare.")

    # --------------------------------
    # 1) Selezione nodi (top per occupancy)
    # --------------------------------
    nodes_data = []
    for n, data in G.nodes(data=True):
        occ = data.get("occupancy", 0.0)
        nodes_data.append((n, occ))

    # ordina per occupancy decrescente
    nodes_data.sort(key=lambda x: -x[1])
    selected_nodes = [n for n, _ in nodes_data[:max_nodes]]

    H = G.subgraph(selected_nodes).copy()

    # --------------------------------
    # 2) Prepara attributi per la visualizzazione
    # --------------------------------
    # Nodi
    occ = np.array(
        [H.nodes[n].get("occupancy", 0.0) for n in H.nodes()],
        dtype=float,
    )
    if occ.max() > 0:
        occ_norm = occ / occ.max()
    else:
        occ_norm = np.ones_like(occ)

    temporal_pos = np.array(
        [H.nodes[n].get("temporal_position", 0.5) for n in H.nodes()],
        dtype=float,
    )
    temporal_pos = np.clip(temporal_pos, 0.0, 1.0)

    # Node size
    node_sizes = node_size_base * (0.3 + 0.7 * occ_norm)

    # Node color map
    node_cmap = cm.get_cmap(node_cmap_name)
    node_colors = node_cmap(temporal_pos)

    # Archi
    edge_weights = np.array(
        [d.get("weight", 1.0) for _, _, d in H.edges(data=True)],
        dtype=float,
    )
    if edge_weights.size == 0:
        edge_weights = np.array([1.0], dtype=float)

    edge_weights_norm = edge_weights / (edge_weights.max() + 1e-8)
    edge_widths = edge_width_base * (1.0 + np.log1p(edge_weights))

    edge_cmap = cm.get_cmap(edge_cmap_name)
    edge_colors = edge_cmap(edge_weights_norm)

    # --------------------------------
    # 3) Layout
    # --------------------------------
    pos = nx.spring_layout(H, k=0.7, seed=42)

    # --------------------------------
    # 4) Plot
    # --------------------------------
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()

    # Draw edges
    nx.draw_networkx_edges(
        H,
        pos,
        ax=ax,
        width=edge_widths,
        edge_color=edge_colors,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=12,
        alpha=0.7,
    )

    # Draw nodes
    sc = nx.draw_networkx_nodes(
        H,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
    )

    # Labels (solo per i nodi più importanti)
    # Ordina per occupancy e prendi top ~10
    top_label_nodes = [n for n, _ in nodes_data[: min(10, len(nodes_data))] if n in H.nodes()]
    labels = {n: str(n) for n in top_label_nodes}
    nx.draw_networkx_labels(
        H,
        pos,
        labels=labels,
        font_size=10,
        font_weight="bold",
        ax=ax,
    )

    # --------------------------------
    # 5) Colorbar per nodi (temporal_position)
    # --------------------------------
    norm_nodes = colors.Normalize(vmin=0.0, vmax=1.0)
    sm_nodes = cm.ScalarMappable(norm=norm_nodes, cmap=node_cmap)
    sm_nodes.set_array([])

    cbar = fig.colorbar(sm_nodes, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Temporal position (early → late)")

    ax.set_title("State transition graph (top nodes by occupancy)")

    return fig, ax
