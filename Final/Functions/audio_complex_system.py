"""
audio_complex_system_v3.py

Pipeline avanzata V3 per analisi di audio come sistema complesso.

NOVITÀ V3:
- Feature arricchite: HPCP, CQT, delta-MFCC, tempogram completo
- Graph enrichment: assortatività, betweenness, small-worldness, modularità
- Analisi multiscala: beat-level + onset-level in parallelo
- Adaptive sticky-HMM: kappa basato su coerenza stato
- Interpretabilità: export per visualizzazione e analisi

Author: Verso Audio Research
Version: 3.0
"""

import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.feature
import networkx as nx
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass, field
from typing import Dict, Any, Tuple, List, Optional
import warnings
import matplotlib.cm as cm
warnings.filterwarnings('ignore')


# ============================================
# CONFIGURAZIONE
# ============================================

SR = 22050
HOP_LENGTH = 512
N_FFT = 2048
N_BINS_CQT = 84  # 7 ottave

# Clustering DP-GMM
DP_CONCENTRATION = 0.3
RARE_MIN_COUNT = 2
RARE_MERGE_DIST = 1.0

# Sticky-HMM
STICKY_KAPPA_BASE = 10.0
DIRICHLET_ALPHA = 1.0
ADAPTIVE_KAPPA = True  # V3: kappa adattivo

EPS = 1e-8


# ============================================
# FEATURE EXTRACTION V3
# ============================================

def extract_frame_features_v3(
        y: np.ndarray,
        sr: int = SR,
        hop_length: int = HOP_LENGTH,
        n_fft: int = N_FFT,
        n_bins_cqt: int = N_BINS_CQT
) -> np.ndarray:
    """
    Feature V3: HPCP + CQT + Delta-MFCC + Tempogram completo
    
    Returns:
        features: (T, F) array di feature normalizzate
    """
    
    # 1) HPSS
    y_h, y_p = librosa.effects.hpss(y)
    
    # 2) STFT e CQT
    S_h = np.abs(librosa.stft(y_h, n_fft=n_fft, hop_length=hop_length))
    S_p = np.abs(librosa.stft(y_p, n_fft=n_fft, hop_length=hop_length))
    
    # CQT per invarianza pitch (V3)
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop_length, n_bins=n_bins_cqt))
    
    # 3) HPCP (Harmonic Pitch Class Profile) - V3
    # Più robusto del chroma standard
    hpcp = librosa.feature.chroma_cqt(C=C, sr=sr, n_chroma=12)
    hpcp = hpcp / (np.linalg.norm(hpcp, axis=0, keepdims=True) + EPS)
    
    # 4) MFCC + Delta + Delta-Delta (V3: dinamiche timbriche)
    S_db = librosa.power_to_db(S_h**2)
    mfcc = librosa.feature.mfcc(S=S_db, sr=sr, n_mfcc=13)
    mfcc_delta = librosa.feature.delta(mfcc, order=1)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    
    # 5) Onset envelope (percussivo)
    onset_env = librosa.onset.onset_strength(y=y_p, sr=sr, hop_length=hop_length)
    onset_env = onset_env[None, :]
    
    # 6) Spectral shape
    spec_cent = librosa.feature.spectral_centroid(S=S_h, sr=sr)
    spec_bw = librosa.feature.spectral_bandwidth(S=S_h, sr=sr)
    spec_rolloff = librosa.feature.spectral_rolloff(S=S_h, sr=sr)
    
    # 7) Tempogram completo (V3: non solo media)
    oenv = onset_env.squeeze()
    tempogram = librosa.feature.tempogram(
        onset_envelope=oenv, 
        sr=sr, 
        hop_length=hop_length,
        win_length=384
    )
    # Prendi le prime 8 bande ritmiche più significative
    tempo_bands = tempogram[:8, :]
    
    # 8) CQT spectral features (V3: texture armonica)
    cqt_cent = np.sum(C * np.arange(C.shape[0])[:, None], axis=0, keepdims=True)
    cqt_cent = cqt_cent / (np.sum(C, axis=0, keepdims=True) + EPS)
    
    # 9) Stack con pesi bilanciati
    feats = np.vstack([
        0.35 * hpcp,           # armonico (HPCP)
        0.25 * mfcc,           # timbro statico
        0.15 * mfcc_delta,     # V3: dinamica timbro
        0.10 * mfcc_delta2,    # V3: accelerazione timbro
        0.20 * onset_env,      # percussivo
        0.10 * spec_cent,      # shape spettrale
        0.10 * spec_bw,
        0.10 * spec_rolloff,
        0.30 * tempo_bands,    # V3: ritmo dettagliato
        0.15 * cqt_cent        # V3: texture CQT
    ]).T
    
    # 10) Normalizzazione robusta
    scaler = StandardScaler()
    feats = scaler.fit_transform(feats)
    
    return feats


# ============================================
# EVENT AGGREGATION (identico V2)
# ============================================

def beat_aggregate_features(frame_feats, y, sr=SR, hop_length=HOP_LENGTH):
    """Aggrega feature su beat."""
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
    beats = librosa.util.fix_frames(beats, x_min=0, x_max=len(frame_feats)-1)
    
    if len(beats) < 2:
        return frame_feats, np.arange(len(frame_feats))
    
    agg = []
    durations = []
    for i in range(len(beats)-1):
        seg = frame_feats[beats[i]:beats[i+1]]
        if len(seg) > 0:
            agg.append(seg.mean(axis=0))
            durations.append(len(seg))
    
    return np.array(agg), beats, np.array(durations)


def onset_aggregate_features(frame_feats, y, sr=SR, hop_length=HOP_LENGTH):
    """Aggrega feature su onset."""
    onset_frames = librosa.onset.onset_detect(
        y=y, sr=sr, hop_length=hop_length,
        units="frames", backtrack=True
    )
    onset_frames = librosa.util.fix_frames(
        onset_frames, x_min=0, x_max=len(frame_feats)-1
    )
    
    if len(onset_frames) < 2:
        return beat_aggregate_features(frame_feats, y, sr, hop_length)
    
    agg = []
    durations = []
    for i in range(len(onset_frames)-1):
        seg = frame_feats[onset_frames[i]:onset_frames[i+1]]
        if len(seg) > 0:
            agg.append(seg.mean(axis=0))
            durations.append(len(seg))
    
    return np.array(agg), onset_frames, np.array(durations)


# ============================================
# DP-GMM CLUSTERING V2 (mantenuto)
# ============================================

def dp_gmm_cluster_v2(
        X,
        dp_concentration=DP_CONCENTRATION,
        rare_min_count=RARE_MIN_COUNT,
        rare_merge_dist=RARE_MERGE_DIST,
        random_state=0
):
    """Clustering DP-GMM con merging intelligente."""
    N = len(X)
    if N == 0:
        raise ValueError("Empty feature matrix")
    
    n_components = max(4, min(80, N // 2))
    bgmm = BayesianGaussianMixture(
        n_components=n_components,
        weight_concentration_prior=dp_concentration,
        covariance_type="full",
        max_iter=500,
        random_state=random_state
    )
    raw_labels = bgmm.fit_predict(X)
    means = bgmm.means_
    counts = np.bincount(raw_labels)
    
    # Merging intelligente
    non_rare = [i for i, c in enumerate(counts) if c >= rare_min_count]
    comp_to_rep = {}
    reps = list(non_rare)
    
    for j in range(len(counts)):
        if counts[j] <= 1:
            # Micro-raro: merge al più vicino
            best_r = reps[0]
            best_d = np.inf
            for r in reps:
                d = np.linalg.norm(means[j] - means[r])
                if d < best_d:
                    best_d = d
                    best_r = r
            comp_to_rep[j] = best_r
        elif j in non_rare:
            comp_to_rep[j] = j
        else:
            # Raro ma non micro: merge solo se vicino
            best_r = reps[0]
            best_d = np.inf
            for r in reps:
                d = np.linalg.norm(means[j] - means[r])
                if d < best_d:
                    best_d = d
                    best_r = r
            if best_d < rare_merge_dist:
                comp_to_rep[j] = best_r
            else:
                comp_to_rep[j] = j
                reps.append(j)
    
    # Compattazione
    uniq_reps = sorted(set(comp_to_rep.values()))
    rep_to_id = {r: i for i, r in enumerate(uniq_reps)}
    labels = np.array([rep_to_id[comp_to_rep[l]] for l in raw_labels])
    
    return labels, bgmm


# ============================================
# ADAPTIVE STICKY-HMM V3
# ============================================

def compute_state_coherence(X, labels):
    """
    V3: Calcola coerenza di ogni stato (inverso della varianza).
    Usato per kappa adattivo.
    """
    coherence = {}
    for k in np.unique(labels):
        subset = X[labels == k]
        if len(subset) > 1:
            var = np.mean(np.var(subset, axis=0))
            coherence[k] = 1.0 / (var + EPS)
        else:
            coherence[k] = 1.0
    return coherence


def sticky_hmm_smooth_v3(
        labels, 
        X, 
        kappa_base=STICKY_KAPPA_BASE, 
        alpha=DIRICHLET_ALPHA,
        adaptive=ADAPTIVE_KAPPA
):
    """
    V3: Sticky-HMM con kappa adattivo basato su coerenza stato.
    """
    T = len(labels)
    uniq = np.unique(labels)
    mapping = {old: i for i, old in enumerate(uniq)}
    z = np.array([mapping[l] for l in labels])
    K = len(uniq)
    D = X.shape[1]
    
    # Emission parameters
    means = np.zeros((K, D))
    vars_ = np.zeros((K, D))
    for k in range(K):
        subset = X[z == k]
        if len(subset) > 0:
            means[k] = subset.mean(axis=0)
            vars_[k] = subset.var(axis=0) + 1e-6
        else:
            means[k] = X.mean(axis=0)
            vars_[k] = X.var(axis=0) + 1e-6
    
    def log_emission(k, t):
        diff = X[t] - means[k]
        return -0.5 * np.sum((diff**2) / vars_[k]) - 0.5 * np.sum(np.log(vars_[k] + EPS))
    
    # V3: Kappa adattivo
    if adaptive:
        coherence = compute_state_coherence(X, z)
        kappa_vals = np.array([kappa_base * coherence[k] for k in range(K)])
        kappa_vals = np.clip(kappa_vals, kappa_base * 0.5, kappa_base * 2.0)
    else:
        kappa_vals = np.full(K, kappa_base)
    
    # Transition matrix con kappa adattivo
    A = np.ones((K, K)) * alpha
    for k in range(K):
        A[k, k] += kappa_vals[k]
    A = A / (A.sum(axis=1, keepdims=True) + EPS)
    logA = np.log(A + EPS)
    
    # Viterbi
    V = np.zeros((T, K))
    B = np.zeros((T, K), dtype=int)
    for k in range(K):
        V[0, k] = log_emission(k, 0)
    
    for t in range(1, T):
        for k in range(K):
            scores = V[t-1] + logA[:, k]
            b = np.argmax(scores)
            B[t, k] = b
            V[t, k] = scores[b] + log_emission(k, t)
    
    states = np.zeros(T, dtype=int)
    states[-1] = np.argmax(V[-1])
    for t in range(T-2, -1, -1):
        states[t] = B[t+1, states[t+1]]
    
    return states


# ============================================
# GRAPH CONSTRUCTION V3 (con normalizzazione durate)
# ============================================

"""
Enhanced Graph Construction V3 - Sostituisce le funzioni esistenti
Crea grafi ricchi di informazioni per visualizzazione avanzata in Gephi
"""

import numpy as np
import networkx as nx
from collections import Counter, defaultdict


def build_transition_graph_v3_enhanced(
    states, 
    durations=None, 
    event_feats=None,
    event_idx=None,
    sr=22050,
    hop_length=512
):
    """
    V3 ENHANCED: Costruisce grafo multi-attributo per analisi profonda in Gephi.
    
    NODE ATTRIBUTES:
    - occupancy: frazione del tempo totale trascorso in quello stato
    - visit_count: numero visite
    - avg_duration: durata media permanenza (in unità di "durations")
    - std_duration: variabilità durata
    - temporal_position: posizione media nella traccia (0-1)
    - energy: energia media (RMS sulle feature evento-level)
    - spectral_centroid: centroide "timbrico" medio (indice pesato delle feature)
    - timbre_variance: varianza media delle feature
    
    EDGE ATTRIBUTES:
    - weight: numero transizioni
    - normalized_weight: peso normalizzato per durata media prima della transizione
    - avg_time_gap: tempo medio tra transizioni (in secondi se possibile, altrimenti in passi evento)
    - consistency: coerenza temporale (inverso std dei gap)
    - mutual: se esiste transizione reciproca
    - temporal_bias: posizione media nella traccia in cui avvengono le transizioni (0-1)
    """
    
    G = nx.DiGraph()
    N_events = len(states)
    
    # ============================================
    # 1. COSTRUZIONE NODI CON ATTRIBUTI
    # ============================================
    
    state_occurrences = defaultdict(list)   # {state: [event_indices]}
    state_durations = defaultdict(list)     # {state: [durations]}
    
    for i, s in enumerate(states):
        state_occurrences[s].append(i)
        if durations is not None:
            state_durations[s].append(durations[i])
        else:
            state_durations[s].append(1.0)
    
    # Calcola tempo assoluto per ogni evento (se possibile)
    if event_idx is not None and sr and hop_length:
        event_times = event_idx * hop_length / sr
        # durata stimata: fino all'ultimo evento
        total_duration_time = float(event_times[-1]) if len(event_times) > 0 else 1.0
    else:
        # fallback: timeline discreta in unità di evento
        event_times = np.arange(N_events, dtype=float)
        total_duration_time = float(N_events)
    
    # Tempo totale (in unità coerenti con "durations") per occupancies
    if durations is not None:
        total_duration_units = float(np.sum(durations))
    else:
        total_duration_units = float(N_events)
    
    # Aggiungi nodi con tutti gli attributi
    for s in state_occurrences.keys():
        indices = state_occurrences[s]
        durs = state_durations[s]
        times = [event_times[i] for i in indices]
        
        # Attributi base
        # CORREZIONE: occupancy come frazione di tempo totale, non solo #eventi
        state_total_units = float(np.sum(durs))
        occupancy = state_total_units / (total_duration_units + 1e-8)
        
        avg_dur = float(np.mean(durs))
        std_dur = float(np.std(durs))
        temporal_pos = float(np.mean(times) / (total_duration_time + 1e-8))  # 0-1
        
        # Attributi spettrali (se disponibili)
        if event_feats is not None:
            feats_subset = event_feats[indices]
            
            # Energia (RMS delle feature)
            energy = float(np.sqrt(np.mean(feats_subset**2)))
            
            # Centroide timbrico (media pesata delle dimensioni)
            weights = np.abs(feats_subset).mean(axis=0)
            if np.all(weights == 0):
                centroid = 0.0
            else:
                centroid = float(np.average(
                    np.arange(len(weights)), 
                    weights=weights
                ))
            
            # Varianza timbrica (spread delle feature)
            timbre_var = float(np.mean(np.var(feats_subset, axis=0)))
        else:
            # Default neutri se non abbiamo feature evento-level
            energy = 1.0
            centroid = 0.5
            timbre_var = 0.1
        
        G.add_node(
            s,
            occupancy=occupancy,
            visit_count=len(indices),
            avg_duration=avg_dur,
            std_duration=std_dur,
            temporal_position=temporal_pos,
            energy=energy,
            spectral_centroid=centroid,
            timbre_variance=timbre_var,
            # verranno popolati dopo
            in_degree=0,
            out_degree=0,
            betweenness=0.0,
            clustering=0.0
        )
    
    # ============================================
    # 2. COSTRUZIONE EDGES CON ATTRIBUTI
    # ============================================
    
    edge_times = defaultdict(list)      # (a,b) -> [tempi transizione]
    edge_durations = defaultdict(list)  # (a,b) -> [durate pre-transizione]
    
    for i in range(N_events - 1):
        a, b = states[i], states[i+1]
        
        # Saltiamo i self-loop qui; li analizziamo separatamente
        if a == b:
            continue
        
        edge_times[(a, b)].append(event_times[i])
        if durations is not None:
            edge_durations[(a, b)].append(durations[i])
    
    # Aggiungi edges con attributi
    for (a, b), times in edge_times.items():
        weight = len(times)  # numero di transizioni
        
        # Peso normalizzato per durata media prima della transizione
        if (a, b) in edge_durations and durations is not None:
            durs = edge_durations[(a, b)]
            mean_dur = float(np.mean(durs))
            normalized_weight = weight / (mean_dur + 1e-8)
        else:
            normalized_weight = float(weight)
        
        # Time gap medio tra transizioni consecutive di questo tipo
        if len(times) > 1:
            times_sorted = np.sort(times)
            time_gaps = np.diff(times_sorted)
            avg_time_gap = float(np.mean(time_gaps))
            consistency = 1.0 / (np.std(time_gaps) + 1e-8)  # più alto = più regolare
        else:
            avg_time_gap = 0.0
            consistency = 1.0
        
        # Temporal bias: dove avvengono queste transizioni (0=early, 1=late)
        temporal_bias = float(np.mean(times) / (total_duration_time + 1e-8))
        
        # Check mutualità
        mutual = (b, a) in edge_times
        
        G.add_edge(
            a, b,
            weight=weight,
            normalized_weight=normalized_weight,
            avg_time_gap=avg_time_gap,
            consistency=consistency,
            temporal_bias=temporal_bias,
            mutual=mutual
        )
    
    # ============================================
    # 3. CALCOLO METRICHE TOPOLOGICHE DI BASE SUI NODI
    # ============================================
    
    if len(G) > 0:
        in_deg = dict(G.in_degree())
        out_deg = dict(G.out_degree())
        for n in G.nodes():
            G.nodes[n]["in_degree"] = int(in_deg.get(n, 0))
            G.nodes[n]["out_degree"] = int(out_deg.get(n, 0))
        
        # Betweenness su grafo non diretto (struttura topologica)
        if G.number_of_nodes() > 1 and G.number_of_edges() > 0:
            undirected = G.to_undirected()
            try:
                bc = nx.betweenness_centrality(undirected)
            except Exception:
                bc = {n: 0.0 for n in G.nodes()}
        else:
            bc = {n: 0.0 for n in G.nodes()}
        
        for n in G.nodes():
            G.nodes[n]["betweenness"] = float(bc.get(n, 0.0))
        
        # Clustering locale (non diretto)
        if G.number_of_nodes() > 1 and G.number_of_edges() > 0:
            try:
                cc = nx.clustering(undirected)
            except Exception:
                cc = {n: 0.0 for n in G.nodes()}
        else:
            cc = {n: 0.0 for n in G.nodes()}
        
        for n in G.nodes():
            G.nodes[n]["clustering"] = float(cc.get(n, 0.0))
    
    # ============================================
    # 4. SELF-LOOPS (SEQUENZE DI STATO COSTANTE)
    # ============================================
    
    self_loop_counts = defaultdict(int)
    
    if N_events > 0:
        current_state = states[0]
        run_length = 1
        
        for i in range(1, N_events):
            if states[i] == current_state:
                run_length += 1
            else:
                if run_length > 1:
                    self_loop_counts[current_state] += 1
                current_state = states[i]
                run_length = 1
        
        # ultima sequenza
        if run_length > 1:
            self_loop_counts[current_state] += 1
    
    # normalizza self-loop ratio rispetto alle visite
    for node in G.nodes():
        G.nodes[node]['self_loop_count'] = int(self_loop_counts.get(node, 0))
        visit_count = G.nodes[node]['visit_count']
        if visit_count > 0:
            ratio = G.nodes[node]['self_loop_count'] / float(visit_count)
        else:
            ratio = 0.0
        G.nodes[node]['self_loop_ratio'] = float(ratio)
    
    return G


def compute_graph_metrics_v3_enhanced(G):
    """
    V3 ENHANCED: Metriche estese + statistiche distribuzionali.
    
    Aggiunge:
    - Distribuzione temporale stati
    - Hub detection (PageRank)
    - Core-periphery structure
    - Statistiche edge weights
    - Small-worldness
    """
    
    metrics = {}
    
    # ============================================
    # METRICHE BASE
    # ============================================
    
    metrics["num_nodes"] = G.number_of_nodes()
    metrics["num_edges"] = G.number_of_edges()
    metrics["density"] = float(nx.density(G))
    
    if G.number_of_nodes() == 0:
        return metrics
    
    if G.number_of_nodes() == 1:
        # Singolo nodo: valori di default
        metrics["small_worldness"] = 0.0
        metrics["clustering_coefficient"] = 0.0
        metrics["transitivity"] = 0.0
        metrics["efficiency"] = 0.0
        metrics["assortativity"] = 0.0
        metrics["mean_betweenness"] = 0.0
        metrics["max_betweenness"] = 0.0
        metrics["mean_node_entropy"] = 0.0
        return metrics
    
    # ============================================
    # NODE-LEVEL STATISTICS
    # ============================================
    
    # Distribuzione occupancy
    occupancies = [G.nodes[n]['occupancy'] for n in G.nodes()]
    metrics["occupancy_mean"] = float(np.mean(occupancies))
    metrics["occupancy_std"] = float(np.std(occupancies))
    metrics["occupancy_max"] = float(np.max(occupancies))
    metrics["occupancy_gini"] = _gini_coefficient(occupancies)  # Concentrazione
    
    # Distribuzione energy/timbre
    energies = [G.nodes[n]['energy'] for n in G.nodes()]
    timbre_vars = [G.nodes[n]['timbre_variance'] for n in G.nodes()]
    metrics["energy_mean"] = float(np.mean(energies))
    metrics["timbre_diversity"] = float(np.mean(timbre_vars))
    
    # Self-loop statistics
    self_loop_ratios = [G.nodes[n].get('self_loop_ratio', 0) for n in G.nodes()]
    metrics["mean_self_loop_ratio"] = float(np.mean(self_loop_ratios))
    metrics["stable_states_count"] = sum(1 for r in self_loop_ratios if r > 0.5)
    
    # ============================================
    # EDGE-LEVEL STATISTICS
    # ============================================
    
    if G.number_of_edges() > 0:
        weights = [d['weight'] for _, _, d in G.edges(data=True)]
        consistencies = [d.get('consistency', 1.0) for _, _, d in G.edges(data=True)]
        
        metrics["edge_weight_mean"] = float(np.mean(weights))
        metrics["edge_weight_std"] = float(np.std(weights))
        metrics["edge_weight_max"] = float(np.max(weights))
        metrics["edge_consistency_mean"] = float(np.mean(consistencies))
        
        # Mutual edges ratio
        mutual_count = sum(1 for _, _, d in G.edges(data=True) if d.get('mutual', False))
        metrics["reciprocity"] = float(mutual_count / G.number_of_edges())
    else:
        metrics["edge_weight_mean"] = 0.0
        metrics["reciprocity"] = 0.0
    
    # ============================================
    # TOPOLOGICAL METRICS
    # ============================================
    
    G_undir = G.to_undirected()
    
    # Clustering
    metrics["clustering_coefficient"] = float(nx.average_clustering(G_undir))
    metrics["transitivity"] = float(nx.transitivity(G_undir))
    
    # Efficiency
    metrics["efficiency"] = float(nx.global_efficiency(G_undir))
    
    # Assortativity
    try:
        metrics["assortativity"] = float(nx.degree_assortativity_coefficient(G))
    except:
        metrics["assortativity"] = 0.0
    
    # Betweenness stats
    betweennesses = [G.nodes[n]['betweenness'] for n in G.nodes()]
    metrics["mean_betweenness"] = float(np.mean(betweennesses))
    metrics["max_betweenness"] = float(np.max(betweennesses))
    
    # ============================================
    # SMALL-WORLDNESS
    # ============================================
    
    if nx.is_connected(G_undir) and G.number_of_nodes() > 3:
        try:
            C = nx.average_clustering(G_undir)
            L = nx.average_shortest_path_length(G_undir)
            
            # Random graph reference
            n = G.number_of_nodes()
            m = G.number_of_edges()
            k = 2 * m / n  # average degree
            
            if k > 0 and k < n:
                C_rand = k / n
                L_rand = np.log(n) / np.log(k) if k > 1 else 1.0
                
                sigma = (C / (C_rand + 1e-10)) / (L / (L_rand + 1e-10))
                metrics["small_worldness"] = float(sigma)
            else:
                metrics["small_worldness"] = 0.0
        except:
            metrics["small_worldness"] = 0.0
    else:
        metrics["small_worldness"] = 0.0
    
    # ============================================
    # COMMUNITY DETECTION
    # ============================================
    
    if G.number_of_nodes() > 2:
        try:
            communities = nx.community.greedy_modularity_communities(G_undir)
            metrics["modularity"] = float(
                nx.community.modularity(G_undir, communities)
            )
            metrics["num_communities"] = len(communities)
            
            # Community size distribution
            sizes = [len(c) for c in communities]
            metrics["community_size_mean"] = float(np.mean(sizes))
            metrics["community_size_std"] = float(np.std(sizes))
        except:
            metrics["modularity"] = 0.0
            metrics["num_communities"] = 1
    
    # ============================================
    # HUB DETECTION (PageRank)
    # ============================================
    
    if G.number_of_nodes() > 1:
        pr = nx.pagerank(G, weight='weight')
        pr_values = list(pr.values())
        metrics["pagerank_mean"] = float(np.mean(pr_values))
        metrics["pagerank_max"] = float(np.max(pr_values))
        metrics["pagerank_gini"] = _gini_coefficient(pr_values)
    
    # ============================================
    # TEMPORAL STRUCTURE
    # ============================================
    
    temporal_positions = [G.nodes[n]['temporal_position'] for n in G.nodes()]
    metrics["temporal_spread"] = float(np.std(temporal_positions))
    
    # Early vs Late states
    early_states = sum(1 for t in temporal_positions if t < 0.33)
    late_states = sum(1 for t in temporal_positions if t > 0.67)
    metrics["early_states_count"] = early_states
    metrics["late_states_count"] = late_states
    
    # ============================================
    # ENTROPY MEASURES
    # ============================================
    
    # Node entropy (transition diversity)
    node_entropies = []
    for u in G.nodes():
        out_edges = list(G.out_edges(u, data=True))
        if len(out_edges) > 1:
            weights = np.array([d['weight'] for _, _, d in out_edges])
            p = weights / weights.sum()
            H = -np.sum(p * np.log2(p + 1e-10))
            Hmax = np.log2(len(out_edges))
            node_entropies.append(H / Hmax)
        elif len(out_edges) == 1:
            node_entropies.append(0.0)
    
    metrics["mean_node_entropy"] = float(np.mean(node_entropies)) if node_entropies else 0.0
    
    # Degree entropy
    degrees = [d for _, d in G.degree()]
    if degrees:
        vals, counts = np.unique(degrees, return_counts=True)
        p = counts / counts.sum()
        metrics["degree_entropy"] = float(-np.sum(p * np.log2(p + 1e-10)))
    
    return metrics


def _gini_coefficient(values):
    """Calcola coefficiente di Gini (concentrazione)."""
    values = np.array(values)
    if len(values) == 0:
        return 0.0
    values = np.sort(values)
    n = len(values)
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * values)) / (n * np.sum(values)) - (n + 1) / n)


def add_visual_attributes_to_graph(G, output_path):
    """
    Aggiunge attributi visivi RGB al grafo per rendering immediato in Gephi.
    
    NODE VISUAL ATTRIBUTES:
    - r, g, b: colori RGB basati su temporal_position
    - size: dimensione basata su occupancy
    - label: etichetta formattata
    
    EDGE VISUAL ATTRIBUTES:  
    - r, g, b: colore basato su consistency
    - thickness: spessore basato su weight
    """
    
    # ============================================
    # COLORI NODI (temporal gradient)
    # ============================================
    
    # Normalizza temporal_position a 0-1
    temporal_positions = [G.nodes[n].get('temporal_position', 0.5) for n in G.nodes()]
    
    # Usa colormap: blu (early) → rosso (late)
    cmap = cm.get_cmap('RdYlBu_r')  # Reversed: blu=0, rosso=1
    
    for node in G.nodes():
        t = G.nodes[node].get('temporal_position', 0.5)
        
        # Converti a RGB
        rgba = cmap(t)
        G.nodes[node]['viz'] = {
            'color': {
                'r': int(rgba[0] * 255),
                'g': int(rgba[1] * 255),
                'b': int(rgba[2] * 255),
                'a': 1.0
            }
        }
        
        # Size basato su occupancy
        occ = G.nodes[node].get('occupancy', 0.01)
        G.nodes[node]['viz']['size'] = float(10 + occ * 100)  # 10-110 range
        
        # Label formattata
        state_id = node
        occ_pct = occ * 100
        G.nodes[node]['label'] = f"S{state_id} ({occ_pct:.1f}%)"
    
    # ============================================
    # COLORI EDGES (consistency gradient)
    # ============================================
    
    # Normalizza consistency
    if G.number_of_edges() > 0:
        consistencies = [d.get('consistency', 1.0) for _, _, d in G.edges(data=True)]
        min_c, max_c = min(consistencies), max(consistencies)
        range_c = max_c - min_c if max_c > min_c else 1.0
        
        cmap_edge = cm.get_cmap('RdYlGn')  # Rosso (low) → Verde (high)
        
        for u, v, data in G.edges(data=True):
            c = data.get('consistency', 1.0)
            c_norm = (c - min_c) / range_c if range_c > 0 else 0.5
            
            rgba = cmap_edge(c_norm)
            data['viz'] = {
                'color': {
                    'r': int(rgba[0] * 255),
                    'g': int(rgba[1] * 255),
                    'b': int(rgba[2] * 255),
                    'a': 0.8
                }
            }
            
            # Thickness basato su weight
            w = data.get('weight', 1)
            data['viz']['thickness'] = float(1 + np.log1p(w) * 2)
    
    # ============================================
    # EXPORT con viz attributes
    # ============================================
    
    # GraphML standard non supporta 'viz', usa GEXF
    output_gexf = output_path.replace('.graphml', '.gexf')
    
    nx.write_gexf(G, output_gexf)
    
    print(f"\n✓ Graph with visual attributes exported: {output_gexf}")
    print(f"\nGephi instructions:")
    print(f"  1. Import {output_gexf}")
    print(f"  2. Layout: Force Atlas 2 (Prevent Overlap ON)")
    print(f"  3. I colori sono GIÀ applicati!")
    print(f"  4. Adjust labels: Bottom panel → Show Node Labels")
    
    return output_gexf


def create_legend_image(G, output_path="legend.png"):
    """Crea immagine legenda per interpretare i colori."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Legenda temporal position (nodi)
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    ax1.imshow(gradient, aspect='auto', cmap='RdYlBu_r')
    ax1.set_title('Node Color: Temporal Position', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Timeline', fontsize=12)
    ax1.set_yticks([])
    ax1.set_xticks([0, 128, 255])
    ax1.set_xticklabels(['Start', 'Middle', 'End'])
    
    # Legenda consistency (edges)
    gradient2 = np.linspace(0, 1, 256).reshape(1, -1)
    ax2.imshow(gradient2, aspect='auto', cmap='RdYlGn')
    ax2.set_title('Edge Color: Transition Consistency', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Regularity', fontsize=12)
    ax2.set_yticks([])
    ax2.set_xticks([0, 128, 255])
    ax2.set_xticklabels(['Chaotic', 'Moderate', 'Regular'])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Legend saved: {output_path}")
    plt.close()


# ============================================
# INTEGRAZIONE NEL TUO CODICE
# ============================================

def export_graph_enhanced_with_colors(G, output_path: str, scale_name: str = "onset"):
    """
    Versione enhanced con colori pre-applicati.
    """
    
    # Aggiungi metadata
    G.graph['scale'] = scale_name
    G.graph['description'] = f"Audio state transition network ({scale_name}-level)"
    
    # Pulisci attributi
    for node in G.nodes():
        for key, value in list(G.nodes[node].items()):
            if isinstance(value, (np.integer, np.floating)):
                G.nodes[node][key] = float(value)
    
    for u, v in G.edges():
        for key, value in list(G[u][v].items()):
            if isinstance(value, (np.integer, np.floating)):
                G[u][v][key] = float(value)
            elif isinstance(value, bool):
                G[u][v][key] = int(value)
    
    # Aggiungi attributi visivi
    output_gexf = add_visual_attributes_to_graph(G, output_path)
    
    # Crea legenda
    legend_path = output_path.replace('.graphml', '_legend.png').replace('.gexf', '_legend.png')
    create_legend_image(G, legend_path)
    
    return output_gexf




# ============================================
# GRAPH METRICS V3 (arricchite)
# ============================================

def _mean_node_entropy(G):
    """Entropia media dei nodi."""
    entropies = []
    for u in G.nodes():
        out_edges = list(G.out_edges(u, data=True))
        if len(out_edges) <= 1:
            entropies.append(0.0)
            continue
        weights = np.array([d["weight"] for _, _, d in out_edges], dtype=float)
        p = weights / (weights.sum() + EPS)
        H = -np.sum(p * np.log(p + EPS))
        Hmax = np.log(len(out_edges) + EPS)
        entropies.append(H / (Hmax + EPS))
    return float(np.mean(entropies)) if entropies else 0.0


def compute_graph_metrics_v3(G):
    """
    V3: Metriche arricchite con:
    - Assortatività
    - Betweenness centrality
    - Small-worldness
    - Modularità
    """
    metrics = {}
    
    # Metriche base
    metrics["num_nodes"] = float(G.number_of_nodes())
    metrics["num_edges"] = float(G.number_of_edges())
    metrics["density"] = float(nx.density(G))
    metrics["mean_node_entropy"] = _mean_node_entropy(G)
    metrics["reciprocity"] = float(nx.reciprocity(G) or 0.0)
    
    if G.number_of_nodes() <= 1:
        return metrics
    
    G_undir = G.to_undirected()
    
    # Efficiency
    metrics["efficiency_unweighted"] = float(nx.global_efficiency(G_undir))
    
    Gw = nx.Graph()
    for u, v, data in G_undir.edges(data=True):
        w = float(data.get("weight", 1.0))
        Gw.add_edge(u, v, weight=1.0 / max(w, EPS))
    metrics["efficiency_weighted"] = float(nx.global_efficiency(Gw))
    
    # Clustering
    metrics["clustering_coefficient"] = float(nx.average_clustering(G_undir))
    metrics["transitivity"] = float(nx.transitivity(G_undir))
    
    # V3: Assortatività (correlazione tra gradi)
    try:
        metrics["assortativity"] = float(nx.degree_assortativity_coefficient(G))
    except:
        metrics["assortativity"] = 0.0
    
    # V3: Betweenness centrality (stati pivot)
    if G.number_of_nodes() > 2:
        bc = nx.betweenness_centrality(G)
        metrics["mean_betweenness"] = float(np.mean(list(bc.values())))
        metrics["max_betweenness"] = float(np.max(list(bc.values())))
    else:
        metrics["mean_betweenness"] = 0.0
        metrics["max_betweenness"] = 0.0
    
    # V3: Small-worldness
    if nx.is_connected(G_undir) and G.number_of_nodes() > 3:
        try:
            C = nx.average_clustering(G_undir)
            L = nx.average_shortest_path_length(G_undir)
            # Random reference
            n = G.number_of_nodes()
            m = G.number_of_edges()
            k = 2 * m / n
            C_rand = k / n
            L_rand = np.log(n) / np.log(k) if k > 0 else 1.0
            sigma = (C / (C_rand + EPS)) / (L / (L_rand + EPS))
            metrics["small_worldness"] = float(sigma)
        except:
            metrics["small_worldness"] = 0.0
    else:
        metrics["small_worldness"] = 0.0
    
    # V3: Modularità (comunità/sezioni musicali)
    if G.number_of_nodes() > 2:
        try:
            communities = nx.community.greedy_modularity_communities(G_undir)
            modularity = nx.community.modularity(G_undir, communities)
            metrics["modularity"] = float(modularity)
            metrics["num_communities"] = float(len(communities))
        except:
            metrics["modularity"] = 0.0
            metrics["num_communities"] = 1.0
    else:
        metrics["modularity"] = 0.0
        metrics["num_communities"] = 1.0
    
    # Degree entropy
    degrees = [d for _, d in G.degree()]
    if degrees:
        vals, counts = np.unique(degrees, return_counts=True)
        p = counts / counts.sum()
        metrics["degree_entropy"] = float(-np.sum(p * np.log2(p + EPS)))
    else:
        metrics["degree_entropy"] = 0.0
    
    return metrics


def summarize_states_v3(states, G, coverage=0.99):
    """Riassunto stati con info aggiuntive V3."""
    N = len(states)
    uniq, counts = np.unique(states, return_counts=True)
    occ = counts / float(N)
    idx = np.argsort(-occ)
    uniq = uniq[idx]
    occ = occ[idx]
    
    cumulative = np.cumsum(occ)
    eff = int(np.searchsorted(cumulative, coverage) + 1)
    eff = min(eff, len(uniq))
    
    # V3: calcola betweenness per ogni stato
    bc = nx.betweenness_centrality(G) if G.number_of_nodes() > 2 else {}
    
    top_list = []
    for s, p in zip(uniq, occ):
        top_list.append({
            "state": int(s),
            "occupancy": float(p),
            "degree": int(G.degree(s)),
            "in_degree": int(G.in_degree(s)),
            "out_degree": int(G.out_degree(s)),
            "betweenness": float(bc.get(s, 0.0))  # V3
        })
    
    return {
        "total_states": int(len(uniq)),
        "effective_states": int(eff),
        "top_states": top_list
    }


# ============================================
# MULTISCALE ANALYSIS V3
# ============================================

@dataclass
class ScaleAnalysis:
    """Risultati per una singola scala (beat o onset)."""
    scale_name: str
    states: np.ndarray
    G: nx.DiGraph
    metrics: Dict[str, float]
    state_summary: Dict[str, Any]
    event_feats: np.ndarray
    event_idx: np.ndarray
    durations: np.ndarray


# ============================================
# MAIN CLASS V3
# ============================================

@dataclass
class AudioComplexSystemV3:
    """
    Sistema completo V3 per analisi audio come sistema complesso.
    
    Features:
    - Feature arricchite (HPCP, CQT, delta-MFCC, tempogram)
    - Analisi multiscala (beat + onset)
    - Graph metrics avanzate (assortatività, modularità, small-worldness)
    - Adaptive sticky-HMM
    """
    
    audio_path: str
    multiscale: bool = True  # V3: analizza sia beat che onset
    
    sr: int = SR
    hop_length: int = HOP_LENGTH
    dp_concentration: float = DP_CONCENTRATION
    rare_min_count: int = RARE_MIN_COUNT
    rare_merge_dist: float = RARE_MERGE_DIST
    sticky_kappa: float = STICKY_KAPPA_BASE
    dirichlet_alpha: float = DIRICHLET_ALPHA
    adaptive_kappa: bool = ADAPTIVE_KAPPA
    
    # Dati
    y: np.ndarray = None
    frame_feats: np.ndarray = None
    
    # Risultati per scala
    beat_analysis: Optional[ScaleAnalysis] = None
    onset_analysis: Optional[ScaleAnalysis] = None
    
    # Confronto multiscala
    multiscale_comparison: Dict[str, Any] = field(default_factory=dict)
    
    def _analyze_scale(
        self, 
        scale_name: str, 
        event_feats: np.ndarray,
        event_idx: np.ndarray,
        durations: np.ndarray
    ) -> ScaleAnalysis:
        """Analizza una singola scala (beat o onset)."""
        
        print(f"\n→ Clustering ({scale_name})...")
        labels, _ = dp_gmm_cluster_v2(
            event_feats,
            dp_concentration=self.dp_concentration,
            rare_min_count=self.rare_min_count,
            rare_merge_dist=self.rare_merge_dist
        )
        n_states = len(np.unique(labels))
        print(f"  Raw states (DP-GMM): {n_states}")
        
        print(f"→ Sticky-HMM smoothing ({scale_name})...")
        states = sticky_hmm_smooth_v3(
            labels,
            event_feats,
            kappa_base=self.sticky_kappa,
            alpha=self.dirichlet_alpha,
            adaptive=self.adaptive_kappa
        )
        print(f"  Final states: {len(np.unique(states))}")
        
        print(f"→ Building graph ({scale_name})...")
        # CORREZIONE: passiamo anche le feature evento, gli indici temporali e i parametri audio
        G = build_transition_graph_v3_enhanced(
            states=states,
            durations=durations,
            event_feats=event_feats,
            event_idx=event_idx,
            sr=self.sr,
            hop_length=self.hop_length,
        )
        
        print(f"→ Computing metrics ({scale_name})...")
        metrics = compute_graph_metrics_v3_enhanced(G)
        state_summary = summarize_states_v3(states, G)
        
        return ScaleAnalysis(
            scale_name=scale_name,
            states=states,
            G=G,
            metrics=metrics,
            state_summary=state_summary,
            event_feats=event_feats,
            event_idx=event_idx,
            durations=durations
        )
    
    def run(self):
        """Esegue analisi completa V3."""
        
        print(f"\n{'='*60}")
        print(f"AudioComplexSystem V3")
        print(f"{'='*60}")
        print(f"File: {self.audio_path}")
        print(f"Multiscale: {self.multiscale}")
        
        # 1. Load audio
        print("\n[1/4] Loading audio...")
        self.y, self.sr = librosa.load(self.audio_path, sr=self.sr)
        duration = len(self.y) / self.sr
        print(f"  Duration: {duration:.2f} sec")
        
        # 2. Extract features
        print("\n[2/4] Extracting frame-level features (V3)...")
        self.frame_feats = extract_frame_features_v3(
            self.y, self.sr, self.hop_length
        )
        print(f"  Frame features: {self.frame_feats.shape}")
        
        # 3. Multiscale analysis
        print("\n[3/4] Event aggregation & analysis...")
        
        if self.multiscale:
            # Beat-level
            print("\n▸ BEAT-LEVEL ANALYSIS")
            beat_feats, beat_idx, beat_dur = beat_aggregate_features(
                self.frame_feats, self.y, self.sr, self.hop_length
            )
            print(f"  Events: {len(beat_feats)}")
            self.beat_analysis = self._analyze_scale(
                "beat", beat_feats, beat_idx, beat_dur
            )
            
            # Onset-level
            print("\n▸ ONSET-LEVEL ANALYSIS")
            onset_feats, onset_idx, onset_dur = onset_aggregate_features(
                self.frame_feats, self.y, self.sr, self.hop_length
            )
            print(f"  Events: {len(onset_feats)}")
            self.onset_analysis = self._analyze_scale(
                "onset", onset_feats, onset_idx, onset_dur
            )
        else:
            # Solo onset (default)
            onset_feats, onset_idx, onset_dur = onset_aggregate_features(
                self.frame_feats, self.y, self.sr, self.hop_length
            )
            print(f"  Events: {len(onset_feats)}")
            self.onset_analysis = self._analyze_scale(
                "onset", onset_feats, onset_idx, onset_dur
            )
        
        # 4. Multiscale comparison
        if self.multiscale:
            print("\n[4/4] Multiscale comparison...")
            self._compare_scales()
        
        print("\n" + "="*60)
        print("✓ Analysis complete!")
        print("="*60)
        
        return self.get_results()
    
    def _compare_scales(self):
        """V3: Confronta metriche tra beat e onset."""
        
        beat_m = self.beat_analysis.metrics
        onset_m = self.onset_analysis.metrics
        
        comparison = {}
        
        # Confronta metriche chiave
        for key in beat_m.keys():
            if key in onset_m:
                comparison[key] = {
                    "beat": beat_m[key],
                    "onset": onset_m[key],
                    "ratio": beat_m[key] / (onset_m[key] + EPS)
                }
        
        self.multiscale_comparison = comparison
        
        print("\n  Key metric ratios (beat/onset):")
        for key in ["num_nodes", "mean_node_entropy", "modularity", "small_worldness"]:
            if key in comparison:
                ratio = comparison[key]["ratio"]
                print(f"    {key:25s}: {ratio:.3f}")
    
    def get_results(self) -> Dict[str, Any]:
        """Restituisce tutti i risultati."""
        results = {
            "duration_sec": len(self.y) / self.sr,
            "multiscale": self.multiscale
        }
        
        if self.onset_analysis:
            results["onset"] = {
                "metrics": self.onset_analysis.metrics,
                "state_summary": self.onset_analysis.state_summary,
                "num_events": len(self.onset_analysis.states)
            }
        
        if self.beat_analysis:
            results["beat"] = {
                "metrics": self.beat_analysis.metrics,
                "state_summary": self.beat_analysis.state_summary,
                "num_events": len(self.beat_analysis.states)
            }
        
        if self.multiscale:
            results["multiscale_comparison"] = self.multiscale_comparison
        
        return results
    
    def print_summary(self):
        """Stampa riassunto leggibile."""
        
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        
        if self.onset_analysis:
            print("\n▸ ONSET-LEVEL")
            self._print_scale_summary(self.onset_analysis)
        
        if self.beat_analysis:
            print("\n▸ BEAT-LEVEL")
            self._print_scale_summary(self.beat_analysis)
        
        if self.multiscale:
            print("\n▸ MULTISCALE COMPARISON")
            print("\nMetric Ratios (beat/onset):")
            for key in ["num_nodes", "mean_node_entropy", "modularity", "small_worldness", "assortativity"]:
                if key in self.multiscale_comparison:
                    comp = self.multiscale_comparison[key]
                    print(f"  {key:25s}: {comp['ratio']:.3f} (beat={comp['beat']:.3f}, onset={comp['onset']:.3f})")
    
    def _print_scale_summary(self, analysis: ScaleAnalysis):
        """Stampa riassunto per una scala."""
        m = analysis.metrics
        s = analysis.state_summary
        
        print(f"\n  Events: {len(analysis.states)}")
        print(f"  States: {s['total_states']} total, {s['effective_states']} effective (99% coverage)")
        print(f"\n  Graph Structure:")
        print(f"    Nodes: {m['num_nodes']:.0f}, Edges: {m['num_edges']:.0f}")
        print(f"    Density: {m['density']:.4f}")
        print(f"    Clustering: {m['clustering_coefficient']:.4f}")
        print(f"\n  Complexity Metrics:")
        print(f"    Mean Node Entropy: {m['mean_node_entropy']:.4f}")
        print(f"    Degree Entropy: {m['degree_entropy']:.4f}")
        print(f"    Reciprocity: {m['reciprocity']:.4f}")
        print(f"\n  V3 Advanced Metrics:")
        print(f"    Assortativity: {m['assortativity']:.4f}")
        print(f"    Small-worldness: {m['small_worldness']:.4f}")
        print(f"    Modularity: {m['modularity']:.4f}")
        print(f"    Communities: {m['num_communities']:.0f}")
        print(f"    Mean Betweenness: {m['mean_betweenness']:.4f}")
        
        print(f"\n  Top 5 States:")
        for i, st in enumerate(s['top_states'][:5]):
            print(f"    {i+1}. State {st['state']:3d}: occ={st['occupancy']:.3f}, "
                  f"deg={st['degree']:2d}, between={st['betweenness']:.3f}")
    
    def export_results(self, output_path: str):
        """
        V3: Esporta risultati completi in formato JSON per analisi esterna.
        """
        import json
        
        results = self.get_results()
        
        # Aggiungi metadati
        results["metadata"] = {
            "version": "3.0",
            "audio_path": self.audio_path,
            "sr": self.sr,
            "hop_length": self.hop_length,
            "adaptive_kappa": self.adaptive_kappa
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✓ Results exported to: {output_path}")
    
    def export_graph(self, output_path: str, scale: str = "onset"):
        """
        V3: Esporta grafo in formato GraphML per visualizzazione (Gephi, Cytoscape).
        """
        if scale == "onset" and self.onset_analysis:
            G = self.onset_analysis.G
        elif scale == "beat" and self.beat_analysis:
            G = self.beat_analysis.G
        else:
            raise ValueError(f"Scale '{scale}' not available")
        
        export_graph_enhanced_with_colors(G, output_path, scale)
        print(f"\n✓ Graph exported to: {output_path}")


# ============================================
# USAGE EXAMPLE
# ============================================

if __name__ == "__main__":
    """
    Esempio di utilizzo V3
    """
    
    # Analisi completa multiscala
    system = AudioComplexSystemV3(
        audio_path="path/to/audio.wav",
        multiscale=True,
        adaptive_kappa=True
    )
    
    # Esegui analisi
    results = system.run()
    
    # Stampa riassunto
    system.print_summary()
    
    # Export per analisi esterna
    system.export_results("results_v3.json")
    system.export_graph("graph_onset.graphml", scale="onset")
    system.export_graph("graph_beat.graphml", scale="beat")
    
    print("\n✓ V3 Analysis Complete!")
    print("\nInterpretazione Cognitiva:")
    print("─────────────────────────")
    
    onset_m = results["onset"]["metrics"]
    
    print(f"\n• Entropia: {onset_m['mean_node_entropy']:.3f}")
    if onset_m['mean_node_entropy'] < 0.3:
        print("  → Musica altamente prevedibile e coerente (es. tonale, ripetitiva)")
    elif onset_m['mean_node_entropy'] > 0.7:
        print("  → Musica varia e imprevedibile (es. improvvisazione, elettronica)")
    else:
        print("  → Equilibrio tra varietà e coerenza")
    
    print(f"\n• Modularità: {onset_m['modularity']:.3f}")
    if onset_m['modularity'] > 0.4:
        print("  → Struttura a sezioni ben definite (es. ABAB, strofa-ritornello)")
    else:
        print("  → Struttura continua o attraverso-composta")
    
    print(f"\n• Small-worldness: {onset_m['small_worldness']:.3f}")
    if onset_m['small_worldness'] > 1.5:
        print("  → Network 'small-world': moduli locali + connessioni globali")
        print("  → Tipico di musica con temi ricorrenti e variazioni")
    
    print(f"\n• Assortatività: {onset_m['assortativity']:.3f}")
    if onset_m['assortativity'] > 0:
        print("  → Stati simili tendono a connettersi (coerenza tematica)")
    else:
        print("  → Transizioni tra stati molto diversi (contrasti)")
    
    print("\n" + "="*60)