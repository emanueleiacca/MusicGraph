import numpy as np
import pandas as pd
import librosa
import pretty_midi
import networkx as nx
import matplotlib.pyplot as plt
from utils.utils_Sota_Midi import *

from collections import defaultdict

def build_note_graph(chord_sequence):
    """
    Ricostruisce il grafo note → note esattamente come Di Marco et al.
    - nodi = note MIDI
    - archi = transizioni tra eventi consecutivi
    - peso = numero di occorrenze
    
    Ritorna un dict: graph[(i,j)] = weight
    """
    graph = defaultdict(int)

    for c1, c2 in zip(chord_sequence, chord_sequence[1:]):
        for n1 in c1:
            for n2 in c2:
                graph[(n1, n2)] += 1

    return graph

def graph_to_adjacency(graph):
    """
    Converte il dict {(i,j):w} in adjacency list:
    adj[i][j] = w
    """
    adj = defaultdict(dict)
    for (i,j), w in graph.items():
        adj[i][j] = w
    return adj

import math

def node_entropy(adj):
    entropies = []
    for i in adj:
        weights = list(adj[i].values())
        S = sum(weights)
        if S == 0:
            continue
        probs = [w/S for w in weights]
        
        H = -sum(p * math.log(p + 1e-12) for p in probs)
        H /= math.log(len(weights))  # normalizzazione [0,1]
        entropies.append(H)

    return sum(entropies)/len(entropies) if entropies else 0


def weighted_reciprocity(graph):
    W = sum(graph.values())
    W_recip = 0

    for (i,j), wij in graph.items():
        if (j,i) in graph:
            W_recip += min(wij, graph[(j,i)])

    r = W_recip / W if W > 0 else 0

    # no null model here yet (can add)
    return r


import heapq

def shortest_path(i, j, adj):
    """
    Dijkstra sul grafo pesato (pesato = w_ij)
    ma costo = w_ij per imitare "minor ripetizione = maggiore complessità"
    """
    pq = [(0, i)]
    visited = set()
    dist = {i: 0}

    while pq:
        d, u = heapq.heappop(pq)
        if u == j:
            return d
        if u in visited:
            continue
        visited.add(u)

        for v, w in adj[u].items():
            nd = d + w
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))

    return None


def global_efficiency(adj, weighted=True):
    nodes = list(adj.keys())
    if not nodes:
        return 0

    N = len(nodes)
    total = 0
    count = 0

    for i in nodes:
        for j in nodes:
            if i == j:
                continue
            d = shortest_path(i, j, adj)
            if d is not None and d > 0:
                total += 1/d
            count += 1

    return total / count if count > 0 else 0


import numpy as np

def build_interval_embedding(graph):
    """
    v[i] = numero di volte che il salto di n semitoni appare (0..11)
    Poi normalizzo come loro: ||v||2 = 1
    """
    v = np.zeros(12)

    for (n1,n2), w in graph.items():
        interval = abs(n2 - n1) % 12
        v[interval] += w

    # normalizzazione
    if np.linalg.norm(v) > 0:
        v = v / np.linalg.norm(v)

    return v

import umap

def umap_project(embeddings):
    reducer = umap.UMAP(n_components=2)
    X = reducer.fit_transform(embeddings)
    return X


# MIDI → pitch-class chord sequence

def midi_chord_sequence_fullpitch(midi_path, time_tol=1e-3):
    """
    From MIDI -> sequence of chords in *full MIDI pitch* space (0..127).
    Each chord is a tuple of pitches; consecutive duplicates merged.
    Follows the construction in Di Marco et al. (per instrument/channel).
    """
    pm = pretty_midi.PrettyMIDI(midi_path)

    chords_all = []

    for inst in pm.instruments:
        if inst.is_drum:
            continue

        # Collect notes for this instrument and sort by onset
        notes = sorted(inst.notes, key=lambda n: n.start)
        if not notes:
            continue

        time_slices = []
        current_time = None
        current_chord = []

        for n in notes:
            t = n.start
            p = n.pitch
            if current_time is None:
                current_time = t
                current_chord = [p]
            elif abs(t - current_time) <= time_tol:
                current_chord.append(p)
            else:
                # close previous slice (full pitches, no mod 12)
                chord = tuple(sorted(set(current_chord)))
                if len(chord) > 0:
                    time_slices.append(chord)
                current_time = t
                current_chord = [p]

        if current_chord:
            chord = tuple(sorted(set(current_chord)))
            if len(chord) > 0:
                time_slices.append(chord)

        # compress consecutive duplicates in this instrument
        prev = None
        for c in time_slices:
            if c != prev:
                chords_all.append(c)
                prev = c

    return chords_all

def process_midi(midi_path):
    # 1. chord sequence
    chords = midi_chord_sequence_fullpitch(midi_path)

    # 2. grafo note→note
    graph = build_note_graph(chords)

    # 3. adjacency
    adj = graph_to_adjacency(graph)

    # 4. metriche
    H = node_entropy(adj)
    R = weighted_reciprocity(graph)
    E = global_efficiency(adj)
    
    # 5. embedding intervalli
    v = build_interval_embedding(graph)

    return {
        "graph": graph,
        "adj": adj,
        "entropy": H,
        "reciprocity": R,
        "efficiency": E,
        "interval_embedding": v
    }

import pretty_midi
import random
from collections import defaultdict
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

# ---------- 1. NETWORK CONSTRUCTION (come nel paper) ----------

def build_note_graph_from_midi(midi_path):
    """
    Replica la 'Network construction' del paper:
    - per ogni strumento non-percussivo:
        * aggrega le note per tempo di inizio
        * costruisce una sequenza di accordi (senza duplicati consecutivi)
        * crea tutte le transizioni tra accordi successivi (bipartito completo)
    - unisce i contributi di tutti gli strumenti sommando i pesi
    - rimuove i self-loop w_xx (w_xx = 0)
    """
    pm = pretty_midi.PrettyMIDI(midi_path)
    graph = defaultdict(int)  # (pitch_i, pitch_j) -> weight

    for inst in pm.instruments:
        if inst.is_drum:
            continue  # ignoriamo il canale drums come nel paper

        # tempo -> lista di pitch per questo strumento
        time_to_pitches = defaultdict(list)
        for note in inst.notes:
            time_to_pitches[note.start].append(note.pitch)

        if not time_to_pitches:
            continue

        # costruiamo la sequenza di accordi (ordinata nel tempo, senza duplicati consecutivi)
        chords = []
        prev = None
        for t in sorted(time_to_pitches.keys()):
            chord = tuple(sorted(set(time_to_pitches[t])))
            if chord and chord != prev:
                chords.append(chord)
                prev = chord

        # transizioni tra accordi successivi (grafo bipartito completo)
        for c1, c2 in zip(chords, chords[1:]):
            for n1 in c1:
                for n2 in c2:
                    if n1 == n2:
                        continue  # rimozione self-loop w_xx = 0
                    graph[(n1, n2)] += 1

    return graph


def graph_to_adjacency(graph):
    """
    (i,j)->w  --->  adj[i][j] = w
    """
    adj = defaultdict(dict)
    for (i, j), w in graph.items():
        if w > 0:
            adj[i][j] = w
    return adj

# ---------- 2. NULL MODEL 1: rewiring, preserva OUT-DEGREE ----------

def null_model_rewire_preserve_outdegree(adj, avoid_self_loops=True):
    """
    Per ogni nodo i:
      - manteniamo lo stesso numero di archi uscenti (out-degree)
      - scegliamo nuovi target a caso tra tutti i nodi
      - i pesi non sono considerati (tutti = 1)
    Questo rispetta la descrizione del primo null model nel paper.
    """
    nodes = list(adj.keys())
    if not nodes:
        return defaultdict(dict)

    new_adj = defaultdict(dict)

    for i in nodes:
        k = len(adj[i])  # numero di archi uscenti da i
        for _ in range(k):
            while True:
                j = random.choice(nodes)
                if not (avoid_self_loops and j == i):
                    break
            new_adj[i][j] = 1  # pesi ignorati nel rewiring

    return new_adj


# ---------- 3. NULL MODEL 2: local weight shuffling ----------

def null_model_weight_shuffle(adj):
    """
    Secondo null model del paper:
      - stessa struttura (stessi archi)
      - per ogni nodo, si permutano i pesi degli archi uscenti
    """
    new_adj = defaultdict(dict)

    for i in adj:
        targets = list(adj[i].keys())
        weights = list(adj[i].values())
        random.shuffle(weights)
        for t, w in zip(targets, weights):
            new_adj[i][t] = w

    return new_adj

# ---------- 4. VISUALIZZAZIONE IN STILE FIG. 5 ----------

def visualize_graph(adj, title="Graph", pos=None):
    """
    - node size ∝ degree (in+out)
    - edge alpha ∝ peso normalizzato
    - layout: Kamada-Kawai (non specificato nel paper, scelta esplicita)
    """
    G = nx.DiGraph()
    for i in adj:
        for j, w in adj[i].items():
            G.add_edge(i, j, weight=w)

    if pos is None:
        pos = nx.kamada_kawai_layout(G)

    degrees = dict(G.degree())
    node_sizes = [degrees[n] * 40 for n in G.nodes()]  # scala regolabile

    weights = np.array([G[u][v]["weight"] for u, v in G.edges()])
    max_w = weights.max() if len(weights) > 0 else 1.0
    alphas = weights / max_w

    plt.figure(figsize=(9, 7))

    # archi
    for (u, v), alpha in zip(G.edges(), alphas):
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=[(u, v)],
            width=1.5,
            alpha=float(alpha) * 0.9,
            edge_color="black",
            arrows=False,  # in Fig.5 non si vedono chiaramente frecce
        )

    # nodi
    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=node_sizes,
        node_color="orange",
        edgecolors="black",
        linewidths=0.5,
    )

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    return G, pos

import math
import heapq

# ---------- METRICHE DI BASE ----------

def basic_stats(adj):
    """
    Ritorna:
      - num_vertices = |V|
      - num_edges    = |E|
      - density      = |E| / (|V| * (|V| - 1))
    """
    nodes = set(adj.keys())
    for i in adj:
        nodes.update(adj[i].keys())
    V = len(nodes)
    E = sum(len(adj[i]) for i in adj)
    density = E / (V * (V - 1)) if V > 1 else 0.0
    return V, E, density


def mean_node_entropy(adj):
    entropies = []

    for i in adj:
        weights = list(adj[i].values())
        k = len(weights)

        if k == 0:
            continue  # nessuna uscita → non contribuisce
        if k == 1:
            entropies.append(0.0)  # entropia = 0 per definizione
            continue

        S = sum(weights)
        probs = [w / S for w in weights]

        H = -sum(p * math.log(p + 1e-12) for p in probs)
        H /= math.log(k)  # normalizzazione
        entropies.append(H)

    return sum(entropies) / len(entropies) if entropies else 0.0


def weighted_reciprocity_r(graph_dict):
    """
    r = W<-> / W  (weighted reciprocity "semplice")
    dove:
      - W  = somma di tutti i pesi
      - W<-> = somma dei min(w_ij, w_ji) su tutte le coppie reciproche
    graph_dict: {(i,j): w}
    """
    W = sum(graph_dict.values())
    if W == 0:
        return 0.0

    W_recip = 0
    seen_pairs = set()

    for (i, j), wij in graph_dict.items():
        if (j, i) in graph_dict and (j, i) not in seen_pairs:
            wji = graph_dict[(j, i)]
            W_recip += min(wij, wji)
            seen_pairs.add((i, j))
            seen_pairs.add((j, i))

    return W_recip / W


# ---------- GLOBAL EFFICIENCY (unweighted & weighted) ----------

def all_pairs_shortest_paths_unweighted(adj):
    """
    BFS da ogni nodo, costo di ogni arco = 1.
    Ritorna dict dists[i][j] = distanza in passi (o None se non raggiungibile).
    """
    nodes = set(adj.keys())
    for i in adj:
        nodes.update(adj[i].keys())
    nodes = list(nodes)

    dists = {i: {} for i in nodes}

    for s in nodes:
        # BFS
        queue = [s]
        dists[s][s] = 0
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in adj.get(u, {}):
                if v not in dists[s]:
                    dists[s][v] = dists[s][u] + 1
                    queue.append(v)

    return dists


def all_pairs_shortest_paths_weighted(adj):
    """
    Dijkstra da ogni nodo, costo = peso dell'arco (w_ij).
    Ritorna dict dists[i][j] = distanza (o None se non raggiungibile).
    """
    nodes = set(adj.keys())
    for i in adj:
        nodes.update(adj[i].keys())
    nodes = list(nodes)

    dists = {}

    for s in nodes:
        dist = {s: 0}
        pq = [(0, s)]
        visited = set()

        while pq:
            d, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)

            for v, w in adj.get(u, {}).items():
                nd = d + w
                if v not in dist or nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))

        dists[s] = dist

    return dists


def global_efficiency_from_dists(dists):
    """
    Implementa Eq. (2) del paper:
    E = (1 / (N(N-1))) * sum_{i!=j} 1/d_ij
    usando un dict dists[i][j] (solo j raggiungibili).
    """
    nodes = list(dists.keys())
    N = len(nodes)
    if N <= 1:
        return 0.0

    total = 0.0
    count = 0

    for i in nodes:
        for j in nodes:
            if i == j:
                continue
            d = dists[i].get(j, None)
            if d is not None and d > 0:
                total += 1.0 / d
            count += 1

    return total / count if count > 0 else 0.0

def compute_all_metrics(midi_path, adj=None, graph_dict=None, label=""):
    """
    Se adj e graph_dict non sono passati, costruisce rete dal MIDI.
    Ritorna un dict con tutte le metriche principali.
    """
    if adj is None or graph_dict is None:
        graph_dict = build_note_graph_from_midi(midi_path)
        adj = graph_to_adjacency(graph_dict)

    # base stats
    V, E, density = basic_stats(adj)

    # entropy
    H = mean_node_entropy(adj)

    # reciprocity (semplice r)
    r_w = weighted_reciprocity_r(graph_dict)

    # efficiency unweighted
    dists_unw = all_pairs_shortest_paths_unweighted(adj)
    E_unw = global_efficiency_from_dists(dists_unw)

    # efficiency weighted
    dists_w = all_pairs_shortest_paths_weighted(adj)
    E_w = global_efficiency_from_dists(dists_w)

    return {
        "label": label,
        "V": V,
        "E": E,
        "density": density,
        "mean_node_entropy": H,
        "weighted_reciprocity_r": r_w,
        "efficiency_unweighted": E_unw,
        "efficiency_weighted": E_w,
    }

# --- stampa confronto stile tabella ---

def print_metrics(m):
    print(f"\n=== {m['label']} ===")
    print(f"|V|                     = {m['V']}")
    print(f"|E|                     = {m['E']}")
    print(f"density                 = {m['density']:.4f}")
    print(f"mean node entropy       = {m['mean_node_entropy']:.4f}")
    print(f"weighted reciprocity r  = {m['weighted_reciprocity_r']:.4f}")
    print(f"efficiency (unweighted) = {m['efficiency_unweighted']:.4f}")
    print(f"efficiency (weighted)   = {m['efficiency_weighted']:.4f}")
