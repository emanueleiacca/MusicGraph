# %%
"""
RECUP - Clean Pipeline (single source of truth)
WAV -> OpenL3 -> Discretize -> Transition Network -> Metrics

Basato sulle ultime versioni presenti nel tuo notebook:
- load_wav + OpenL3Extractor (multiscale fast/slow + concat/avg + chunking + PCA + smoothing)  :contentReference[oaicite:3]{index=3}
- StickyHDPHMM_Pyro con pyro.markov fix  :contentReference[oaicite:4]{index=4}
- MusicTransitionNetwork + NetworkAnalyzer (paper-like + null models)  
"""

from __future__ import annotations

import os
import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple, List

# -------------------------
# 0) Audio loading
# -------------------------
import soundfile as sf
import librosa

def load_wav(
    path: str,
    target_sr: int = 48000,
    mono: bool = True,
    normalize: bool = True,
    dtype: str = "float32",
) -> Tuple[np.ndarray, int]:
    y, sr = sf.read(path, always_2d=True)  # (n, ch)
    y = y.astype(np.float32)

    if mono:
        y = np.mean(y, axis=1)
    else:
        y = y.T

    if sr != target_sr:
        if mono:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="kaiser_best")
        else:
            y = np.stack(
                [librosa.resample(yc, orig_sr=sr, target_sr=target_sr, res_type="kaiser_best") for yc in y],
                axis=0,
            )
        sr = target_sr

    if mono and normalize:
        peak = np.max(np.abs(y)) + 1e-12
        y = (0.99 * y / peak).astype(dtype)

    return y, sr


# -------------------------
# 1) OpenL3 extraction
# -------------------------
import openl3
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize as sk_l2normalize

@dataclass
class OpenL3Config:
    input_sr: int = 48000
    content_type: str = "music"
    embedding_size: int = 512

    hop_fast: float = 0.10
    hop_slow: float = 0.50
    fuse_multiscale: str = "concat"   # "concat" or "avg"

    smooth_seconds: float = 0.40
    l2_normalize: bool = True
    pca_dim: int = 128
    pca_whiten: bool = True

    chunk_seconds: float = 300.0
    chunk_overlap: float = 2.0

def _l2norm(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)

def _smooth_time(X: np.ndarray, frame_rate: float, smooth_seconds: float) -> np.ndarray:
    if smooth_seconds <= 0:
        return X
    win = int(round(smooth_seconds * frame_rate))
    if win <= 1:
        return X
    kernel = np.ones(win, dtype=np.float32) / win
    Xs = np.empty_like(X)
    for d in range(X.shape[1]):
        Xs[:, d] = np.convolve(X[:, d], kernel, mode="same")
    return Xs

class OpenL3Extractor:
    def __init__(self, cfg: OpenL3Config):
        self.cfg = cfg
        self.model = openl3.models.load_audio_embedding_model(
            input_repr="mel256",
            content_type=cfg.content_type,
            embedding_size=cfg.embedding_size,
        )
        self.pca: Optional[PCA] = None

    def _embed_one(self, y: np.ndarray, sr: int, hop: float) -> Tuple[np.ndarray, np.ndarray]:
        emb, ts = openl3.get_audio_embedding(
            y, sr, model=self.model,
            hop_size=hop, center=True, verbose=0
        )
        return emb.astype(np.float32), ts.astype(np.float32)

    def _chunk_iter(self, y: np.ndarray, sr: int):
        L = len(y)
        chunk = int(self.cfg.chunk_seconds * sr)
        ov = int(self.cfg.chunk_overlap * sr)
        if chunk <= 0 or chunk >= L:
            yield 0, y
            return
        start = 0
        while start < L:
            end = min(L, start + chunk)
            end_ext = min(L, end + ov)
            yield start, y[start:end_ext]
            start = end

    def extract(self, y: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        assert sr == self.cfg.input_sr, f"sr deve essere {self.cfg.input_sr}, trovato {sr}"

        E_fast_all, T_fast_all = [], []
        E_slow_all, T_slow_all = [], []

        for offset_samples, ych in self._chunk_iter(y, sr):
            offset_sec = offset_samples / sr

            ef, tf = self._embed_one(ych, sr, self.cfg.hop_fast)
            es, ts = self._embed_one(ych, sr, self.cfg.hop_slow)

            tf = tf + offset_sec
            ts = ts + offset_sec

            end_core = (offset_samples + min(int(self.cfg.chunk_seconds * sr), len(ych))) / sr
            mask_f = tf < (end_core + 1e-6)
            mask_s = ts < (end_core + 1e-6)

            E_fast_all.append(ef[mask_f])
            T_fast_all.append(tf[mask_f])

            E_slow_all.append(es[mask_s])
            T_slow_all.append(ts[mask_s])

        E_fast = np.vstack(E_fast_all)
        T_fast = np.concatenate(T_fast_all)

        E_slow = np.vstack(E_slow_all)
        T_slow = np.concatenate(T_slow_all)

        # align slow -> fast (nearest)
        idx = np.searchsorted(T_slow, T_fast, side="left")
        idx = np.clip(idx, 0, len(T_slow) - 1)
        idxm1 = np.clip(idx - 1, 0, len(T_slow) - 1)
        choose_m1 = (np.abs(T_slow[idxm1] - T_fast) < np.abs(T_slow[idx] - T_fast))
        idx = np.where(choose_m1, idxm1, idx)
        E_slow_aligned = E_slow[idx]

        if self.cfg.fuse_multiscale == "concat":
            E = np.concatenate([E_fast, E_slow_aligned], axis=1)
        elif self.cfg.fuse_multiscale == "avg":
            E = 0.5 * (E_fast + E_slow_aligned)
        else:
            E = E_fast

        # smoothing (timeline = hop_fast)
        frame_rate = 1.0 / self.cfg.hop_fast
        E = _smooth_time(E, frame_rate=frame_rate, smooth_seconds=self.cfg.smooth_seconds)

        if self.cfg.l2_normalize:
            E = _l2norm(E)

        # PCA fit once
        if self.cfg.pca_dim and self.cfg.pca_dim < E.shape[1]:
            if self.pca is None:
                self.pca = PCA(
                    n_components=self.cfg.pca_dim,
                    whiten=self.cfg.pca_whiten,
                    random_state=0
                )
                E = self.pca.fit_transform(E).astype(np.float32)
            else:
                E = self.pca.transform(E).astype(np.float32)

            if self.cfg.l2_normalize:
                E = _l2norm(E)

        return {
            "embeddings": E,
            "timestamps": T_fast.astype(np.float32),
            "duration": float(len(y) / sr),
        }


# -------------------------
# 2) Discretization
#    - primary: Sticky HDP-HMM (Pyro)
#    - fallback: KMeans
# -------------------------
import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, TraceEnum_ELBO
from pyro.optim import ClippedAdam
from pyro.infer.autoguide import AutoNormal
from pyro import poutine

def stick_breaking(v: torch.Tensor) -> torch.Tensor:
    one_minus_v = (1.0 - v).clamp(1e-8, 1.0)
    cp = torch.cumprod(one_minus_v, dim=-1)
    prod_before = torch.cat([torch.ones(1, device=v.device), cp[:-1]], dim=0)
    beta_head = v * prod_before
    beta_last = cp[-1].unsqueeze(0)
    beta = torch.cat([beta_head, beta_last], dim=0)
    return beta / beta.sum()

class StickyHDPHMM_Pyro:
    """
    Versione con FIX pyro.markov per non far crescere la dimensione enum con T. :contentReference[oaicite:6]{index=6}
    """
    def __init__(
        self,
        Kmax=128,
        alpha=1.0,
        gamma=10.0,
        kappa=50.0,
        loc_scale=1.0,
        scale_prior=1.0,
        lr=2e-2,
        num_steps=2500,
        seed=0,
        device="cpu",
    ):
        self.Kmax = int(Kmax)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.kappa = float(kappa)
        self.loc_scale = float(loc_scale)
        self.scale_prior = float(scale_prior)
        self.lr = float(lr)
        self.num_steps = int(num_steps)
        self.seed = int(seed)
        self.device = torch.device(device)

        self.guide = None
        self.svi = None
        self.params_ = None

    def model(self, x: torch.Tensor):
        T, D = x.shape
        K = self.Kmax

        v = pyro.sample(
            "v",
            dist.Beta(
                torch.ones(K - 1, device=self.device),
                torch.full((K - 1,), self.gamma, device=self.device),
            ).to_event(1),
        )
        beta = stick_breaking(v)  # (K,)

        base = self.alpha * beta
        eye = torch.eye(K, device=self.device)
        conc = base.unsqueeze(0).expand(K, K) + self.kappa * eye
        pi = pyro.sample("pi", dist.Dirichlet(conc).to_event(1))  # (K,K)

        loc = pyro.sample(
            "loc",
            dist.Normal(
                torch.zeros(K, D, device=self.device),
                torch.full((K, D), self.loc_scale, device=self.device),
            ).to_event(2),
        )
        scale = pyro.sample(
            "scale",
            dist.HalfCauchy(torch.full((K, D), self.scale_prior, device=self.device)).to_event(2),
        )

        z_prev = pyro.sample("z_0", dist.Categorical(beta), infer={"enumerate": "parallel"})
        pyro.sample("x_0", dist.Normal(loc[z_prev], scale[z_prev]).to_event(1), obs=x[0])

        # FIX: pyro.markov
        for t in pyro.markov(range(1, T)):
            z_t = pyro.sample(f"z_{t}", dist.Categorical(pi[z_prev]), infer={"enumerate": "parallel"})
            pyro.sample(f"x_{t}", dist.Normal(loc[z_t], scale[z_t]).to_event(1), obs=x[t])
            z_prev = z_t

    def fit(self, X: np.ndarray):
        pyro.set_rng_seed(self.seed)
        pyro.clear_param_store()

        x = torch.tensor(X, dtype=torch.float32, device=self.device)

        self.guide = AutoNormal(poutine.block(self.model, expose=["v", "pi", "loc", "scale"]))

        optim = ClippedAdam({"lr": self.lr, "clip_norm": 10.0})
        elbo = TraceEnum_ELBO(max_plate_nesting=0)
        self.svi = SVI(self.model, self.guide, optim, loss=elbo)

        losses = []
        for step in range(self.num_steps):
            loss = self.svi.step(x)
            losses.append(float(loss))
            if (step + 1) % 250 == 0:
                print(f"[HMM] step {step+1}/{self.num_steps}  loss/frame={loss/len(X):.4f}")

        med = self.guide.median()
        v = med["v"].detach()
        beta = stick_breaking(v).detach()
        self.params_ = {
            "beta": beta,
            "pi": med["pi"].detach(),
            "loc": med["loc"].detach(),
            "scale": med["scale"].detach().clamp(1e-4, 1e6),
            "losses": np.array(losses, dtype=np.float32),
        }
        return self.params_

    @torch.no_grad()
    def viterbi(self, X: np.ndarray) -> np.ndarray:
        assert self.params_ is not None, "fit() first"
        x = torch.tensor(X, dtype=torch.float32, device=self.device)
        T, _ = x.shape
        K = self.Kmax

        beta = self.params_["beta"]
        pi = self.params_["pi"]
        loc = self.params_["loc"]
        scale = self.params_["scale"]

        log_emit = dist.Normal(loc.unsqueeze(0), scale.unsqueeze(0)).log_prob(x.unsqueeze(1)).sum(-1)  # (T,K)
        log_beta = torch.log(beta.clamp(1e-12))
        log_pi = torch.log(pi.clamp(1e-12))

        delta = torch.empty((T, K), device=self.device)
        psi = torch.empty((T, K), dtype=torch.long, device=self.device)

        delta[0] = log_beta + log_emit[0]
        psi[0].fill_(0)

        for t in range(1, T):
            scores = delta[t-1].unsqueeze(1) + log_pi
            best_prev, best_idx = scores.max(dim=0)
            delta[t] = best_prev + log_emit[t]
            psi[t] = best_idx

        z = torch.empty(T, dtype=torch.long, device=self.device)
        z[T-1] = torch.argmax(delta[T-1])
        for t in range(T-2, -1, -1):
            z[t] = psi[t+1, z[t+1]]

        return z.cpu().numpy().astype(int)

def segments_from_labels(z: np.ndarray, t: np.ndarray) -> List[Dict[str, Any]]:
    segs = []
    if len(z) == 0:
        return segs
    start = 0
    for i in range(1, len(z)):
        if z[i] != z[i-1]:
            segs.append({
                "start_time": float(t[start]),
                "end_time": float(t[i-1]),
                "state": int(z[start]),
                "duration": float(max(0.0, t[i-1] - t[start])),
                "length": int(i - start),
            })
            start = i
    segs.append({
        "start_time": float(t[start]),
        "end_time": float(t[-1]),
        "state": int(z[start]),
        "duration": float(max(0.0, t[-1] - t[start])),
        "length": int(len(z) - start),
    })
    return segs


# Fallback semplice (se Pyro ti dà noie o vuoi speed)
from sklearn.cluster import KMeans

def discretize_kmeans(X: np.ndarray, n_states: int = 20, seed: int = 0) -> np.ndarray:
    km = KMeans(n_clusters=n_states, random_state=seed, n_init="auto")
    return km.fit_predict(X).astype(int)


# -------------------------
# 3) Network construction + analysis
# -------------------------
import networkx as nx
import random
import matplotlib.pyplot as plt
from typing import Any

@dataclass
class NetworkConfig:
    directed: bool = True
    weighted: bool = True
    include_self_loops: bool = True
    min_transition_count: int = 1
    weight_threshold: float = 0.01

class MusicTransitionNetwork:
    def __init__(self, config: Optional[NetworkConfig] = None):
        self.config = config or NetworkConfig()
        self.graph: Optional[nx.DiGraph] = None
        self.transition_matrix: Optional[np.ndarray] = None
        self.transition_counts: Optional[np.ndarray] = None
        self.n_states: Optional[int] = None

    def build_from_sequence(
        self,
        state_sequence: np.ndarray,
        features: Optional[np.ndarray] = None,
        timestamps: Optional[np.ndarray] = None
    ) -> nx.DiGraph:
        self.n_states = int(len(np.unique(state_sequence)))

        self.graph = nx.DiGraph() if self.config.directed else nx.Graph()
        self.graph.add_nodes_from(range(self.n_states))

        self._compute_transition_matrix(state_sequence)
        self._add_edges()

        if features is not None:
            self._add_node_features(features, state_sequence)
        if timestamps is not None:
            self._add_temporal_attributes(timestamps, state_sequence)

        print(f"[NET] Grafo: {self.graph.number_of_nodes()} nodi, {self.graph.number_of_edges()} archi")
        return self.graph

    def _compute_transition_matrix(self, state_sequence: np.ndarray):
        K = self.n_states
        counts = np.zeros((K, K), dtype=np.float64)
        for i in range(len(state_sequence) - 1):
            counts[state_sequence[i], state_sequence[i + 1]] += 1.0
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        self.transition_counts = counts
        self.transition_matrix = counts / row_sums

    def _add_edges(self):
        assert self.graph is not None
        K = self.n_states
        for i in range(K):
            for j in range(K):
                count = float(self.transition_counts[i, j])
                prob = float(self.transition_matrix[i, j])

                if count < self.config.min_transition_count:
                    continue
                if prob < self.config.weight_threshold:
                    continue
                if (i == j) and (not self.config.include_self_loops):
                    continue

                if self.config.weighted:
                    eps = 1e-12
                    p = min(max(prob, eps), 1.0)
                    dist = float(-np.log(p))
                    self.graph.add_edge(i, j, weight=prob, distance=dist, count=int(count))
                else:
                    self.graph.add_edge(i, j, count=int(count))

    def _add_node_features(self, features: np.ndarray, state_sequence: np.ndarray):
        assert self.graph is not None
        for s in range(self.n_states):
            mask = (state_sequence == s)
            if np.any(mask):
                proto = np.mean(features[mask], axis=0)
                var = float(np.mean(np.var(features[mask], axis=0)))
                occ = int(np.sum(mask))
                self.graph.nodes[s]["prototype"] = proto
                self.graph.nodes[s]["variance"] = var
                self.graph.nodes[s]["occurrences"] = occ

    def _add_temporal_attributes(self, timestamps: np.ndarray, state_sequence: np.ndarray):
        assert self.graph is not None
        changes = np.where(np.diff(state_sequence) != 0)[0] + 1
        boundaries = np.concatenate([[0], changes, [len(state_sequence)]])
        durations = {s: [] for s in range(self.n_states)}

        for i in range(len(boundaries) - 1):
            a, b = boundaries[i], boundaries[i + 1]
            s = int(state_sequence[a])
            dur = float(timestamps[b - 1] - timestamps[a])
            durations[s].append(dur)

        for s in range(self.n_states):
            if durations[s]:
                self.graph.nodes[s]["mean_duration"] = float(np.mean(durations[s]))
                self.graph.nodes[s]["total_duration"] = float(np.sum(durations[s]))
            else:
                self.graph.nodes[s]["mean_duration"] = 0.0
                self.graph.nodes[s]["total_duration"] = 0.0


# ----- Analyzer (paper-like) -----
def _node_out_entropy(graph: nx.DiGraph, node: int, weight_key: str = "weight") -> float:
    out_edges = list(graph.out_edges(node, data=True))
    if not out_edges:
        return 0.0
    w = np.array([edata.get(weight_key, 1.0) for _, _, edata in out_edges], dtype=float)
    s = w.sum()
    if s <= 0:
        return 0.0
    p = w / s
    return float(-np.sum(p * np.log(p + 1e-12)))

def _node_out_entropy_normalized(graph: nx.DiGraph, node: int, weight_key: str = "weight") -> float:
    out_edges = list(graph.out_edges(node, data=True))
    k = len(out_edges)
    if k <= 1:
        return 0.0
    H = _node_out_entropy(graph, node, weight_key=weight_key)
    return float(H / np.log(k + 1e-12))

def global_efficiency_unweighted_directed(graph: nx.DiGraph) -> float:
    nodes = list(graph.nodes())
    n = len(nodes)
    if n <= 1:
        return 0.0
    total = 0.0
    for s in nodes:
        lengths = nx.single_source_shortest_path_length(graph, s)
        for t in nodes:
            if t == s:
                continue
            d = lengths.get(t, None)
            if d is None or d <= 0:
                continue
            total += 1.0 / d
    return float(total / (n * (n - 1)))

def global_efficiency_weighted_cost(graph: nx.DiGraph, cost_key: str = "distance") -> float:
    nodes = list(graph.nodes())
    n = len(nodes)
    if n <= 1:
        return 0.0
    total = 0.0
    for s in nodes:
        lengths = nx.single_source_dijkstra_path_length(graph, s, weight=cost_key)
        for t in nodes:
            if t == s:
                continue
            d = lengths.get(t, None)
            if d is None or d <= 0:
                continue
            total += 1.0 / d
    return float(total / (n * (n - 1)))

def weighted_reciprocity_total(graph: nx.DiGraph, weight_key: str = "count") -> float:
    W = 0.0
    for _, _, edata in graph.edges(data=True):
        W += float(edata.get(weight_key, 1.0))
    if W <= 0:
        return 0.0

    Wrec = 0.0
    for u, v in graph.edges():
        if graph.has_edge(v, u):
            w_uv = float(graph[u][v].get(weight_key, 1.0))
            w_vu = float(graph[v][u].get(weight_key, 1.0))
            Wrec += min(w_uv, w_vu)

    return float(Wrec / W)

def reciprocity_binary(graph: nx.DiGraph) -> float:
    m = graph.number_of_edges()
    if m == 0:
        return 0.0
    rec = 0
    for u, v in graph.edges():
        if graph.has_edge(v, u):
            rec += 1
    return float(rec / m)

def reciprocity_corrected(graph: nx.DiGraph) -> float:
    a = nx.density(graph)
    r = reciprocity_binary(graph)
    if abs(1.0 - a) < 1e-12:
        return 0.0
    return float((r - a) / (1.0 - a))

def null_model_rewire_preserve_outdegree(graph: nx.DiGraph, seed: Optional[int] = None) -> nx.DiGraph:
    rng = random.Random(seed)
    nodes = list(graph.nodes())
    out_deg = dict(graph.out_degree())

    H = nx.DiGraph()
    H.add_nodes_from(nodes)

    for u in nodes:
        k = out_deg.get(u, 0)
        if k <= 0:
            continue
        candidates = [v for v in nodes if v != u]
        chosen = set()
        attempts = 0
        while len(chosen) < k and attempts < 50 * k:
            v = rng.choice(candidates)
            if v in chosen:
                attempts += 1
                continue
            chosen.add(v)
            attempts += 1
        for v in chosen:
            H.add_edge(u, v)
    return H

def null_model_shuffle_outgoing_weights(
    graph: nx.DiGraph,
    weight_key: str = "count",
    seed: Optional[int] = None
) -> nx.DiGraph:
    rng = random.Random(seed)
    H = graph.copy()
    for u in H.nodes():
        out_edges = list(H.out_edges(u, data=True))
        if len(out_edges) <= 1:
            continue
        weights = [edata.get(weight_key, 1.0) for _, _, edata in out_edges]
        rng.shuffle(weights)
        for idx, (_, _, edata) in enumerate(out_edges):
            edata[weight_key] = weights[idx]
    return H

def network_entropy_pagerank(graph: nx.DiGraph, prob_key: str = "weight", alpha: float = 0.05) -> float:
    nodes = list(graph.nodes())
    n = len(nodes)
    if n <= 1:
        return 0.0

    alpha_pr = 1.0 - alpha
    try:
        pi = nx.pagerank(graph, alpha=alpha_pr, weight=prob_key)
    except Exception:
        pi = {u: 1.0 / n for u in nodes}

    H_total = 0.0
    for i in nodes:
        out_edges = list(graph.out_edges(i, data=True))
        if not out_edges:
            continue
        w = np.array([float(edata.get(prob_key, 0.0)) for _, _, edata in out_edges], dtype=float)
        s = w.sum()
        if s <= 0:
            continue
        p = w / s
        Hi = float(-np.sum(p * np.log(p + 1e-12)))
        H_total += float(pi.get(i, 0.0)) * Hi

    return float(H_total)

class NetworkAnalyzer:
    def __init__(self, graph: nx.DiGraph, null_seed: int = 42):
        self.graph = graph
        self.metrics: Dict[str, Any] = {}
        self.null_seed = null_seed

    def compute_all_metrics(self, compute_nulls: bool = True) -> Dict[str, Any]:
        self.metrics = {}
        self.metrics.update(self._basic_metrics())
        self.metrics.update(self._centrality_metrics())
        self.metrics.update(self._community_metrics())
        self.metrics.update(self._entropy_metrics())
        self.metrics.update(self._efficiency_metrics())
        self.metrics.update(self._network_entropy_metrics())
        if compute_nulls:
            self.metrics.update(self._null_model_metrics())
        self.metrics.update(self._path_metrics_cost())
        return self.metrics

    def _basic_metrics(self) -> Dict[str, Any]:
        return {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "density": nx.density(self.graph),
            "avg_clustering_undirected": nx.average_clustering(self.graph.to_undirected()) if self.graph.number_of_nodes() > 1 else 0.0,
        }

    def _centrality_metrics(self) -> Dict[str, Any]:
        in_degree = dict(self.graph.in_degree())
        out_degree = dict(self.graph.out_degree())
        try:
            betweenness = nx.betweenness_centrality(self.graph, weight="distance")
        except Exception:
            betweenness = nx.betweenness_centrality(self.graph, weight=None)

        hub = max(betweenness, key=betweenness.get) if betweenness else None
        return {
            "max_in_degree": max(in_degree.values()) if in_degree else 0,
            "max_out_degree": max(out_degree.values()) if out_degree else 0,
            "avg_in_degree": float(np.mean(list(in_degree.values()))) if in_degree else 0.0,
            "avg_out_degree": float(np.mean(list(out_degree.values()))) if out_degree else 0.0,
            "max_betweenness": max(betweenness.values()) if betweenness else 0.0,
            "hub_node": hub,
            "in_degree_dist": in_degree,
            "betweenness_dist": betweenness,
        }

    def _community_metrics(self) -> Dict[str, Any]:
        G_undirected = self.graph.to_undirected()
        try:
            import community as community_louvain
            communities = community_louvain.best_partition(G_undirected)
            modularity = community_louvain.modularity(communities, G_undirected)
            n_communities = len(set(communities.values()))
        except Exception:
            communities_gen = nx.community.greedy_modularity_communities(G_undirected)
            communities = {node: i for i, comm in enumerate(communities_gen) for node in comm}
            modularity = nx.community.modularity(G_undirected, communities_gen)
            n_communities = len(communities_gen)

        return {
            "modularity": float(modularity),
            "num_communities": int(n_communities),
            "communities": communities,
        }

    def _entropy_metrics(self) -> Dict[str, Any]:
        H = []
        Hn = []
        for node in self.graph.nodes():
            H.append(_node_out_entropy(self.graph, node, weight_key="weight"))
            Hn.append(_node_out_entropy_normalized(self.graph, node, weight_key="weight"))
        return {
            "mean_node_entropy": float(np.mean(H)) if H else 0.0,
            "std_node_entropy": float(np.std(H)) if H else 0.0,
            "mean_node_entropy_norm": float(np.mean(Hn)) if Hn else 0.0,
        }

    def _efficiency_metrics(self) -> Dict[str, Any]:
        return {
            "efficiency": float(global_efficiency_unweighted_directed(self.graph)),
            "weighted_efficiency": float(global_efficiency_weighted_cost(self.graph, cost_key="distance")),
        }

    def _network_entropy_metrics(self) -> Dict[str, Any]:
        return {"network_entropy": float(network_entropy_pagerank(self.graph, prob_key="weight", alpha=0.05))}

    def _reciprocity_metrics(self) -> Dict[str, Any]:
        r_bin = reciprocity_binary(self.graph)
        rho = reciprocity_corrected(self.graph)
        r_w = weighted_reciprocity_total(self.graph, weight_key="count") if self.graph.number_of_edges() > 0 else 0.0
        return {
            "reciprocity_r": float(r_bin),
            "reciprocity_rho": float(rho),
            "weighted_reciprocity_r": float(r_w),
        }

    def _null_model_metrics(self) -> Dict[str, Any]:
        out = {}
        out.update(self._reciprocity_metrics())

        G_rewire = null_model_rewire_preserve_outdegree(self.graph, seed=self.null_seed)
        out["efficiency_null_rewire"] = float(global_efficiency_unweighted_directed(G_rewire))

        # weighted_efficiency_null_rewire: riassegna costi campionati dai reali
        real_costs = [float(edata.get("distance", 1.0)) for _, _, edata in self.graph.edges(data=True)]
        if len(real_costs) > 0 and G_rewire.number_of_edges() > 0:
            rng = random.Random(self.null_seed)
            sampled = [rng.choice(real_costs) for _ in range(G_rewire.number_of_edges())]
            for idx, (u, v) in enumerate(G_rewire.edges()):
                G_rewire[u][v]["distance"] = float(sampled[idx])
            out["weighted_efficiency_null_rewire"] = float(global_efficiency_weighted_cost(G_rewire, cost_key="distance"))
        else:
            out["weighted_efficiency_null_rewire"] = 0.0

        G_shuffle = null_model_shuffle_outgoing_weights(self.graph, weight_key="count", seed=self.null_seed)
        r_w_null = weighted_reciprocity_total(G_shuffle, weight_key="count") if G_shuffle.number_of_edges() > 0 else 0.0
        out["weighted_reciprocity_r_null_shuffle"] = float(r_w_null)

        r_w_real = out["weighted_reciprocity_r"]
        out["weighted_reciprocity_rho_w"] = float((r_w_real - r_w_null) / (1.0 - r_w_null)) if abs(1.0 - r_w_null) >= 1e-12 else 0.0
        return out

    def _path_metrics_cost(self) -> Dict[str, Any]:
        if self.graph.number_of_nodes() == 0:
            return {"avg_path_cost": 0.0, "diameter_unweighted": 0, "largest_scc_size": 0}

        if nx.is_strongly_connected(self.graph):
            Gcc = self.graph
        else:
            Gcc = self.graph.subgraph(max(nx.strongly_connected_components(self.graph), key=len)).copy()

        if Gcc.number_of_nodes() <= 1:
            return {"avg_path_cost": 0.0, "diameter_unweighted": 0, "largest_scc_size": int(Gcc.number_of_nodes())}

        try:
            avg_cost = nx.average_shortest_path_length(Gcc, weight="distance")
        except Exception:
            avg_cost = 0.0

        try:
            diam = nx.diameter(Gcc.to_undirected())
        except Exception:
            diam = 0

        return {
            "avg_path_cost": float(avg_cost),
            "diameter_unweighted": int(diam),
            "largest_scc_size": int(Gcc.number_of_nodes()),
        }

    def get_important_nodes(self, top_k: int = 5) -> Dict[str, List[int]]:
        if not self.metrics:
            self.compute_all_metrics()
        betweenness = self.metrics.get("betweenness_dist", {})
        in_degree = self.metrics.get("in_degree_dist", {})
        top_b = sorted(betweenness, key=betweenness.get, reverse=True)[:top_k] if betweenness else []
        top_in = sorted(in_degree, key=in_degree.get, reverse=True)[:top_k] if in_degree else []
        return {"hub_nodes": top_b, "tonal_centers": top_in}

    def interpret_musicologically(self) -> str:
        if not self.metrics:
            self.compute_all_metrics()

        m = self.metrics
        lines = []

        mod = m.get("modularity", 0.0)
        if mod > 0.4:
            lines.append(f"Alta modularità ({mod:.2f}): struttura a blocchi ben separati.")
        else:
            lines.append(f"Modularità moderata/bassa ({mod:.2f}): transizioni più diffuse, forma più continua.")

        entn = m.get("mean_node_entropy_norm", 0.0)
        if entn < 0.5:
            lines.append(f"Entropia media norm bassa ({entn:.2f}): uscite concentrate → pattern ricorrenti.")
        else:
            lines.append(f"Entropia media norm alta ({entn:.2f}): uscite più uniformi → varietà locale.")

        rho = m.get("reciprocity_rho", 0.0)
        if rho < 0:
            lines.append(f"Reciprocità corretta negativa ({rho:.2f}): transizioni più direzionali.")
        else:
            lines.append(f"Reciprocità corretta positiva ({rho:.2f}): più oscillazioni/andata-ritorno.")

        we = m.get("weighted_efficiency", 0.0)
        lines.append(f"Weighted efficiency (-log(prob)) = {we:.3f}.")

        if "efficiency_null_rewire" in m:
            lines.append(
                f"Null rewire (stesso out-degree): eff reale {m.get('efficiency', 0.0):.3f} vs null {m.get('efficiency_null_rewire', 0.0):.3f}."
            )

        lines.append(f"Entropia di rete (Pagerank) = {m.get('network_entropy', 0.0):.3f}.")
        return "\n".join(lines)


class NetworkVisualizer:
    @staticmethod
    def plot_network(graph: nx.DiGraph, layout: str = "spring", figsize: tuple = (14, 10), with_labels: bool = True):
        plt.figure(figsize=figsize)
        if layout == "spring":
            pos = nx.spring_layout(graph, k=0.5, iterations=50)
        elif layout == "circular":
            pos = nx.circular_layout(graph)
        else:
            pos = nx.kamada_kawai_layout(graph)

        node_sizes = [graph.nodes[n].get("occurrences", 100) * 3 for n in graph.nodes()]
        edge_widths = [graph[u][v].get("weight", 0.1) * 5 for u, v in graph.edges()]

        nx.draw_networkx_nodes(graph, pos, node_size=node_sizes, node_color="lightblue", alpha=0.7)
        nx.draw_networkx_edges(graph, pos, width=edge_widths, alpha=0.5, edge_color="gray", arrows=True, arrowsize=15)
        if with_labels:
            nx.draw_networkx_labels(graph, pos, font_size=10)

        plt.title("Music Transition Network")
        plt.axis("off")
        plt.tight_layout()
        plt.show()


# -------------------------
# 4) Pipeline wrapper
# -------------------------
@dataclass
class PipelineConfig:
    openl3: OpenL3Config = OpenL3Config()
    network: NetworkConfig = NetworkConfig()

    # Discretization choice
    method: str = "pyro_hmm"   # "pyro_hmm" or "kmeans"
    kmeans_k: int = 20

    # HMM params
    hmm_Kmax: int = 128
    hmm_alpha: float = 1.0
    hmm_gamma: float = 10.0
    hmm_kappa: float = 50.0
    hmm_loc_scale: float = 1.0
    hmm_scale_prior: float = 1.0
    hmm_lr: float = 2e-2
    hmm_steps: int = 2500
    hmm_seed: int = 0
    hmm_device: str = "cuda"  # "cuda" or "cpu"

class RecupPipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.extractor = OpenL3Extractor(cfg.openl3)
        self.net_builder = MusicTransitionNetwork(cfg.network)

    def run(self, audio_path: str) -> Dict[str, Any]:
        # 1) load
        y, sr = load_wav(audio_path, target_sr=self.cfg.openl3.input_sr, mono=True, normalize=True)
        # 2) features
        feat = self.extractor.extract(y, sr)
        X = feat["embeddings"]
        t = feat["timestamps"]

        # 3) discretize
        if self.cfg.method == "pyro_hmm":
            device = self.cfg.hmm_device
            if device == "cuda" and (not torch.cuda.is_available()):
                print("[WARN] CUDA non disponibile, passo a CPU.")
                device = "cpu"

            hmm = StickyHDPHMM_Pyro(
                Kmax=self.cfg.hmm_Kmax,
                alpha=self.cfg.hmm_alpha,
                gamma=self.cfg.hmm_gamma,
                kappa=self.cfg.hmm_kappa,
                loc_scale=self.cfg.hmm_loc_scale,
                scale_prior=self.cfg.hmm_scale_prior,
                lr=self.cfg.hmm_lr,
                num_steps=self.cfg.hmm_steps,
                seed=self.cfg.hmm_seed,
                device=device,
            )
            hmm.fit(X)
            z = hmm.viterbi(X)
        elif self.cfg.method == "kmeans":
            z = discretize_kmeans(X, n_states=self.cfg.kmeans_k, seed=self.cfg.hmm_seed)
        else:
            raise ValueError(f"Unknown method: {self.cfg.method}")

        segs = segments_from_labels(z, t)

        # 4) network + metrics
        G = self.net_builder.build_from_sequence(z, features=X, timestamps=t)
        analyzer = NetworkAnalyzer(G, null_seed=42)
        metrics = analyzer.compute_all_metrics(compute_nulls=True)
        important = analyzer.get_important_nodes(top_k=5)
        interpretation = analyzer.interpret_musicologically()

        return {
            "audio_path": audio_path,
            "embeddings": X,
            "timestamps": t,
            "states": z,
            "segments": segs,
            "graph": G,
            "metrics": metrics,
            "important_nodes": important,
            "interpretation": interpretation,
        }

# %%
# === Notebook setup ===
import os, json, numpy as np
from pathlib import Path

WORKDIR = Path("./recup_runs")
WORKDIR.mkdir(exist_ok=True, parents=True)

AUDIO_FILE = "beethoven_fr_elise_piano_version.wav"  # cambia qui
RUN_ID = Path(AUDIO_FILE).stem
RUNDIR = WORKDIR / RUN_ID
RUNDIR.mkdir(exist_ok=True, parents=True)

# Config (puoi modificarla e rieseguire)
cfg = PipelineConfig(
    openl3=OpenL3Config(
        embedding_size=512,
        hop_fast=0.10,
        hop_slow=0.50,
        fuse_multiscale="concat",
        smooth_seconds=0.40,
        pca_dim=128,
        chunk_seconds=300.0,
    ),
    network=NetworkConfig(min_transition_count=1, weight_threshold=0.01),
    method="pyro_hmm",      # oppure "kmeans"
    kmeans_k=25,
    hmm_steps=1500,
    hmm_device="cpu",
)

pipe = RecupPipeline(cfg)

print("RUNDIR:", RUNDIR)

# %%
audio_cache = RUNDIR / "audio.npz"

if audio_cache.exists():
    data = np.load(audio_cache, allow_pickle=True)
    y = data["y"]
    sr = int(data["sr"])
    print("[CACHE] audio loaded:", y.shape, "sr=", sr)
else:
    y, sr = load_wav(AUDIO_FILE, target_sr=cfg.openl3.input_sr, mono=True, normalize=True)
    np.savez(audio_cache, y=y, sr=sr)
    print("[NEW] audio saved:", y.shape, "sr=", sr)


# %%
feat_cache = RUNDIR / "features_openl3.npz"

if feat_cache.exists():
    data = np.load(feat_cache, allow_pickle=True)
    X = data["X"].astype(np.float32)
    t = data["t"].astype(np.float32)
    duration = float(data["duration"])
    print("[CACHE] features loaded:", X.shape, "t:", t.shape, "dur:", duration)
else:
    feat = pipe.extractor.extract(y, sr)
    X = feat["embeddings"].astype(np.float32)
    t = feat["timestamps"].astype(np.float32)
    duration = float(feat["duration"])
    np.savez(feat_cache, X=X, t=t, duration=duration)
    print("[NEW] features saved:", X.shape, "t:", t.shape, "dur:", duration)

# %%
import numpy as np

def check_array(name, A):
    A = np.asarray(A)
    print(name, "shape:", A.shape, "dtype:", A.dtype)
    print("  finite:", np.isfinite(A).all())
    print("  nan:", np.isnan(A).sum(), "inf:", np.isinf(A).sum())
    print("  min/max:", np.nanmin(A), np.nanmax(A))
    print("  mean/std:", np.nanmean(A), np.nanstd(A))

check_array("X", X)
check_array("t", t)


# %%
import pyro, torch, numpy as np
pyro.enable_validation(True)   # fa emergere prima gli errori
pyro.clear_param_store()

print("Torch:", torch.__version__)
print("Pyro:", pyro.__version__)
print("X stats:", float(X.mean()), float(X.std()), float(X.min()), float(X.max()))
print("T,D:", X.shape)

# prova a fare un singolo step SVI e vedere se il loss è finito
hmm = StickyHDPHMM_Pyro(
    Kmax=cfg.hmm_Kmax,
    alpha=cfg.hmm_alpha,
    gamma=cfg.hmm_gamma,
    kappa=cfg.hmm_kappa,
    loc_scale=cfg.hmm_loc_scale,
    scale_prior=cfg.hmm_scale_prior,
    lr=cfg.hmm_lr,
    num_steps=1,          # <<< SOLO 1 step
    seed=cfg.hmm_seed,
    device="cpu",
)

params = hmm.fit(X)  # farà 1 step
loss0 = float(params["losses"][0])
print("loss0:", loss0, "finite:", np.isfinite(loss0))

# %%
import torch, pyro, numpy as np
pyro.enable_validation(True)
pyro.clear_param_store()

hmm = StickyHDPHMM_Pyro(
    Kmax=cfg.hmm_Kmax,
    alpha=cfg.hmm_alpha,
    gamma=cfg.hmm_gamma,
    kappa=cfg.hmm_kappa,
    loc_scale=cfg.hmm_loc_scale,
    scale_prior=cfg.hmm_scale_prior,
    lr=cfg.hmm_lr,
    num_steps=1,
    seed=cfg.hmm_seed,
    device="cpu",
)

hmm.fit(X)

# controlla subito dopo fit
store = pyro.get_param_store()
bad = []
for name in store.keys():
    v = store[name].detach()
    if not torch.isfinite(v).all():
        bad.append(name)

print("bad params after fit:", bad[:10], "count:", len(bad))
if bad:
    name = bad[0]
    v = store[name].detach()
    print("first bad:", name, "shape", tuple(v.shape), "bad_count", int((~torch.isfinite(v)).sum()))


# %%
import pyro, torch, numpy as np
from pyro.infer import SVI, TraceEnum_ELBO
from pyro.optim import ClippedAdam
from pyro.infer.autoguide import AutoNormal
from pyro import poutine

pyro.enable_validation(True)
pyro.clear_param_store()

# stesso hmm solo per usare hmm.model
hmm = StickyHDPHMM_Pyro(
    Kmax=cfg.hmm_Kmax,
    alpha=cfg.hmm_alpha,
    gamma=cfg.hmm_gamma,
    kappa=cfg.hmm_kappa,
    loc_scale=cfg.hmm_loc_scale,
    scale_prior=cfg.hmm_scale_prior,
    lr=cfg.hmm_lr,
    num_steps=1,
    seed=cfg.hmm_seed,
    device="cpu",
)

x_t = torch.tensor(X, dtype=torch.float32)
guide = AutoNormal(poutine.block(hmm.model, expose=["v", "pi", "loc", "scale"]))
elbo = TraceEnum_ELBO(max_plate_nesting=0)

# <<< SOLO QUI cambiamo EPS >>>
optim = ClippedAdam({"lr": cfg.hmm_lr, "clip_norm": 0.5, "eps": 1e-4})

svi = SVI(hmm.model, guide, optim, loss=elbo)

def bad_params_list():
    store = pyro.get_param_store()
    bad = []
    for name in store.keys():
        v = store[name].detach()
        if not torch.isfinite(v).all():
            bad.append(name)
    return bad

# Step 1
loss1 = float(svi.step(x_t))
print("step 1 loss", loss1, "finite", np.isfinite(loss1))
print("bad params after step1:", bad_params_list())

# Step 2 (solo se step1 ok)
try:
    loss2 = float(svi.step(x_t))
    print("step 2 loss", loss2, "finite", np.isfinite(loss2))
    print("bad params after step2:", bad_params_list())
except Exception as e:
    print("CRASH at step2:", repr(e))
    print("bad params:", bad_params_list())


# %%
print("cfg.hmm_Kmax =", cfg.hmm_Kmax)


# %%
disc_cache = RUNDIR / f"discretization_{cfg.method}.npz"

if disc_cache.exists():
    data = np.load(disc_cache, allow_pickle=True)
    z = data["z"].astype(int)
    segs = data["segs"].tolist()
    print("[CACHE] discretization loaded:", z.shape, "segments:", len(segs))
else:
    if cfg.method == "pyro_hmm":
        device = cfg.hmm_device
        import torch
        if device == "cuda" and (not torch.cuda.is_available()):
            print("[WARN] CUDA non disponibile, passo a CPU.")
            device = "cpu"

        hmm = StickyHDPHMM_Pyro(
            Kmax=cfg.hmm_Kmax,
            alpha=cfg.hmm_alpha,
            gamma=cfg.hmm_gamma,
            kappa=cfg.hmm_kappa,
            loc_scale=cfg.hmm_loc_scale,
            scale_prior=cfg.hmm_scale_prior,
            lr=cfg.hmm_lr,
            num_steps=cfg.hmm_steps,
            seed=cfg.hmm_seed,
            device=device,
        )
        hmm.fit(X)
        z = hmm.viterbi(X)

    elif cfg.method == "kmeans":
        z = discretize_kmeans(X, n_states=cfg.kmeans_k, seed=cfg.hmm_seed)

    else:
        raise ValueError(f"Unknown method: {cfg.method}")

    segs = segments_from_labels(z, t)
    np.savez(disc_cache, z=z, segs=np.array(segs, dtype=object))
    print("[NEW] discretization saved:", z.shape, "segments:", len(segs))


# %%
import networkx as nx

graph_cache = RUNDIR / "graph.gpickle"

if graph_cache.exists():
    G = nx.read_gpickle(graph_cache)
    print("[CACHE] graph loaded:", G.number_of_nodes(), "nodes,", G.number_of_edges(), "edges")
else:
    G = pipe.net_builder.build_from_sequence(z, features=X, timestamps=t)
    nx.write_gpickle(G, graph_cache)
    print("[NEW] graph saved:", G.number_of_nodes(), "nodes,", G.number_of_edges(), "edges")


# %%
# ricalcola questi al volo (sono veloci)
analyzer = NetworkAnalyzer(G, null_seed=42)
analyzer.metrics = metrics  # usa metrics cached
important = analyzer.get_important_nodes(top_k=5)
interpretation = analyzer.interpret_musicologically()

print("--- IMPORTANT ---")
print(important)
print("\n--- INTERPRETATION ---")
print(interpretation)

NetworkVisualizer.plot_network(G, layout="spring", figsize=(14, 10), with_labels=True)



