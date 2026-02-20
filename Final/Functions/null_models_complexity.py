import numpy as np
import networkx as nx
import random
import copy
from typing import Dict, Any
from math import log

################################################################################
# 1. COMPLEXITY METRICS (as in Di Marco et al.)
################################################################################

def compute_mean_node_entropy(G: nx.DiGraph) -> float:
    H_list = []

    for u in G.nodes():
        out_edges = list(G.out_edges(u, data=True))
        k_out = len(out_edges)
        if k_out <= 1:
            continue

        weights = np.array([d.get("weight", 1.0) for _, _, d in out_edges], float)
        W = weights.sum()
        if W <= 0:
            continue

        p = weights / W
        mask = p > 0
        H = -np.sum(p[mask] * np.log(p[mask]))
        H_norm = H / log(k_out)
        H_list.append(H_norm)

    return float(np.mean(H_list)) if H_list else 0.0


def compute_weighted_reciprocity(G: nx.DiGraph) -> float:
    W = 0.0
    W_mut = 0.0

    for u, v, data in G.edges(data=True):
        w = float(data.get("weight", 1.0))
        W += w
        if G.has_edge(v, u):
            w_back = float(G[v][u].get("weight", 1.0))
            W_mut += min(w, w_back)

    return float(W_mut / W) if W > 0 else 0.0


def compute_global_efficiencies(G: nx.DiGraph) -> Dict[str, float]:
    n = G.number_of_nodes()
    if n <= 1:
        return {"efficiency": 0.0, "weighted_efficiency": 0.0}

    G_und = G.to_undirected()
    try:
        E_unw = nx.global_efficiency(G_und)
    except Exception:
        E_unw = 0.0

    nodes = list(G.nodes())
    lengths = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))

    eff_sum, count = 0.0, 0
    for i, u in enumerate(nodes):
        dist_u = lengths.get(u, {})
        for j, v in enumerate(nodes):
            if i == j:
                continue
            d = dist_u.get(v)
            if d is not None and d > 0:
                eff_sum += 1.0 / d
                count += 1

    E_w = eff_sum / count if count else 0.0
    return {"efficiency": float(E_unw), "weighted_efficiency": float(E_w)}


def compute_network_entropy(
    G: nx.DiGraph,
    alpha: float = 0.05,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> float:

    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return 0.0

    idx = {u: i for i, u in enumerate(nodes)}
    W = np.zeros((n, n))

    for u, v, data in G.edges(data=True):
        W[idx[u], idx[v]] += float(data.get("weight", 1.0))

    row_sums = W.sum(axis=1, keepdims=True)
    P = np.zeros_like(W)
    mask = row_sums[:, 0] > 0
    P[mask] = W[mask] / row_sums[mask]

    P_bar = (1 - alpha) * P + alpha * (1.0 / n)

    pi = np.ones(n) / n
    for _ in range(max_iter):
        pi_new = pi @ P_bar
        if np.linalg.norm(pi_new - pi, 1) < tol:
            pi = pi_new
            break
        pi = pi_new

    H_i = np.zeros(n)
    for i in range(n):
        row = P_bar[i]
        m = row > 0
        H_i[i] = -np.sum(row[m] * np.log(row[m]))

    return float(np.sum(pi * H_i))


def compute_complexity_metrics(G: nx.DiGraph) -> Dict[str, Any]:
    metrics = {
        "density": float(nx.density(G)),
        "weighted_reciprocity": compute_weighted_reciprocity(G),
        "mean_node_entropy": compute_mean_node_entropy(G),
        "network_entropy": compute_network_entropy(G),
    }

    metrics.update(compute_global_efficiencies(G))

    # clustering & assortativity (undirected)
    if G.number_of_nodes() > 1 and G.number_of_edges() > 0:
        G_und = G.to_undirected()
        clustering = nx.clustering(G_und, weight="weight")
        metrics["avg_clustering"] = float(np.mean(list(clustering.values())))
        try:
            metrics["degree_assortativity"] = float(nx.degree_assortativity_coefficient(G_und))
        except Exception:
            metrics["degree_assortativity"] = float("nan")
    else:
        metrics["avg_clustering"] = 0.0
        metrics["degree_assortativity"] = float("nan")

    return metrics


################################################################################
# 2. NULL MODEL 1 — REWIRE (preserving out-degree)
################################################################################

def null_model_rewire(G: nx.DiGraph, n_swap: int = 5000) -> nx.DiGraph:
    """
    Rewiring preserving:
      - out-degree of each node
      - number of nodes
      - number of edges
    But randomizing their connections.
    """
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))

    edges = list(G.edges())
    H.add_edges_from(edges)

    edges = list(H.edges())
    m = len(edges)

    if m < 2:
        return H

    for _ in range(n_swap):
        (u1, v1) = random.choice(edges)
        (u2, v2) = random.choice(edges)

        if u1 == u2 or v1 == v2:
            continue
        if u1 == v2 or u2 == v1:
            continue
        if H.has_edge(u1, v2) or H.has_edge(u2, v1):
            continue

        H.remove_edge(u1, v1)
        H.remove_edge(u2, v2)
        H.add_edge(u1, v2)
        H.add_edge(u2, v1)

        edges = list(H.edges())

    for u, v in H.edges():
        H[u][v]["weight"] = 1.0

    return H


################################################################################
# 3. NULL MODEL 2 — SHUFFLE OUTGOING WEIGHTS
################################################################################

def null_model_shuffle_weights(G: nx.DiGraph) -> nx.DiGraph:
    """
    Preserves:
      - which outgoing edges exist for each node
      - the multiset of outgoing weights of each node

    But reassigns the weights randomly.
    """
    H = copy.deepcopy(G)

    for u in H.nodes():
        out_edges = list(H.out_edges(u, data=True))
        if len(out_edges) <= 1:
            continue

        weights = [d.get("weight", 1.0) for _, _, d in out_edges]
        random.shuffle(weights)

        for (edge, w) in zip(out_edges, weights):
            _, v, _ = edge
            H[u][v]["weight"] = float(w)

    return H


################################################################################
# 4. WRAPPER – APPLY BOTH NULL MODELS + METRICS
################################################################################

def evaluate_with_null_models(G: nx.DiGraph) -> Dict[str, Dict[str, float]]:
    metrics_real = compute_complexity_metrics(G)
    G_rewire = null_model_rewire(G)
    G_weights = null_model_shuffle_weights(G)

    metrics_rewire = compute_complexity_metrics(G_rewire)
    metrics_weights = compute_complexity_metrics(G_weights)

    return {
        "real": metrics_real,
        "rewire_null": metrics_rewire,
        "weight_shuffle_null": metrics_weights,
    }


################################################################################
# 5. TEST EXAMPLE (you can remove it)
################################################################################

def main():
    # small demo graph
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=5)
    G.add_edge(1, 2, weight=2)
    G.add_edge(2, 0, weight=1)
    G.add_edge(1, 0, weight=3)

    results = evaluate_with_null_models(G)

    print("===== REAL NETWORK =====")
    for k, v in results["real"].items():
        print(k, ":", v)

    print("\n===== REWIRE NULL =====")
    for k, v in results["rewire_null"].items():
        print(k, ":", v)

    print("\n===== WEIGHT SHUFFLE NULL =====")
    for k, v in results["weight_shuffle_null"].items():
        print(k, ":", v)


if __name__ == "__main__":
    main()
