"""
Modulo per Network Construction e Topological Analysis
Costruisce grafi di transizione e calcola metriche di Network Science
Fase 3 e 4 della pipeline Recup Generale
"""

import numpy as np
import networkx as nx
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
import matplotlib.pyplot as plt
from collections import Counter


@dataclass
class NetworkConfig:
    """Configurazione per la costruzione della rete"""
    # Costruzione grafo
    directed: bool = True
    weighted: bool = True
    include_self_loops: bool = True
    
    # Filtraggio
    min_transition_count: int = 2  # Soglia per rimuovere archi spuri
    weight_threshold: float = 0.01  # Soglia probabilità minima
    
    # Visualizzazione
    node_size_scale: float = 300.0
    edge_width_scale: float = 3.0


class MusicTransitionNetwork:
    """
    Costruisce e analizza il grafo di transizione musicale
    Nodi = stati sonori, Archi = transizioni tra stati
    """
    
    def __init__(self, config: Optional[NetworkConfig] = None):
        self.config = config or NetworkConfig()
        self.graph = None
        self.state_sequence = None
        self.n_states = None
        self.transition_matrix = None
        
    def build_from_sequence(
        self,
        state_sequence: np.ndarray,
        features: Optional[np.ndarray] = None,
        timestamps: Optional[np.ndarray] = None
    ) -> nx.DiGraph:
        """
        Costruisce il grafo dalle sequenze di stati
        
        Args:
            state_sequence: array di labels [time]
            features: feature originali [time, dim] per calcolare prototipi
            timestamps: array di timestamp
            
        Returns:
            Grafo NetworkX
        """
        self.state_sequence = state_sequence
        self.n_states = len(np.unique(state_sequence))
        
        # Inizializza grafo
        if self.config.directed:
            self.graph = nx.DiGraph()
        else:
            self.graph = nx.Graph()
        
        # Aggiungi nodi (uno per ogni stato unico)
        for state in range(self.n_states):
            self.graph.add_node(state)
        
        # Calcola matrice di transizione
        self._compute_transition_matrix(state_sequence)
        
        # Aggiungi archi
        self._add_edges()
        
        # Aggiungi attributi ai nodi
        if features is not None:
            self._add_node_features(features, state_sequence)
        
        if timestamps is not None:
            self._add_temporal_attributes(timestamps, state_sequence)
        
        print(f"Grafo costruito: {self.graph.number_of_nodes()} nodi, "
              f"{self.graph.number_of_edges()} archi")
        
        return self.graph
    
    def _compute_transition_matrix(self, state_sequence: np.ndarray):
        """Calcola matrice di transizione empirica"""
        # Matrice di conteggi
        counts = np.zeros((self.n_states, self.n_states))
        
        for i in range(len(state_sequence) - 1):
            from_state = state_sequence[i]
            to_state = state_sequence[i + 1]
            counts[from_state, to_state] += 1
        
        # Normalizza per probabilità
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # Evita divisione per zero
        
        self.transition_matrix = counts / row_sums
        self.transition_counts = counts
        
    def _add_edges(self):
        """Aggiunge archi al grafo basati sulla matrice di transizione"""
        for i in range(self.n_states):
            for j in range(self.n_states):
                count = self.transition_counts[i, j]
                prob = self.transition_matrix[i, j]
                
                # Filtra transizioni spurie
                if count < self.config.min_transition_count:
                    continue
                
                if prob < self.config.weight_threshold:
                    continue
                
                # Skip self-loops se non richiesti
                if i == j and not self.config.include_self_loops:
                    continue
                # aggiungi arco con peso
                if self.config.weighted:
                    eps = 1e-12
                    dist = float(-np.log(prob + eps))  # distanza "costo" coerente con shortest-path
                    self.graph.add_edge(i, j, weight=float(prob), distance=dist, count=int(count))
                else:
                    self.graph.add_edge(i, j, count=int(count))

    
    def _add_node_features(self, features: np.ndarray, state_sequence: np.ndarray):
        """Calcola e assegna prototipi ai nodi"""
        for state in range(self.n_states):
            mask = state_sequence == state
            
            if np.any(mask):
                # Prototipo = media delle feature in quello stato
                prototype = np.mean(features[mask], axis=0)
                
                # Varianza = quanto è "disperso" lo stato
                variance = np.mean(np.var(features[mask], axis=0))
                
                # Occorrenze = quante volte appare
                occurrences = np.sum(mask)
                
                self.graph.nodes[state]['prototype'] = prototype
                self.graph.nodes[state]['variance'] = variance
                self.graph.nodes[state]['occurrences'] = int(occurrences)
    
    def _add_temporal_attributes(
        self,
        timestamps: np.ndarray,
        state_sequence: np.ndarray
    ):
        """Calcola durate medie e altre proprietà temporali"""
        # Trova segmenti continui
        changes = np.where(np.diff(state_sequence) != 0)[0] + 1
        boundaries = np.concatenate([[0], changes, [len(state_sequence)]])
        
        state_durations = {state: [] for state in range(self.n_states)}
        
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            state = state_sequence[start]
            duration = timestamps[end - 1] - timestamps[start]
            state_durations[state].append(duration)
        
        # Aggiungi ai nodi
        for state in range(self.n_states):
            if state_durations[state]:
                self.graph.nodes[state]['mean_duration'] = np.mean(state_durations[state])
                self.graph.nodes[state]['total_duration'] = np.sum(state_durations[state])
            else:
                self.graph.nodes[state]['mean_duration'] = 0.0
                self.graph.nodes[state]['total_duration'] = 0.0


class NetworkAnalyzer:
    """
    Analizza le proprietà topologiche della rete musicale
    Implementa le metriche descritte nella Tabella 1 del documento
    """
    
    def __init__(self, graph: nx.DiGraph):
        self.graph = graph
        self.metrics = {}
        
    def compute_all_metrics(self) -> Dict[str, float]:
        """Calcola tutte le metriche topologiche principali"""
        self.metrics = {
            **self._basic_metrics(),
            **self._centrality_metrics(),
            **self._community_metrics(),
            **self._entropy_metrics(),
            **self._path_metrics()
        }
        
        return self.metrics
    
    def _basic_metrics(self) -> Dict[str, float]:
        """Metriche di base del grafo"""
        return {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'avg_clustering': nx.average_clustering(self.graph.to_undirected())
        }
    
    def _centrality_metrics(self) -> Dict[str, any]:
        """Centralità dei nodi (Degree, Betweenness)"""
        # Degree centrality
        in_degree = dict(self.graph.in_degree())
        out_degree = dict(self.graph.out_degree())
        
        # Betweenness centrality
        betweenness = nx.betweenness_centrality(self.graph, weight='weight')
        
        return {
            'max_in_degree': max(in_degree.values()) if in_degree else 0,
            'max_out_degree': max(out_degree.values()) if out_degree else 0,
            'avg_in_degree': np.mean(list(in_degree.values())) if in_degree else 0,
            'avg_out_degree': np.mean(list(out_degree.values())) if out_degree else 0,
            'max_betweenness': max(betweenness.values()) if betweenness else 0,
            'hub_node': max(betweenness, key=betweenness.get) if betweenness else None,
            'in_degree_dist': in_degree,
            'betweenness_dist': betweenness
        }
    
    def _community_metrics(self) -> Dict[str, float]:
        """Modularità e rilevamento comunità"""
        # Converti a non diretto per modularità
        G_undirected = self.graph.to_undirected()
        
        try:
            # Louvain community detection
            import community as community_louvain
            communities = community_louvain.best_partition(G_undirected)
            modularity = community_louvain.modularity(communities, G_undirected)
            n_communities = len(set(communities.values()))
        except ImportError:
            # Fallback: usa greedy modularity
            communities_gen = nx.community.greedy_modularity_communities(G_undirected)
            communities = {node: i for i, comm in enumerate(communities_gen) for node in comm}
            modularity = nx.community.modularity(G_undirected, communities_gen)
            n_communities = len(communities_gen)
        
        return {
            'modularity': modularity,
            'num_communities': n_communities,
            'communities': communities
        }
    
    def _entropy_metrics(self) -> Dict[str, float]:
        """Entropia di Shannon sulle transizioni"""
        entropies = []
        
        for node in self.graph.nodes():
            # Distribuzione pesi archi uscenti
            out_edges = self.graph.out_edges(node, data=True)
            weights = [data.get('weight', 1.0) for _, _, data in out_edges]
            
            if weights:
                # Normalizza
                weights = np.array(weights)
                weights = weights / weights.sum()
                
                # Shannon entropy
                entropy = -np.sum(weights * np.log2(weights + 1e-10))
                entropies.append(entropy)
        
        return {
            'mean_entropy': np.mean(entropies) if entropies else 0,
            'max_entropy': np.max(entropies) if entropies else 0,
            'min_entropy': np.min(entropies) if entropies else 0,
            'std_entropy': np.std(entropies) if entropies else 0
        }
    
    def _path_metrics(self) -> Dict[str, float]:
        """Metriche di percorso (Average Path Length, Diameter)"""
        # Considera solo la componente fortemente connessa più grande
        if nx.is_strongly_connected(self.graph):
            largest_cc = self.graph
        else:
            largest_cc = self.graph.subgraph(
                max(nx.strongly_connected_components(self.graph), key=len)
            )

        if len(largest_cc) > 1:
            # Usa la distanza (costo) per i cammini
            avg_path_length = nx.average_shortest_path_length(
                largest_cc,
                weight='distance'
            )

            # Diametro: lasciamo un calcolo robusto (non pesato)
            try:
                diameter = nx.diameter(largest_cc)
            except:
                diameter = 0

            # Efficienza globale: NetworkX non la implementa per grafi diretti
            efficiency = nx.global_efficiency(largest_cc.to_undirected())
        else:
            avg_path_length = 0
            diameter = 0
            efficiency = 0

        return {
            'avg_path_length': avg_path_length,
            'diameter': diameter,
            'global_efficiency': efficiency,
            'largest_cc_size': len(largest_cc)
        }
    
    def get_important_nodes(self, top_k: int = 5) -> Dict[str, List[int]]:
        """Identifica i nodi più importanti secondo varie metriche"""
        if 'betweenness_dist' not in self.metrics:
            self.compute_all_metrics()
        
        betweenness = self.metrics['betweenness_dist']
        in_degree = self.metrics['in_degree_dist']
        
        top_betweenness = sorted(betweenness, key=betweenness.get, reverse=True)[:top_k]
        top_in_degree = sorted(in_degree, key=in_degree.get, reverse=True)[:top_k]
        
        return {
            'hub_nodes': top_betweenness,
            'tonal_centers': top_in_degree
        }
    
    def interpret_musicologically(self) -> str:
        """Fornisce interpretazione musicologica delle metriche"""
        if not self.metrics:
            self.compute_all_metrics()

        interpretation = []

        # Modularità -> Forma / Sezioni
        mod = self.metrics['modularity']
        if mod > 0.4:
            interpretation.append(
                f"Alta modularità ({mod:.2f}): rete organizzata in blocchi (sezioni/episodi), "
                "compatibile con forma a episodi e riprese (es. A–B–A, ritorni tematici)."
            )
        else:
            interpretation.append(
                f"Bassa modularità ({mod:.2f}): transizioni più diffuse tra stati, "
                "forma più continua (meno segmentazione in sezioni)."
            )

        # Entropia -> Complessità / prevedibilità
        entropy = self.metrics['mean_entropy']
        if entropy > 2.0:
            interpretation.append(
                f"Alta entropia ({entropy:.2f}): molte alternative di transizione, "
                "maggiore varietà/instabilità locale."
            )
        elif entropy < 1.0:
            interpretation.append(
                f"Bassa entropia ({entropy:.2f}): transizioni abbastanza deterministiche, "
                "pattern ricorrenti e struttura prevedibile."
            )

        # Path Length (ora su 'distance' = -log(prob)) -> facilità di collegare regioni
        path_len = self.metrics['avg_path_length']
        if path_len > 0:
            interpretation.append(
                f"Cammini medi brevi (avg cost {path_len:.2f}): le regioni della rete risultano "
                "facilmente raggiungibili tramite transizioni probabili (ritorni/cerniere tra sezioni)."
            )

        return "\n".join(interpretation)


class NetworkVisualizer:
    """Visualizzazione del grafo musicale"""
    
    @staticmethod
    def plot_network(
        graph: nx.DiGraph,
        layout: str = 'spring',
        figsize: Tuple[int, int] = (14, 10),
        with_labels: bool = True,
        save_path: Optional[str] = None
    ):
        """Visualizza il grafo con NetworkX"""
        plt.figure(figsize=figsize)
        
        # Layout
        if layout == 'spring':
            pos = nx.spring_layout(graph, k=0.5, iterations=50)
        elif layout == 'circular':
            pos = nx.circular_layout(graph)
        else:
            pos = nx.kamada_kawai_layout(graph)
        
        # Node sizes basati su occorrenze
        node_sizes = [
            graph.nodes[node].get('occurrences', 100) * 3
            for node in graph.nodes()
        ]
        
        # Edge widths basati su peso
        edge_widths = [
            graph[u][v].get('weight', 0.1) * 5
            for u, v in graph.edges()
        ]
        
        # Disegna
        nx.draw_networkx_nodes(
            graph, pos,
            node_size=node_sizes,
            node_color='lightblue',
            alpha=0.7
        )
        
        nx.draw_networkx_edges(
            graph, pos,
            width=edge_widths,
            alpha=0.5,
            edge_color='gray',
            arrows=True,
            arrowsize=15
        )
        
        if with_labels:
            nx.draw_networkx_labels(graph, pos, font_size=10)
        
        plt.title("Music Transition Network", fontsize=16)
        plt.axis('off')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


if __name__ == "__main__":
    # Test network construction
    print("=== Test Network Construction ===\n")
    
    # Genera sequenza di stati sintetica
    # Simula: Verse (0) -> Chorus (1) -> Verse (0) -> Bridge (2) -> Chorus (1)
    state_sequence = np.array(
        [0]*20 + [1]*15 + [0]*20 + [2]*10 + [1]*15 + [0]*10
    )
    
    timestamps = np.arange(len(state_sequence)) * 0.1
    
    # Features simulate (per semplicità)
    features = np.random.randn(len(state_sequence), 10)
    
    print(f"Sequenza stati: {len(state_sequence)} frame")
    print(f"Stati unici: {len(np.unique(state_sequence))}")
    
    # Costruisci rete
    config = NetworkConfig()
    network = MusicTransitionNetwork(config)
    
    graph = network.build_from_sequence(state_sequence, features, timestamps)
    
    # Analizza
    analyzer = NetworkAnalyzer(graph)
    metrics = analyzer.compute_all_metrics()
    
    print("\n=== Metriche Topologiche ===")
    for key, value in metrics.items():
        if not isinstance(value, dict):
            print(f"{key}: {value}")
    
    print("\n=== Interpretazione Musicologica ===")
    print(analyzer.interpret_musicologically())
    
    # Nodi importanti
    important = analyzer.get_important_nodes(top_k=3)
    print(f"\nHub nodes: {important['hub_nodes']}")
    print(f"Tonal centers: {important['tonal_centers']}")
    
    print("\n✓ Network construction funzionante!")