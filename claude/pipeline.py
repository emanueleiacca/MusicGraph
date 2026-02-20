"""
Pipeline Completa Recup Generale
Integra tutte le fasi: Feature Extraction -> Discretization -> Network Construction -> Analysis
"""

import numpy as np
from typing import Optional, Dict, Any
from pathlib import Path
import json
import pickle

from feature_extraction import AudioFeatureExtractor, FeatureConfig
from discretization import AudioDiscretizer, DiscretizationConfig
from network_construction import MusicTransitionNetwork, NetworkAnalyzer, NetworkConfig, NetworkVisualizer


class RecupGeneralePipeline:
    """
    Pipeline completa per l'analisi strutturale audio-to-graph
    """
    
    def __init__(
        self,
        feature_config: Optional[FeatureConfig] = None,
        discretization_config: Optional[DiscretizationConfig] = None,
        network_config: Optional[NetworkConfig] = None,
        use_cpc: bool = True,
        use_hdp_hmm: bool = False  # Default DPMM per compatibilità
    ):
        """
        Args:
            feature_config: configurazione feature extraction
            discretization_config: configurazione discretizzazione
            network_config: configurazione rete
            use_cpc: se applicare CPC dopo OpenL3
            use_hdp_hmm: se usare HDP-HMM (richiede pyhsmm) o DPMM
        """
        self.feature_config = feature_config or FeatureConfig()
        self.discretization_config = discretization_config or DiscretizationConfig()
        self.network_config = network_config or NetworkConfig()
        
        self.use_cpc = use_cpc
        self.use_hdp_hmm = use_hdp_hmm
        
        # Inizializza componenti
        self.feature_extractor = AudioFeatureExtractor(self.feature_config)
        self.discretizer = AudioDiscretizer(
            self.discretization_config,
            use_hdp_hmm=use_hdp_hmm
        )
        self.network_builder = MusicTransitionNetwork(self.network_config)
        
        # Risultati
        self.results = {}
        
    def process(
        self,
        audio_path: str,
        n_iterations: int = 50,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Processa un file audio attraverso l'intera pipeline
        
        Args:
            audio_path: percorso al file audio
            n_iterations: iterazioni per HDP-HMM (ignorato se DPMM)
            verbose: stampa progresso
            
        Returns:
            dict con tutti i risultati della pipeline
        """
        if verbose:
            print("="*70)
            print("RECUP GENERALE - Audio-to-Graph Pipeline")
            print("="*70)
            print(f"\nInput: {audio_path}")
        
        # === FASE 1: Feature Extraction ===
        if verbose:
            print("\n[1/4] Feature Extraction (OpenL3 + CPC)...")
        
        feature_data = self.feature_extractor.extract_features(
            audio_path,
            use_cpc=self.use_cpc
        )
        
        embeddings = feature_data['embeddings']
        timestamps = feature_data['timestamps']
        
        if verbose:
            print(f"  ✓ Estratti {len(embeddings)} frame")
            print(f"  ✓ Feature dimension: {embeddings.shape[1]}")
            print(f"  ✓ Durata: {feature_data['duration']:.2f}s")
        
        # === FASE 2: Discretization ===
        if verbose:
            print(f"\n[2/4] Discretizzazione ({'HDP-HMM' if self.use_hdp_hmm else 'DPMM'})...")
        
        state_sequence, n_states = self.discretizer.fit_predict(
            embeddings,
            timestamps,
            n_iterations=n_iterations
        )
        
        segment_stats = self.discretizer.get_segment_statistics(timestamps)
        prototypes = self.discretizer.get_state_prototypes(embeddings)
        
        if verbose:
            print(f"  ✓ Stati scoperti: {n_states}")
            print(f"  ✓ Segmenti totali: {segment_stats['n_segments']}")
            print(f"  ✓ Durata media segmento: {segment_stats['mean_duration']:.2f}s")
        
        # === FASE 3: Network Construction ===
        if verbose:
            print("\n[3/4] Costruzione Network...")
        
        graph = self.network_builder.build_from_sequence(
            state_sequence,
            embeddings,
            timestamps
        )
        
        # === FASE 4: Network Analysis ===
        if verbose:
            print("\n[4/4] Analisi Topologica...")
        
        analyzer = NetworkAnalyzer(graph)
        metrics = analyzer.compute_all_metrics()
        important_nodes = analyzer.get_important_nodes(top_k=5)
        interpretation = analyzer.interpret_musicologically()
        
        if verbose:
            print(f"  ✓ Nodi: {metrics['num_nodes']}")
            print(f"  ✓ Archi: {metrics['num_edges']}")
            print(f"  ✓ Modularità: {metrics['modularity']:.3f}")
            print(f"  ✓ Entropia media: {metrics['mean_entropy']:.3f}")
            print(f"  ✓ Path length medio: {metrics.get('avg_path_length', 0):.3f}")
        
        # === Compila Risultati ===
        self.results = {
            'metadata': {
                'audio_path': audio_path,
                'duration': feature_data['duration'],
                'sample_rate': feature_data['sr'],
                'use_cpc': self.use_cpc,
                'use_hdp_hmm': self.use_hdp_hmm
            },
            'features': {
                'embeddings': embeddings,
                'timestamps': timestamps,
                'dimension': embeddings.shape[1]
            },
            'states': {
                'sequence': state_sequence,
                'n_states': n_states,
                'prototypes': prototypes,
                'statistics': segment_stats
            },
            'network': {
                'graph': graph,
                'transition_matrix': self.network_builder.transition_matrix,
                'metrics': metrics,
                'important_nodes': important_nodes,
                'interpretation': interpretation
            }
        }
        
        if verbose:
            print("\n" + "="*70)
            print("ANALISI COMPLETATA")
            print("="*70)
            print("\n" + interpretation)
            print(f"\nNodi hub (betweenness): {important_nodes['hub_nodes']}")
            print(f"Centri tonali (in-degree): {important_nodes['tonal_centers']}")
        
        return self.results
    
    def save_results(self, output_dir: str):
        """Salva i risultati su disco"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Salva metadati e metriche (JSON)
        metadata = {
            'metadata': self.results['metadata'],
            'states': {
                'n_states': self.results['states']['n_states'],
                'statistics': self.results['states']['statistics']
            },
            'network': {
                'metrics': {k: v for k, v in self.results['network']['metrics'].items() 
                           if not isinstance(v, dict)},
                'important_nodes': self.results['network']['important_nodes'],
                'interpretation': self.results['network']['interpretation']
            }
        }
        
        with open(output_path / 'analysis_results.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Salva embeddings e sequenze (NPZ)
        np.savez(
            output_path / 'features_and_states.npz',
            embeddings=self.results['features']['embeddings'],
            timestamps=self.results['features']['timestamps'],
            state_sequence=self.results['states']['sequence'],
            prototypes=self.results['states']['prototypes'],
            transition_matrix=self.results['network']['transition_matrix']
        )
        
        # Salva grafo (GraphML per interoperabilità con Gephi)
        import networkx as nx
        nx.write_graphml(
            self.results['network']['graph'],
            output_path / 'music_network.graphml'
        )
        
        # Salva grafo (Pickle per preservare attributi Python)
        with open(output_path / 'music_network.pkl', 'wb') as f:
            pickle.dump(self.results['network']['graph'], f)
        
        print(f"\n✓ Risultati salvati in: {output_path}")
        
    def visualize_network(self, save_path: Optional[str] = None):
        """Visualizza il grafo musicale"""
        if 'network' not in self.results:
            raise ValueError("Eseguire process() prima di visualizzare")
        
        NetworkVisualizer.plot_network(
            self.results['network']['graph'],
            layout='spring',
            save_path=save_path
        )
    
    def generate_report(self, output_path: Optional[str] = None) -> str:
        """Genera report testuale completo dell'analisi"""
        if not self.results:
            raise ValueError("Eseguire process() prima di generare report")
        
        report_lines = [
            "="*80,
            "RECUP GENERALE - RAPPORTO DI ANALISI STRUTTURALE",
            "="*80,
            "",
            f"Audio: {self.results['metadata']['audio_path']}",
            f"Durata: {self.results['metadata']['duration']:.2f}s",
            f"Sample Rate: {self.results['metadata']['sample_rate']} Hz",
            "",
            "-"*80,
            "1. FEATURE EXTRACTION",
            "-"*80,
            f"Metodo: OpenL3 {'+ CPC' if self.use_cpc else '(solo)'}",
            f"Frame totali: {len(self.results['features']['embeddings'])}",
            f"Dimensione features: {self.results['features']['dimension']}",
            "",
            "-"*80,
            "2. DISCRETIZZAZIONE",
            "-"*80,
            f"Metodo: {'Sticky HDP-HMM' if self.use_hdp_hmm else 'Dirichlet Process Mixture Model'}",
            f"Stati sonori scoperti: {self.results['states']['n_states']}",
            f"Segmenti totali: {self.results['states']['statistics']['n_segments']}",
            f"Durata media segmento: {self.results['states']['statistics']['mean_duration']:.3f}s",
            f"Durata min/max: {self.results['states']['statistics']['min_duration']:.3f}s / "
            f"{self.results['states']['statistics']['max_duration']:.3f}s",
            "",
            "-"*80,
            "3. TOPOLOGIA DI RETE",
            "-"*80,
        ]
        
        metrics = self.results['network']['metrics']
        
        report_lines.extend([
            f"Nodi: {metrics['num_nodes']}",
            f"Archi: {metrics['num_edges']}",
            f"Densità: {metrics['density']:.4f}",
            f"Clustering medio: {metrics['avg_clustering']:.4f}",
            "",
            "CENTRALITÀ:",
            f"  Max in-degree: {metrics['max_in_degree']}",
            f"  Max out-degree: {metrics['max_out_degree']}",
            f"  Nodo hub (betweenness): {metrics.get('hub_node', 'N/A')}",
            "",
            "STRUTTURA COMUNITARIA:",
            f"  Modularità: {metrics['modularity']:.4f}",
            f"  Numero comunità: {metrics['num_communities']}",
            "",
            "ENTROPIA (Incertezza):",
            f"  Media: {metrics['mean_entropy']:.4f}",
            f"  Min/Max: {metrics['min_entropy']:.4f} / {metrics['max_entropy']:.4f}",
            "",
            "NAVIGABILITÀ:",
            f"  Path length medio: {metrics.get('avg_path_length', 0):.4f}",
            f"  Diametro: {metrics.get('diameter', 0)}",
            f"  Efficienza globale: {metrics.get('global_efficiency', 0):.4f}",
            "",
            "-"*80,
            "4. INTERPRETAZIONE MUSICOLOGICA",
            "-"*80,
            self.results['network']['interpretation'],
            "",
            "-"*80,
            "5. NODI RILEVANTI",
            "-"*80,
        ])
        
        important = self.results['network']['important_nodes']
        report_lines.extend([
            f"Hub strutturali (betweenness): {important['hub_nodes']}",
            f"Centri di attrazione (in-degree): {important['tonal_centers']}",
            "",
            "="*80,
            "FINE RAPPORTO",
            "="*80
        ])
        
        report = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"\n✓ Report salvato in: {output_path}")
        
        return report


def example_usage():
    """Esempio di utilizzo della pipeline completa"""
    
    print("\n" + "="*70)
    print("ESEMPIO: Pipeline Recup Generale su Audio Sintetico")
    print("="*70 + "\n")
    
    # === Genera Audio Sintetico per Demo ===
    import librosa
    import soundfile as sf
    
    print("Generazione audio di test...")
    
    sr = 22050
    duration = 30  # 30 secondi
    t = np.linspace(0, duration, int(sr * duration))
    
    # Simula struttura musicale semplice:
    # Sezione A (0-10s): La440 + Mi660
    # Sezione B (10-20s): Do523 + Sol784
    # Sezione A' (20-30s): La440 + Mi660 (ritorno)
    
    audio = np.zeros_like(t)
    
    # Sezione A (0-10s)
    mask_a1 = t < 10
    audio[mask_a1] = (
        np.sin(2 * np.pi * 440 * t[mask_a1]) +
        0.7 * np.sin(2 * np.pi * 659.25 * t[mask_a1])
    )
    
    # Sezione B (10-20s)
    mask_b = (t >= 10) & (t < 20)
    audio[mask_b] = (
        np.sin(2 * np.pi * 523.25 * t[mask_b]) +
        0.7 * np.sin(2 * np.pi * 783.99 * t[mask_b])
    )
    
    # Sezione A' (20-30s)
    mask_a2 = t >= 20
    audio[mask_a2] = (
        np.sin(2 * np.pi * 440 * t[mask_a2]) +
        0.7 * np.sin(2 * np.pi * 659.25 * t[mask_a2])
    )
    
    # Normalizza
    audio = audio / np.max(np.abs(audio)) * 0.8
    
    # Salva
    test_audio_path = "/home/claude/test_music.wav"
    sf.write(test_audio_path, audio, sr)
    print(f"✓ Audio salvato: {test_audio_path}\n")
    
    # === Esegui Pipeline ===
    
    # Configurazioni custom
    feature_cfg = FeatureConfig(
        sample_rate=sr,
        hop_size=0.1,
        openl3_embedding_size=512,  # Versione più leggera per demo
    )
    
    discret_cfg = DiscretizationConfig(
        alpha=3.0,  # Ci aspettiamo ~2-3 stati
        min_segment_duration=2.0  # Segmenti di almeno 2s
    )
    
    network_cfg = NetworkConfig(
        min_transition_count=1
    )
    
    # Crea pipeline
    pipeline = RecupGeneralePipeline(
        feature_config=feature_cfg,
        discretization_config=discret_cfg,
        network_config=network_cfg,
        use_cpc=True,
        use_hdp_hmm=False
    )
    
    # Processa
    results = pipeline.process(test_audio_path, verbose=True)
    
    # Genera report
    report = pipeline.generate_report()
    print("\n" + report)
    
    # Salva risultati
    pipeline.save_results("/home/claude/recup_output")
    
    print("\n" + "="*70)
    print("DEMO COMPLETATA CON SUCCESSO")
    print("="*70)
    
    return pipeline


if __name__ == "__main__":
    # Esegui esempio
    pipeline = example_usage()
    
    print("\n\nPer visualizzare il grafo (richiede display):")
    print("  pipeline.visualize_network(save_path='/home/claude/network_plot.png')")
    
    print("\nPer analizzare il tuo audio:")
    print("  pipeline = RecupGeneralePipeline()")
    print("  results = pipeline.process('path/to/your/audio.wav')")