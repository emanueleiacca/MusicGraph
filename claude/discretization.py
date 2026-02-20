"""
Modulo per Discretizzazione Non Supervisionata
Implementa Sticky HDP-HMM per la scoperta autonoma di stati sonori
Fase 2 della pipeline Recup Generale
"""

import numpy as np
from typing import Optional, Tuple, List
from dataclasses import dataclass
import warnings

# Per HDP-HMM usiamo pyhsmm (se disponibile) o implementazione custom
try:
    import pyhsmm
    from pyhsmm.basic.distributions import Gaussian
    from pyhsmm.util.text import progprint_xrange
    HAS_PYHSMM = True
except ImportError:
    HAS_PYHSMM = False
    warnings.warn("pyhsmm non disponibile. Usando implementazione semplificata DPMM.")

from sklearn.mixture import BayesianGaussianMixture
from scipy.stats import mode


@dataclass
class DiscretizationConfig:
    """Configurazione per la discretizzazione"""
    # Parametri HDP-HMM
    alpha: float = 5.0  # Concentrazione (quanti stati aspettarsi)
    gamma: float = 10.0  # Iperparametro del processo
    kappa: float = 50.0  # Sticky parameter (persistenza stati)
    
    # Parametri DPMM fallback
    n_components_max: int = 50  # Numero massimo di componenti
    covariance_type: str = "full"
    
    # Preprocessing
    normalize_features: bool = True
    min_segment_duration: float = 0.3  # secondi minimi per segmento
    

class StickyHDPHMM:
    """
    Wrapper per Sticky HDP-HMM usando pyhsmm
    Modella transizioni tra stati con preferenza per auto-transizioni
    """
    
    def __init__(self, config: DiscretizationConfig):
        if not HAS_PYHSMM:
            raise ImportError(
                "pyhsmm richiesto per HDP-HMM. "
                "Installare con: pip install pyhsmm --break-system-packages"
            )
        
        self.config = config
        self.model = None
        self.state_sequence = None
        
    def fit(self, features: np.ndarray, n_iterations: int = 100) -> 'StickyHDPHMM':
        """
        Addestra il modello HDP-HMM sui features
        
        Args:
            features: array [time, feature_dim]
            n_iterations: iterazioni Gibbs sampling
        """
        obs_dim = features.shape[1]
        
        # Definisci prior sulle emissioni (Gaussiane)
        obs_hypparams = {
            'mu_0': np.zeros(obs_dim),
            'sigma_0': np.eye(obs_dim),
            'kappa_0': 0.01,
            'nu_0': obs_dim + 2
        }
        
        # Costruisci modello Sticky HDP-HMM
        self.model = pyhsmm.models.WeakLimitStickyHDPHMM(
            alpha=self.config.alpha,
            gamma=self.config.gamma,
            kappa=self.config.kappa,
            init_state_concentration=1.0,
            obs_distns=[Gaussian(**obs_hypparams)],
        )
        
        # Aggiungi i dati
        self.model.add_data(features)
        
        # Gibbs sampling
        print(f"Eseguendo {n_iterations} iterazioni Gibbs sampling...")
        for _ in progprint_xrange(n_iterations):
            self.model.resample_model()
        
        # Estrai sequenza di stati
        self.state_sequence = self.model.states_list[0].stateseq
        
        return self
    
    def predict(self) -> np.ndarray:
        """Ritorna la sequenza di stati discretizzati"""
        if self.state_sequence is None:
            raise ValueError("Modello non addestrato. Chiamare fit() prima.")
        return self.state_sequence
    
    def get_num_states(self) -> int:
        """Ritorna il numero di stati unici scoperti"""
        return len(np.unique(self.state_sequence))
    
    def get_transition_matrix(self) -> np.ndarray:
        """Calcola la matrice di transizione empirica"""
        states = self.state_sequence
        n_states = len(np.unique(states))
        
        # Matrice di transizione
        trans_matrix = np.zeros((n_states, n_states))
        
        for i in range(len(states) - 1):
            trans_matrix[states[i], states[i+1]] += 1
        
        # Normalizza per ottenere probabilità
        row_sums = trans_matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # Evita divisione per zero
        trans_matrix = trans_matrix / row_sums
        
        return trans_matrix


class DirichletProcessMM:
    """
    Dirichlet Process Mixture Model (fallback se pyhsmm non disponibile)
    Usa BayesianGaussianMixture di scikit-learn con prior di Dirichlet
    """
    
    def __init__(self, config: DiscretizationConfig):
        self.config = config
        
        # Modello Bayesiano con prior di Dirichlet
        self.model = BayesianGaussianMixture(
            n_components=config.n_components_max,
            covariance_type=config.covariance_type,
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=config.alpha,
            max_iter=200,
            n_init=3,
            random_state=42
        )
        
        self.labels = None
        
    def fit(self, features: np.ndarray) -> 'DirichletProcessMM':
        """Addestra il modello DPMM"""
        self.model.fit(features)
        self.labels = self.model.predict(features)
        return self
    
    def predict(self) -> np.ndarray:
        """Ritorna le labels dei cluster"""
        return self.labels
    
    def get_num_states(self) -> int:
        """Numero di stati effettivamente utilizzati"""
        # Il modello può convergere su meno componenti del massimo
        weights = self.model.weights_
        active_components = np.sum(weights > 0.01)
        return int(active_components)


class TemporalSmoothing:
    """
    Post-processing per garantire coerenza temporale
    Rimuove segmenti troppo brevi e applica smoothing
    """
    
    @staticmethod
    def apply_median_filter(labels: np.ndarray, window_size: int = 5) -> np.ndarray:
        """Filtro mediano per rimuovere fluttuazioni spurie"""
        smoothed = np.copy(labels)
        
        for i in range(len(labels)):
            start = max(0, i - window_size // 2)
            end = min(len(labels), i + window_size // 2 + 1)
            window = labels[start:end]
            smoothed[i] = mode(window, keepdims=True)[0][0]
        
        return smoothed
    
    @staticmethod
    def merge_short_segments(
        labels: np.ndarray,
        timestamps: np.ndarray,
        min_duration: float
    ) -> np.ndarray:
        """
        Unisce segmenti più corti della durata minima con i vicini
        """
        merged = np.copy(labels)
        
        # Trova boundaries
        changes = np.where(np.diff(labels) != 0)[0] + 1
        boundaries = np.concatenate([[0], changes, [len(labels)]])
        
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            
            duration = timestamps[end - 1] - timestamps[start]
            
            if duration < min_duration and i > 0:
                # Unisci con segmento precedente
                merged[start:end] = merged[start - 1]
        
        return merged


class AudioDiscretizer:
    """
    Classe principale per la discretizzazione audio
    Supporta sia HDP-HMM che DPMM
    """
    
    def __init__(
        self,
        config: Optional[DiscretizationConfig] = None,
        use_hdp_hmm: bool = True
    ):
        self.config = config or DiscretizationConfig()
        self.use_hdp_hmm = use_hdp_hmm and HAS_PYHSMM
        
        if use_hdp_hmm and not HAS_PYHSMM:
            warnings.warn("HDP-HMM non disponibile, usando DPMM")
            self.use_hdp_hmm = False
        
        self.model = None
        self.state_sequence = None
        self.n_states = None
        
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """Normalizza features (z-score)"""
        if not self.config.normalize_features:
            return features
        
        mean = np.mean(features, axis=0, keepdims=True)
        std = np.std(features, axis=0, keepdims=True)
        std[std == 0] = 1  # Evita divisione per zero
        
        return (features - mean) / std
    
    def fit_predict(
        self,
        features: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
        n_iterations: int = 100
    ) -> Tuple[np.ndarray, int]:
        """
        Discretizza le feature in stati sonori
        
        Args:
            features: [time, feature_dim]
            timestamps: array di timestamp (per temporal smoothing)
            n_iterations: solo per HDP-HMM
            
        Returns:
            state_sequence: array di labels [time]
            n_states: numero di stati unici
        """
        # Normalizza
        features_norm = self._normalize_features(features)
        
        # Scelta del modello
        if self.use_hdp_hmm:
            print("Usando Sticky HDP-HMM per discretizzazione...")
            self.model = StickyHDPHMM(self.config)
            self.model.fit(features_norm, n_iterations)
        else:
            print("Usando DPMM per discretizzazione...")
            self.model = DirichletProcessMM(self.config)
            self.model.fit(features_norm)
        
        # Predizione
        self.state_sequence = self.model.predict()
        
        # Post-processing temporale
        if timestamps is not None:
            print("Applicando smoothing temporale...")
            
            # Filtro mediano
            self.state_sequence = TemporalSmoothing.apply_median_filter(
                self.state_sequence
            )
            
            # Merge segmenti corti
            self.state_sequence = TemporalSmoothing.merge_short_segments(
                self.state_sequence,
                timestamps,
                self.config.min_segment_duration
            )
        
        # Rinumera stati sequenzialmente
        unique_states = np.unique(self.state_sequence)
        state_map = {old: new for new, old in enumerate(unique_states)}
        self.state_sequence = np.array([state_map[s] for s in self.state_sequence])
        
        self.n_states = len(unique_states)
        
        print(f"Scoperti {self.n_states} stati sonori unici")
        
        return self.state_sequence, self.n_states
    
    def get_segment_statistics(self, timestamps: np.ndarray) -> dict:
        """Calcola statistiche sui segmenti identificati"""
        if self.state_sequence is None:
            raise ValueError("Eseguire fit_predict prima")
        
        # Trova boundaries
        changes = np.where(np.diff(self.state_sequence) != 0)[0] + 1
        boundaries = np.concatenate([[0], changes, [len(self.state_sequence)]])
        
        durations = []
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            duration = timestamps[end - 1] - timestamps[start]
            durations.append(duration)
        
        return {
            'n_segments': len(durations),
            'mean_duration': np.mean(durations),
            'median_duration': np.median(durations),
            'min_duration': np.min(durations),
            'max_duration': np.max(durations),
            'std_duration': np.std(durations)
        }
    
    def get_state_prototypes(self, features: np.ndarray) -> np.ndarray:
        """
        Calcola i prototipi (baricentri) di ogni stato nello spazio delle feature
        
        Returns:
            prototypes: [n_states, feature_dim]
        """
        if self.state_sequence is None:
            raise ValueError("Eseguire fit_predict prima")
        
        prototypes = np.zeros((self.n_states, features.shape[1]))
        
        for state in range(self.n_states):
            mask = self.state_sequence == state
            if np.any(mask):
                prototypes[state] = np.mean(features[mask], axis=0)
        
        return prototypes


if __name__ == "__main__":
    # Test della discretizzazione
    print("=== Test Discretizzazione Pipeline ===\n")
    
    # Genera dati sintetici: 3 stati con transizioni
    np.random.seed(42)
    
    # Stato 1: feature intorno a [0, 0]
    state1 = np.random.randn(100, 10) * 0.5
    
    # Stato 2: feature intorno a [5, 5]
    state2 = np.random.randn(80, 10) * 0.5 + 5
    
    # Stato 3: feature intorno a [-3, 3]
    state3 = np.random.randn(70, 10) * 0.5 + np.array([-3, 3, 0, 0, 0, 0, 0, 0, 0, 0])
    
    # Concatena in sequenza temporale
    features = np.vstack([state1, state2, state3, state1, state2])
    timestamps = np.arange(len(features)) * 0.1
    
    print(f"Features shape: {features.shape}")
    print(f"Timestamps shape: {timestamps.shape}")
    
    # Discretizza
    config = DiscretizationConfig(alpha=3.0)
    discretizer = AudioDiscretizer(config, use_hdp_hmm=False)
    
    state_seq, n_states = discretizer.fit_predict(features, timestamps)
    
    print(f"\nStati scoperti: {n_states}")
    print(f"Sequenza stati (primi 30): {state_seq[:30]}")
    
    # Statistiche
    stats = discretizer.get_segment_statistics(timestamps)
    print(f"\nStatistiche segmenti:")
    for key, val in stats.items():
        print(f"  {key}: {val:.3f}")
    
    # Prototipi
    prototypes = discretizer.get_state_prototypes(features)
    print(f"\nPrototipi shape: {prototypes.shape}")
    
    print("\n✓ Discretizzazione funzionante!")