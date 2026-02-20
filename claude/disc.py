# ============================================================================
# DISCRETIZATION (da discretization.py)
# ============================================================================

from sklearn.mixture import BayesianGaussianMixture
from scipy.stats import mode
import warnings

@dataclass
class DiscretizationConfig:
    alpha: float = 5.0
    gamma: float = 10.0
    kappa: float = 50.0
    n_components_max: int = 50
    covariance_type: str = "full"
    normalize_features: bool = True
    min_segment_duration: float = 0.3

class DirichletProcessMM:
    def __init__(self, config: DiscretizationConfig):
        self.config = config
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
        self.model.fit(features)
        self.labels = self.model.predict(features)
        return self
    
    def predict(self) -> np.ndarray:
        return self.labels
    
    def get_num_states(self) -> int:
        weights = self.model.weights_
        active_components = np.sum(weights > 0.01)
        return int(active_components)

class TemporalSmoothing:
    @staticmethod
    def apply_median_filter(labels: np.ndarray, window_size: int = 5) -> np.ndarray:
        smoothed = np.copy(labels)
        for i in range(len(labels)):
            start = max(0, i - window_size // 2)
            end = min(len(labels), i + window_size // 2 + 1)
            window = labels[start:end]
            smoothed[i] = mode(window, keepdims=True)[0][0]
        return smoothed
    
    @staticmethod
    def merge_short_segments(labels: np.ndarray, timestamps: np.ndarray, min_duration: float) -> np.ndarray:
        merged = np.copy(labels)
        changes = np.where(np.diff(labels) != 0)[0] + 1
        boundaries = np.concatenate([[0], changes, [len(labels)]])
        
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            duration = timestamps[end - 1] - timestamps[start]
            
            if duration < min_duration and i > 0:
                merged[start:end] = merged[start - 1]
        
        return merged

class AudioDiscretizer:
    def __init__(self, config: Optional[DiscretizationConfig] = None, use_hdp_hmm: bool = False):
        self.config = config or DiscretizationConfig()
        self.use_hdp_hmm = False  # Sempre False per compatibilità
        self.model = None
        self.state_sequence = None
        self.n_states = None
        
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        if not self.config.normalize_features:
            return features
        mean = np.mean(features, axis=0, keepdims=True)
        std = np.std(features, axis=0, keepdims=True)
        std[std == 0] = 1
        return (features - mean) / std
    
    def fit_predict(self, features: np.ndarray, timestamps: Optional[np.ndarray] = None, n_iterations: int = 100) -> Tuple[np.ndarray, int]:
        features_norm = self._normalize_features(features)
        
        print("Usando DPMM per discretizzazione...")
        self.model = DirichletProcessMM(self.config)
        self.model.fit(features_norm)
        self.state_sequence = self.model.predict()
        
        if timestamps is not None:
            print("Applicando smoothing temporale...")
            self.state_sequence = TemporalSmoothing.apply_median_filter(self.state_sequence)
            self.state_sequence = TemporalSmoothing.merge_short_segments(
                self.state_sequence, timestamps, self.config.min_segment_duration
            )
        
        unique_states = np.unique(self.state_sequence)
        state_map = {old: new for new, old in enumerate(unique_states)}
        self.state_sequence = np.array([state_map[s] for s in self.state_sequence])
        self.n_states = len(unique_states)
        
        print(f"Scoperti {self.n_states} stati sonori unici")
        return self.state_sequence, self.n_states
    
    def get_segment_statistics(self, timestamps: np.ndarray) -> dict:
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
        prototypes = np.zeros((self.n_states, features.shape[1]))
        for state in range(self.n_states):
            mask = self.state_sequence == state
            if np.any(mask):
                prototypes[state] = np.mean(features[mask], axis=0)
        return prototypes

print("✓ Discretization classes loaded")