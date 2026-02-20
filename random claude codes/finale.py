from __future__ import annotations

import argparse
from typing import Dict, Any, Tuple, List

import numpy as np
from sklearn.decomposition import FactorAnalysis

# ------------------------------------------------------------
# Imports from your existing modules
# ------------------------------------------------------------

# Step 1–3: audio, frame features, event detection
from step1to3 import (
    SR,
    HOP_LENGTH,
    load_and_clean_audio,
    extract_frame_features,
    detect_events,
)

# Hybrid feature weighting + DP-GMM + Sticky-HMM + hybrid network
from Hybrid_Features_v2 import (
    reweight_features_for_structure,
    cluster_events_dp_gmm,
    smooth_states_sticky_hmm,
    build_hybrid_network,
)

# Complexity measures, parameter estimation, pruning, temporal network
from musical_state_inference import (
    estimate_feature_complexity,
    estimate_optimal_parameters,
    prune_states_by_fraction,
    transition_matrix_from_states,
    adjacency_from_transition,
    compute_network_statistics,
)

# Structural repetition via SSM
from structural_state_inference import (
    compute_self_similarity_matrix,
    estimate_structural_complexity,
)


# ------------------------------------------------------------
# Main end-to-end analysis function
# ------------------------------------------------------------

def analyze_track_end_to_end(
    audio_path: str,
    event_mode: str = "beat",   # "beat" or "onset"
    min_events: int = 8,
    target_min_states: int = 30,
    target_max_states: int = 80,
    similarity_top_k: int = 8,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Full pipeline from audio file to Complex System representation.

    Args
    ----
    audio_path:
        Path to audio file.
    event_mode:
        "beat" or "onset" for event segmentation.
    min_events:
        Minimum number of events; if onset mode yields too few, it falls
        back to beat tracking (handled inside detect_events).
    target_min_states, target_max_states:
        Desired lower/upper range for the number of structural states.
        Used as guidance in estimate_optimal_parameters.
    similarity_top_k:
        Number of top-k similarity neighbors per state in the hybrid
        graph (wormhole connections).
    random_state:
        Random seed for FactorAnalysis and DP-GMM.

    Returns
    -------
    results : dict
        Nested dictionary with keys:

        - "audio":
            { "path", "sr", "duration_sec", "n_frames", "n_events" }

        - "features":
            {
              "frame_feats", "feature_names",
              "event_feats_raw", "event_feats_weighted",
              "event_idx", "durations_frames",
              "latent_Z"
            }

        - "complexity":
            {
              "feature_complexity",    # intrinsic feature complexity
              "structural_complexity", # SSM-based repetition metrics
              "params",                # all adaptive clustering params
            }

        - "states":
            {
              "raw_labels",
              "states_full",           # after HMM smoothing
              "states_pruned",         # after pruning tiny states
              "kept_states",           # mapping of kept state IDs
              "occupancies",           # normalized state occupancies
            }

        - "networks":
            {
              "hybrid": {
                  "adjacency",         # adjacency matrix
                  "metadata",          # clustering coeff, etc.
              },
              "temporal_only": {
                  "transition_matrix",
                  "adjacency",
                  "stats",             # density, degree stats, ...
              },
              "SSM": SSM_matrix
            }
    """
    # --------------------------------------------------------
    # 1) LOAD + CLEAN AUDIO
    # --------------------------------------------------------
    y, sr = load_and_clean_audio(audio_path, sr=SR)
    if y.size == 0:
        raise ValueError(f"Audio '{audio_path}' appears to be empty or unreadable.")

    audio_duration_sec = float(len(y) / sr)

    # --------------------------------------------------------
    # 2) FRAME-LEVEL FEATURES
    # --------------------------------------------------------
    frame_feats, feature_names = extract_frame_features(y, sr, hop_length=HOP_LENGTH)
    n_frames, n_frame_features = frame_feats.shape

    # --------------------------------------------------------
    # 3) EVENT DETECTION & EVENT-LEVEL FEATURES
    # --------------------------------------------------------
    event_feats, event_idx, durations = detect_events(
        y=y,
        frame_feats=frame_feats,
        sr=sr,
        hop_length=HOP_LENGTH,
        mode=event_mode,
        min_events=min_events,
    )
    n_events, n_event_features = event_feats.shape

    if n_events == 0:
        raise RuntimeError(
            "No events detected. Try a different event_mode ('beat'/'onset') "
            "or a different track."
        )

    # --------------------------------------------------------
    # 4) STRUCTURE-WEIGHTED FEATURES (IDENTITY FIX)
    #    Emphasize harmony & rhythm, de-emphasize timbre.
    # --------------------------------------------------------
    X_weighted = reweight_features_for_structure(
        event_feats=event_feats,
        feature_names=feature_names,
        harmonic_weight=4.0,
        rhythmic_weight=2.5,
        timbre_weight=0.5,
    )

    # --------------------------------------------------------
    # 5) STRUCTURAL REPETITION: SELF-SIMILARITY MATRIX (SSM)
    # --------------------------------------------------------
    SSM = compute_self_similarity_matrix(X_weighted, window_size=3)
    structural_complexity = estimate_structural_complexity(SSM)

    # --------------------------------------------------------
    # 6) INTRINSIC COMPLEXITY & ADAPTIVE PARAMETERS
    #    Measured on structure-weighted event features.
    # --------------------------------------------------------
    feature_complexity = estimate_feature_complexity(X_weighted)

    params = estimate_optimal_parameters(
        event_feats=X_weighted,
        audio_duration_sec=audio_duration_sec,
        target_min_states=target_min_states,
        target_max_states=target_max_states,
    )

    # Sanity: extract commonly used parameters
    n_factors = int(max(2, params.get("n_factors", 8)))
    dp_concentration = float(params.get("dp_concentration", 1.5))
    max_components = int(params.get("max_components", target_max_states))
    rare_min_count = int(params.get("rare_min_count", 3))
    rare_merge_dist = float(params.get("rare_merge_dist", 8.0))
    sticky_kappa = float(params.get("sticky_kappa", 15.0))
    dirichlet_alpha = float(params.get("dirichlet_alpha", 0.5))
    adaptive_kappa = bool(params.get("adaptive_kappa", True))
    prune_min_fraction = float(params.get("prune_min_fraction", 0.01))
    T_min_prob = float(params.get("T_min_prob", 0.02))

    # --------------------------------------------------------
    # 7) LATENT SPACE VIA FACTOR ANALYSIS
    # --------------------------------------------------------
    fa = FactorAnalysis(
        n_components=n_factors,
        random_state=random_state,
    )
    Z = fa.fit_transform(X_weighted)

    # --------------------------------------------------------
    # 8) STATE INFERENCE: DP-GMM + STICKY-HMM
    # --------------------------------------------------------
    raw_labels, _dp_model = cluster_events_dp_gmm(
        event_feats=Z,
        dp_concentration=dp_concentration,
        max_components=max_components,
        rare_min_count=rare_min_count,
        rare_merge_dist=rare_merge_dist,
        random_state=random_state,
    )

    states_full = smooth_states_sticky_hmm(
        labels=raw_labels,
        event_feats=Z,
        kappa_base=sticky_kappa,
        alpha=dirichlet_alpha,
        adaptive_kappa=adaptive_kappa,
    )

    # --------------------------------------------------------
    # 9) OPTIONAL PRUNING OF TINY STATES
    # --------------------------------------------------------
    states_pruned, kept_states = prune_states_by_fraction(
        states_full,
        min_fraction=prune_min_fraction,
    )

    unique_states, counts = np.unique(states_pruned, return_counts=True)
    occupancies = counts / float(len(states_pruned))

    # --------------------------------------------------------
    # 10a) HYBRID NETWORK: TEMPORAL + SIMILARITY
    # --------------------------------------------------------
    A_hybrid, net_meta_hybrid = build_hybrid_network(
        states=states_pruned,
        event_feats=Z,
        similarity_threshold=0.3,  # used if use_top_k=False
        use_top_k=True,
        top_k=similarity_top_k,
    )

    # --------------------------------------------------------
    # 10b) TEMPORAL-ONLY NETWORK FOR COMPARISON
    # --------------------------------------------------------
    T_temporal = transition_matrix_from_states(states_pruned)
    A_temporal = adjacency_from_transition(
        T_mat=T_temporal,
        min_prob=T_min_prob,
        remove_self_loops=True,
    )
    temporal_stats = compute_network_statistics(A_temporal, states_pruned)

    # --------------------------------------------------------
    # PACK RESULTS
    # --------------------------------------------------------
    results: Dict[str, Any] = {
        "audio": {
            "path": audio_path,
            "sr": sr,
            "duration_sec": audio_duration_sec,
            "n_frames": n_frames,
            "n_events": n_events,
        },
        "features": {
            "frame_feats": frame_feats,
            "feature_names": feature_names,
            "event_feats_raw": event_feats,
            "event_feats_weighted": X_weighted,
            "event_idx": event_idx,
            "durations_frames": durations,
            "latent_Z": Z,
        },
        "complexity": {
            "feature_complexity": feature_complexity,
            "structural_complexity": structural_complexity,
            "params": params,
        },
        "states": {
            "raw_labels": raw_labels,
            "states_full": states_full,
            "states_pruned": states_pruned,
            "kept_states": kept_states,
            "occupancies": occupancies,
        },
        "networks": {
            "hybrid": {
                "adjacency": A_hybrid,
                "metadata": net_meta_hybrid,
            },
            "temporal_only": {
                "transition_matrix": T_temporal,
                "adjacency": A_temporal,
                "stats": temporal_stats,
            },
            "SSM": SSM,
        },
    }

    return results


# ------------------------------------------------------------
# Simple CLI usage
# ------------------------------------------------------------

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze a track as a Complex System."
    )
    parser.add_argument("audio", help="Path to audio file (wav/mp3/etc.)")
    parser.add_argument(
        "--mode",
        choices=["beat", "onset"],
        default="beat",
        help="Event detection mode (default: beat)",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=8,
        help="Top-k similarity neighbors per state in hybrid graph.",
    )
    args = parser.parse_args()

    res = analyze_track_end_to_end(
        audio_path=args.audio,
        event_mode=args.mode,
        similarity_top_k=args.topk,
    )

    audio_info = res["audio"]
    hybrid_meta = res["networks"]["hybrid"]["metadata"]
    temporal_stats = res["networks"]["temporal_only"]["stats"]

    print("\n=== AUDIO ===")
    print(f"Path       : {audio_info['path']}")
    print(f"Duration   : {audio_info['duration_sec']:.2f} s")
    print(f"Frames     : {audio_info['n_frames']}")
    print(f"Events     : {audio_info['n_events']}")

    print("\n=== COMPLEXITY ===")
    print("Feature complexity (overall):",
          res["complexity"]["feature_complexity"].get("overall_complexity", None))
    print("Structural complexity:",
          res["complexity"]["structural_complexity"].get("structural_complexity", None))

    print("\n=== NETWORKS ===")
    print("Temporal-only density :",
          temporal_stats.get("density", None))
    print("Hybrid clustering coef:",
          hybrid_meta.get("clustering_coefficient", None))
    print("Hybrid density        :",
          hybrid_meta.get("density", None))


if __name__ == "__main__":
    _cli()
