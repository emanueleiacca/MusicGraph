import numpy as np
import librosa

def debug_step1_audio(y: np.ndarray, sr: int) -> None:
    import numpy as np
    import librosa

    print("=== STEP 1: AUDIO ===")
    duration_sec = len(y) / sr
    print(f"Duration: {duration_sec:.2f} s ({duration_sec/60:.2f} min)")
    print(f"Sample rate: {sr} Hz")
    print(f"Shape: {y.shape}")

    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    rms = float(np.sqrt(np.mean(y**2))) if y.size > 0 else 0.0
    print(f"Peak level: {peak:.4f}")
    print(f"RMS level:  {rms:.4f}")

    # Rough spectral centroid over the whole track
    if y.size > 0:
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=1024))**2
        cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
        print(f"Spectral centroid (mean): {np.mean(cent):.1f} Hz")
        print(f"Spectral centroid (std):  {np.std(cent):.1f} Hz")

    print()

# debug_step1_audio(y, sr)

def debug_step2_features(frame_feats: np.ndarray, feature_names) -> None:
    import numpy as np

    print("=== STEP 2: FRAME FEATURES ===")
    if frame_feats.size == 0:
        print("No frames!")
        return

    n_frames, n_features = frame_feats.shape
    print(f"Frames:   {n_frames}")
    print(f"Features: {n_features}")

    print("First 10 feature names:")
    print(feature_names[:10])

    mean_per_feat = frame_feats.mean(axis=0)
    std_per_feat = frame_feats.std(axis=0)

    print(f"Global mean of |features|: {np.mean(np.abs(mean_per_feat)):.3f}")
    print(f"Global mean std of features: {np.mean(std_per_feat):.3f}")

    print("Example feature stats:")
    for idx in [0, 1, 2]:
        if idx < n_features:
            print(
                f"  {feature_names[idx]}: mean={mean_per_feat[idx]:.3f}, "
                f"std={std_per_feat[idx]:.3f}"
            )

    print()

# debug_step2_features(frame_feats, feature_names)

def debug_step3_events(
    event_feats: np.ndarray,
    event_idx: np.ndarray,
    durations: np.ndarray,
    sr: int,
    hop_length: int,
) -> None:
    import numpy as np

    print("=== STEP 3: EVENTS ===")
    n_events = event_feats.shape[0]
    print(f"Events: {n_events}")

    if n_events == 0:
        print("No events detected!")
        print()
        return

    # Durata in frame e in secondi
    dur_frames = durations
    dur_sec = durations * hop_length / sr

    print(f"Duration per event (frames): mean={dur_frames.mean():.2f}, "
          f"min={dur_frames.min()}, max={dur_frames.max()}")
    print(f"Duration per event (sec):    mean={dur_sec.mean():.3f}, "
          f"min={dur_sec.min():.3f}, max={dur_sec.max():.3f}")

    # Copertura temporale
    first_event_t = event_idx[0] * hop_length / sr
    last_event_t = event_idx[-1] * hop_length / sr
    print(f"First event at: {first_event_t:.2f} s")
    print(f"Last event at:  {last_event_t:.2f} s")

    # Check feature dimension
    print(f"Event feature shape: {event_feats.shape}")

    print()

# debug_step3_events(event_feats, event_idx, durations, sr, hop_length=512)

def debug_step4_states(raw_labels: np.ndarray, states: np.ndarray) -> None:
    import numpy as np

    print("=== STEP 4: STATES (DP-GMM + sticky-HMM) ===")

    if raw_labels.size == 0:
        print("No events → no states.")
        print()
        return

    raw_labels = np.asarray(raw_labels, dtype=int)
    states = np.asarray(states, dtype=int)

    # Clusters DP-GMM
    uniq_raw, counts_raw = np.unique(raw_labels, return_counts=True)
    print(f"DP-GMM clusters (after merge): {len(uniq_raw)}")
    print("Top 5 clusters by count (cluster_id: count):")
    order = np.argsort(-counts_raw)
    for i in order[:5]:
        print(f"  {uniq_raw[i]} : {counts_raw[i]}")

    # Stati finali HMM
    uniq_states, counts_states = np.unique(states, return_counts=True)
    print(f"\nFinal HMM states: {len(uniq_states)}")
    total = counts_states.sum()
    print("Top 5 states by occupancy (state_id: count, frac):")
    order2 = np.argsort(-counts_states)
    for i in order2[:5]:
        frac = counts_states[i] / total
        print(f"  {uniq_states[i]} : {counts_states[i]} ({frac:.3f})")

    # Self-transition ratio
    n_events = len(states)
    if n_events > 1:
        same = np.sum(states[1:] == states[:-1])
        self_trans_ratio = same / (n_events - 1)
        print(f"\nSelf-transition ratio: {self_trans_ratio:.3f}")
    else:
        print("\nSelf-transition ratio: n/a (less than 2 events)")

    # Simple transition counts (just a few)
    from collections import Counter
    trans = Counter()
    for a, b in zip(states[:-1], states[1:]):
        trans[(a, b)] += 1

    print("\nExample transitions (top 10): (a -> b): count")
    for (a, b), c in trans.most_common(10):
        print(f"  {a} -> {b} : {c}")

    print()

# debug_step4_states(raw_labels, states)
