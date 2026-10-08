#!/usr/bin/env python3
'''
Build an Eelbrain NDVar from acoustic features and character annotations for each block.

Workflow:
1. Read character_annotations/block_<n>.csv to get token onsets, sentence onsets, character frequency, and surprisal.
2. Read envelope_envPeak_ratePeak/block_<n>.npz to get env, envelope_peak, and rate_peak.
3. Use the env length as the standard 100 Hz time-axis length for the block.
4. Map token onset seconds to 100 Hz sample indices, then scatter w_onsets, s_onsets, neg_log2_frequency,
   and surprisal into sparse time series.
5. Stack 7 features in fixed FEATURE_NAMES order and wrap them as a feature x time Eelbrain NDVar.
6. Save one pickle per block for TRF and ERP scripts.

Input data:
- stimuli/character_annotations/block_<n>.csv
- stimuli/envelope_envPeak_ratePeak/block_<n>.npz

Output data:
- stimuli/eelbrain_stimuli_ndvar/block_<n>_stim_ndvar.pkl
'''

import pickle
from pathlib import Path
import eelbrain
import numpy as np
import pandas as pd


# ========= Fixed configuration =========
# Derive the project root from the script location so the script can run from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
STIMULI_ROOT = PROJECT_ROOT / "stimuli"

# character_annotations already combines token onsets, sentence onsets, character frequency, and surprisal.
ANNOTATION_DIR = STIMULI_ROOT / "character_annotations"
ENV_DIR = STIMULI_ROOT / "envelope_envPeak_ratePeak"

OUTPUT_DIR = STIMULI_ROOT / "eelbrain_stimuli_ndvar"

BLOCKS = list(range(1, 9))
FS_RE = 100

# Names and row order for the 7 features; must match the vstack order in build_block_ndvar().
FEATURE_NAMES = [
    "env",
    "envelope_peak",
    "rate_peak",
    "w_onsets",
    "s_onsets",
    "neg_log2_frequency",
    "surprisal",
]

# ============================================


def assign_onset_values(n_samples, onset_idx, values):
    """
    Scatter per-token values onto a zero-filled time axis with length n_samples.

    Args:
        n_samples: Target time-axis length.
        onset_idx: Onset sample index for each token.
        values: Value to write at each token onset.

    Returns:
        out: One-dimensional sparse time series.
        dropped: Number of tokens outside the time-axis range.
    """
    out = np.zeros(n_samples, dtype=np.float64)
    dropped = 0
    for idx, val in zip(onset_idx, values):
        if 0 <= idx < n_samples:
            out[idx] = val
        else:
            dropped += 1
    return out, dropped


def load_acoustic_features(path_obj):
    """Read precomputed env, envelope_peak, and rate_peak from step 1."""
    with np.load(path_obj) as acoustic_npz:
        env = acoustic_npz["env"].astype(np.float64)
        envelope_peak = acoustic_npz["envelope_peak"].astype(np.float64)
        rate_peak = acoustic_npz["rate_peak"].astype(np.float64)

    lengths = {len(env), len(envelope_peak), len(rate_peak)}
    if len(lengths) != 1:
        raise ValueError(
            f"Acoustic feature length mismatch in {path_obj}: "
            f"env={len(env)}, envelope_peak={len(envelope_peak)}, rate_peak={len(rate_peak)}"
        )
    # Clean non-finite values to prevent a single NaN/Inf from entering NDVar and model fitting.
    env = np.nan_to_num(env, nan=0.0, posinf=0.0, neginf=0.0)
    envelope_peak = np.nan_to_num(envelope_peak, nan=0.0, posinf=0.0, neginf=0.0)
    rate_peak = np.nan_to_num(rate_peak, nan=0.0, posinf=0.0, neginf=0.0)

    return env, envelope_peak, rate_peak


def load_block_inputs():
    """Read character annotation tables by block and record the corresponding acoustic npz paths."""
    block_items = []

    for block in BLOCKS:
        annotation_path = ANNOTATION_DIR / f"block_{block}.csv"
        env_path = ENV_DIR / f"block_{block}.npz"

        annotation_df = pd.read_csv(annotation_path, sep="\t")

        # Continuous acoustic arrays are loaded per block in build_block_ndvar() to reduce peak memory use.
        block_items.append(
            {
                "block": block,
                "annotation_df": annotation_df,
                "env_path": env_path,
            }
        )

    return block_items


def build_block_ndvar(item):
    """
    Convert one block's annotations and acoustic features to a (7, n_times) Eelbrain NDVar.

    Args:
        item: One block dictionary returned by load_block_inputs().

    Returns:
        (block, ndvar, n_samples, n_tokens), used for saving and logging.
    """
    block = item["block"]
    annotation_df = item["annotation_df"].copy()

    n_tokens = len(annotation_df)

    token_onset = annotation_df["onset"].to_numpy(dtype=np.float64)
    s_onsets = annotation_df["s_onsets"].to_numpy(dtype=np.float64).copy()

    neg_log2_freq = annotation_df["neg_log2_frequency"].to_numpy(dtype=np.float64).copy()
    surp = annotation_df["surprisal"].to_numpy(dtype=np.float64).copy()

    w_onsets = np.ones(n_tokens, dtype=np.float64)
    s_onsets = np.nan_to_num(s_onsets, nan=0.0, posinf=0.0, neginf=0.0)
    neg_log2_freq = np.nan_to_num(neg_log2_freq, nan=0.0, posinf=0.0, neginf=0.0)
    surp = np.nan_to_num(surp, nan=0.0, posinf=0.0, neginf=0.0)

    env, envelope_peak, rate_peak = load_acoustic_features(item["env_path"])

    n_samples = len(env)
    onset_idx = (token_onset * FS_RE).astype(int)

    w_series, dropped_w = assign_onset_values(n_samples, onset_idx, w_onsets)
    s_series, dropped_s = assign_onset_values(n_samples, onset_idx, s_onsets)
    freq_series, dropped_f = assign_onset_values(n_samples, onset_idx, neg_log2_freq)
    surp_series, dropped_sp = assign_onset_values(n_samples, onset_idx, surp)

    # Row order must match FEATURE_NAMES; downstream scripts index features using this fixed order.
    features = np.vstack([
        env,
        envelope_peak,
        rate_peak,
        w_series,
        s_series,
        freq_series,
        surp_series,
    ]).astype(np.float64)

    if np.isnan(features).any() or np.isinf(features).any():
        print(f"Block {block}: found NaN/Inf, replacing with 0")
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    feature_dim = eelbrain.Categorial("feature", FEATURE_NAMES)
    time_dim = eelbrain.UTS(0, 1 / FS_RE, n_samples)
    ndvar = eelbrain.NDVar(features, (feature_dim, time_dim), name=f"stim_block_{block}")

    return block, ndvar, n_samples, n_tokens


def main():
    """Read inputs, build one NDVar per block, and save them as pickle files."""
    print("Step 1/3: loading character annotation/acoustic inputs...")
    block_items = load_block_inputs()
    print(f"Loaded inputs for {len(block_items)} blocks.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Step 2/3: building NDVar stimuli...")
    built = []
    for item in block_items:
        built.append(build_block_ndvar(item))

    print("Step 3/3: saving NDVar pkl files...")
    for block, ndvar, n_samples, n_tokens in built:
        out_path = OUTPUT_DIR / f"block_{block}_stim_ndvar.pkl"
        with out_path.open("wb") as f:
            pickle.dump(ndvar, f)
        print(
            f"Saved block {block}: {out_path.name}, shape={ndvar.shape}, "
            f"samples={n_samples}, tokens={n_tokens}"
        )

    print("Done.")


if __name__ == "__main__":
    main()
