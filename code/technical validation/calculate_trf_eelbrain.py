'''
Compute each subject's TRF with Eelbrain boosting.

Workflow:
1. Collect preprocessed high-gamma FIF files according to SUBJECTS.
2. Read each subject's block_XX annotations to determine block onset and offset times in the continuous recording.
3. Read neural data in block order, convert to microvolts, and filter to 0.5-20 Hz.
4. Start both neural data and stimulus features CUT_DURA_SEC seconds after block onset to avoid initial transients.
5. Within each block, crop neural segments and stimulus NDVars to a shared length so response and predictor samples align.
6. Clip neural amplitudes by block and channel, then concatenate all blocks along time.
7. Concatenate stimulus NDVars along the time dimension and wrap the neural matrix as a channel x time Eelbrain NDVar.
8. Fit standardized-scale TRFs with eelbrain.boosting(scale_data=True), convert the kernel to a channel x lag x feature array, and save it.

Input data:
- derivatives/sEEGprep/sub-*/ieeg/*_task-TSH_desc-br+highgamma_ieeg.fif
- stimuli/eelbrain_stimuli_ndvar/block_<n>_stim_ndvar.pkl

Output data:
- derivatives/Proc/TRF/sub-<id>_trf_eelbrain.npz, containing TRF_standardized_scale, lags,
  feature_names, ch_names, and sfreq.
'''

import pickle
import re
import time
from pathlib import Path
from typing import List, Tuple

import eelbrain
import mne
import numpy as np


# ============================================================
# Fixed paths and processing parameters.
# ============================================================
DATA_ROOT = Path("/workspace/TSH sEEG dataset")
INPUT_PATTERN = "derivatives/sEEGprep/sub-*/ieeg/*_task-TSH_desc-br+highgamma_ieeg.fif"
STIM_DIR = DATA_ROOT / "stimuli" / "eelbrain_stimuli_ndvar"
OUTPUT_DIR = DATA_ROOT / "derivatives" / "Proc" / "TRF"

# Supports "all" or a subject-ID list such as ["01", "03"].
SUBJECTS = "all"
# SUBJECTS = ["01", "03"]

CUT_DURA_SEC = 2.0
SFREQ = 100.0
FILTER_LFREQ = 0.5
FILTER_HFREQ = 20
TRIAL_CLIP_STD_MULT = 5.0
UNIT_SCALE = 1e6

FEATURE_NAMES = [
    "env",
    "envelope_peak",
    "rate_peak",
    "w_onsets",
    "s_onsets",
    "neg_log2_frequency",
    "surprisal",
]

TRF_TSTART = -0.1
TRF_TSTOP = 1.0
TRF_BASIS = 0.05
TRF_PARTITIONS = 4
TRF_TEST = 1
TRF_DELTA = 0.05

BLOCK_PATTERN = re.compile(r"^block_0*(\d+)$")
SUBJECT_PATTERN = re.compile(r"sub-(\d+)")


def log(message: str) -> None:
    """Print timestamped progress information and flush immediately."""
    now = time.strftime("%H:%M:%S")
    print(f"[{now}] {message}", flush=True)


def get_subject_id(path_obj: Path) -> str:
    """Extract the subject ID from an input path."""
    return SUBJECT_PATTERN.search(path_obj.as_posix()).group(1)


def get_input_files() -> List[Path]:
    """Collect high-gamma FIF files selected by the SUBJECTS configuration."""
    files = sorted(DATA_ROOT.glob(INPUT_PATTERN))

    if SUBJECTS == "all":
        log(f"[info] SUBJECTS=all, selected_files={len(files)}")
        return files

    subject_ids = {f"{int(subj):02d}" for subj in SUBJECTS}

    selected = [fif_path for fif_path in files if get_subject_id(fif_path) in subject_ids]
    log(f"[info] SUBJECTS={sorted(subject_ids)}, selected_files={len(selected)}")
    return selected


def parse_block_annotations(raw: mne.io.BaseRaw) -> List[dict]:
    """Read each block's number, onset, and duration from FIF annotations."""
    blocks = []
    for onset, duration, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        match = BLOCK_PATTERN.match(str(desc))
        blocks.append(
            {
                "block_num": int(match.group(1)),
                "onset_sec": float(onset),
                "duration_sec": float(duration),
            }
        )
    blocks.sort(key=lambda x: x["onset_sec"])
    return blocks


def trial_clip_inplace(segment: np.ndarray) -> None:
    """Clip each channel within one block to mean +/- N standard deviations."""

    ch_mean = segment.mean(axis=-1)
    ch_std = segment.std(axis=-1)

    max_th = ch_mean + TRIAL_CLIP_STD_MULT * ch_std
    min_th = ch_mean - TRIAL_CLIP_STD_MULT * ch_std

    # Clip channels independently to preserve each channel's amplitude-distribution scale.
    for ci in range(segment.shape[0]):
        np.clip(segment[ci], min_th[ci], max_th[ci], out=segment[ci])


def load_block_ndvar(block_num: int) -> eelbrain.NDVar:
    """Read the stimulus-feature NDVar for one block."""
    stim_path = STIM_DIR / f"block_{block_num}_stim_ndvar.pkl"
    with stim_path.open("rb") as f:
        return pickle.load(f)


def kernel_ndvar_to_trf_array(h_ndvar: eelbrain.NDVar) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an Eelbrain kernel NDVar to a channel x lag x feature array."""
    # Eelbrain returns channel x feature x lag, where the time dimension is the TRF lag axis.
    lags = np.asarray(h_ndvar.time, dtype=np.float64)

    trf_array = np.transpose(np.asarray(h_ndvar.x, dtype=np.float64), (0, 2, 1))
    return trf_array, lags


def build_concatenated_data_and_features(
    raw: mne.io.BaseRaw,
    blocks: List[dict],
    subj: str,
) -> Tuple[np.ndarray, eelbrain.NDVar]:
    """Read, filter, crop, and concatenate neural data and stimulus features for one subject."""
    raw_total_samples = int(raw.n_times)
    raw_end_sec = (raw_total_samples - 1) / SFREQ

    data_segments = []
    feature_segments = []
    used_blocks = []

    log(f"[info] sub-{subj}: start block stitching, n_blocks_found={len(blocks)}")

    for block_i, block in enumerate(blocks, start=1):
        block_num = int(block["block_num"])
        block_onset = float(block["onset_sec"])
        block_duration = float(block["duration_sec"])
        block_end = min(block_onset + block_duration, raw_end_sec)
        actual_duration = block_end - block_onset

        # FIF stores data in V; model input uses microvolts.
        read_start_smp = int(round(block_onset * SFREQ))
        read_end_smp = min(raw_total_samples, int(round(block_end * SFREQ)))
        neural_full = raw.get_data(start=read_start_smp, stop=read_end_smp).astype(np.float64) * UNIT_SCALE

        # Filter the full block before cropping the initial transient to reduce filter edge effects in model segments.
        neural_full = mne.filter.filter_data(
            neural_full,
            sfreq=SFREQ,
            l_freq=FILTER_LFREQ,
            h_freq=FILTER_HFREQ,
            verbose=False,
        )

        keep_start_smp = int(round((block_onset + CUT_DURA_SEC) * SFREQ))
        keep_offset = keep_start_smp - read_start_smp
        neural_seg = neural_full[:, keep_offset:]

        # Stimulus features use the same block-relative time window so they share the neural segment onset.
        feat_ndvar = load_block_ndvar(block_num)
        feat_seg = feat_ndvar.sub(time=(CUT_DURA_SEC, actual_duration))

        # Use the shared length so response matrices and predictor features align sample by sample.
        common_len = min(neural_seg.shape[1], feat_seg.shape[1])
        neural_seg = neural_seg[:, :common_len]
        feat_tmin_seg = float(feat_seg.time.tmin)
        feat_tstop_seg = feat_tmin_seg + common_len * float(feat_seg.time.tstep)
        feat_seg = feat_seg.sub(time=(feat_tmin_seg, feat_tstop_seg))

        trial_clip_inplace(neural_seg)

        data_segments.append(neural_seg)
        feature_segments.append(feat_seg)
        used_blocks.append(block_num)

    neural_concat = np.concatenate(data_segments, axis=1)
    stim_concat = eelbrain.concatenate(feature_segments, dim="time", tmin=0.0, name="stim_concat")

    return neural_concat, stim_concat


def fit_trf_with_eelbrain(neural_concat: np.ndarray, stim_concat: eelbrain.NDVar) -> Tuple[np.ndarray, np.ndarray]:
    """Fit standardized-scale TRFs for one subject using the 7 predictor features."""
    log(
        "[info] TRF fit start: "
        f"n_channels={neural_concat.shape[0]}, n_samples={neural_concat.shape[1]}, n_features={len(FEATURE_NAMES)}"
    )

    # Reuse the stimulus time dimension for the response so y/x time axes match in Eelbrain.
    time_dim = stim_concat.time

    chan_dim = eelbrain.Scalar("channel", np.arange(neural_concat.shape[0]))
    y_ndvar = eelbrain.NDVar(neural_concat, (chan_dim, time_dim), name="HGA")

    # scale_data=True lets Eelbrain center/standardize responses and predictors inside the fit.
    res = eelbrain.boosting(
        y=y_ndvar,
        x=stim_concat,
        tstart=TRF_TSTART,
        tstop=TRF_TSTOP,
        basis=TRF_BASIS,
        partitions=TRF_PARTITIONS,
        test=TRF_TEST,
        delta=TRF_DELTA,
        scale_data=True,
        selective_stopping=True,
    )

    trf_standardized, lags = kernel_ndvar_to_trf_array(res.h)
    return trf_standardized, lags


def main() -> None:
    """Compute TRFs for selected subjects in batch and save the results."""
    t_all = time.perf_counter()
    log("[start] TRF batch started")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fif_files = get_input_files()
    log(f"[info] total subjects to run: {len(fif_files)}")
    for fif_path in fif_files:
        t_sub = time.perf_counter()

        subj = get_subject_id(fif_path)
        log(f"[run] sub-{subj}: {fif_path.name}")

        raw = mne.io.read_raw_fif(fif_path, preload=False, verbose=False)
        blocks = parse_block_annotations(raw)

        neural_concat, stim_concat = build_concatenated_data_and_features(raw, blocks, subj)
        trf_standardized, lags = fit_trf_with_eelbrain(neural_concat, stim_concat)

        out_path = OUTPUT_DIR / f"sub-{subj}_trf_eelbrain.npz"
        np.savez(
            out_path,
            TRF_standardized_scale=trf_standardized,
            lags=lags,
            feature_names=np.asarray(FEATURE_NAMES, dtype=object),
            ch_names=np.asarray(raw.ch_names, dtype=object),
            sfreq=np.float64(SFREQ),
        )

    log(f"[all done] TRF calculation finished. total_elapsed={time.perf_counter() - t_all:.2f}s")


if __name__ == "__main__":
    main()
