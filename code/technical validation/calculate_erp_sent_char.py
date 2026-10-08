#!/usr/bin/env python3
'''
Compute word/character-onset ERP and sentence-onset ERP for each subject.

Workflow:
1. Find each subject's preprocessed sEEG FIF file with INPUT_PATTERN and filter subjects by SUBJECTS.
2. Read block_XX markers from MNE annotations to determine each experimental block's onset and offset in the continuous recording.
3. For each valid block, lazily read data from the FIF, convert to microvolts, apply configured filtering, remove the first CUT_DURA_SEC seconds,
   and optionally clip within-segment amplitudes.
4. Read the corresponding block's Eelbrain NDVar stimulus file, extract word/character and sentence onsets from w_onsets and s_onsets rows,
   map event times to samples in the cropped segment, and then to global samples in the concatenated data.
5. Concatenate all valid blocks along time; when APPLY_ZSCORE is True, z-score each channel on the full concatenated time axis
   so the same channel uses consistent mean and standard deviation across blocks.
6. Extract the fixed window [EPOCH_TMIN_SEC, EPOCH_TMAX_SEC) around each event sample and average separately for word/character and sentence events.
7. Save ERP arrays, time axis, channel names, sampling frequency, epoch counts, and actually used block numbers as npz for downstream plotting scripts.

Input data:
- derivatives/sEEGprep/sub-*/ieeg/*_task-TSH_desc-br+highgamma_ieeg.fif:
  one continuous sEEG file per subject, with signals in V and block_XX annotations describing experimental blocks.
- stimuli/eelbrain_stimuli_ndvar/block_<n>_stim_ndvar.pkl:
  one Eelbrain NDVar per block, where positive values in w_onsets and s_onsets rows mark event onsets.

Output data:
- derivatives/Proc/ERP/sub-<id>_erp_char_sent.npz:
  contains erp_char, erp_sent, times, ch_names, sfreq, n_char_epochs, n_sent_epochs, used_blocks,
  and apply_zscore.
'''

import pickle
import re
from pathlib import Path
from typing import List, Optional, Tuple

import mne
import numpy as np


# ============================================================
# Fixed configuration: edit this section to change subjects or ERP parameters.
# ============================================================
DATA_ROOT = Path("/workspace/TSH sEEG dataset")
INPUT_PATTERN = "derivatives/sEEGprep/sub-*/ieeg/*_task-TSH_desc-br+highgamma_ieeg.fif"
STIM_DIR = DATA_ROOT / "stimuli" / "eelbrain_stimuli_ndvar"
OUTPUT_DIR = DATA_ROOT / "derivatives" / "Proc" / "ERP"

# Supports "all", one ID like "16", comma-separated strings like "16,17", or ID lists like ["01", "02"].
SUBJECTS = "all"

# ERP windows and preprocessing parameters are in seconds or Hz; CUT_DURA_SEC avoids initial block transients.
CUT_DURA_SEC = 2.0
FILTER_LFREQ = 0.01
FILTER_HFREQ = 8.0
EPOCH_TMIN_SEC = -2.0
EPOCH_TMAX_SEC = 2.0

# Data are read and cleaned by block before concatenation; z-scoring after concatenation avoids independent block normalization.
APPLY_FILTER = True
APPLY_ZSCORE = True
APPLY_TRIAL_CLIP = True
TRIAL_CLIP_STD_MULT = 5.0

# FIF signals are in V; with z-scoring enabled, ERP output is standardized and unitless.
UNIT_SCALE = 1e6

BLOCK_PATTERN = re.compile(r"^block_0*(\d+)$")
SUBJECT_PATTERN = re.compile(r"sub-(\d+)")
CHAR_FEATURE_NAME = "w_onsets"
SENT_FEATURE_NAME = "s_onsets"

# When the NDVar categorical dimension omits row names, interpret rows in this fixed order.
FEATURE_NAME_FALLBACK = [
    "env",
    "envelope_peak",
    "rate_peak",
    "w_onsets",
    "s_onsets",
    "neg_log2_frequency",
    "surprisal",
]


def get_subject_id(path_obj: Path) -> Optional[str]:
    """
    Parse a BIDS-style subject ID from a path.

    Args:
        path_obj: File path that may contain a sub-XX segment.

    Returns:
        Subject numeric ID string, or None when the path has no match.
    """
    match = SUBJECT_PATTERN.search(path_obj.as_posix())
    if match is None:
        return None
    return match.group(1)


def get_input_files() -> List[Path]:
    """
    Collect preprocessed FIF files and filter subjects according to SUBJECTS.

    Returns:
        Sorted FIF path list; sorting keeps processing order stable across runs.
    """
    files = sorted((DATA_ROOT / ".").glob(INPUT_PATTERN))

    if isinstance(SUBJECTS, str) and SUBJECTS.strip().lower() == "all":
        print(f"[info] SUBJECTS=all, selected {len(files)} files")
        return files

    if isinstance(SUBJECTS, str):
        if "," in SUBJECTS:
            raw_items = [x.strip() for x in SUBJECTS.split(",") if x.strip()]
        else:
            raw_items = [SUBJECTS.strip()]
    elif isinstance(SUBJECTS, (list, tuple, set)):
        raw_items = list(SUBJECTS)
    else:
        raw_items = [SUBJECTS]

    # Normalize to two-digit IDs to support user inputs such as 1, "1", and "01".
    keep_ids = {f"{int(x):02d}" for x in raw_items}
    selected = []
    for file_path in files:
        subj = get_subject_id(file_path)
        if subj is not None and subj in keep_ids:
            selected.append(file_path)
    print(f"[info] SUBJECTS={raw_items}, keep_ids={sorted(keep_ids)}, selected_files={len(selected)}")
    return selected


def parse_block_annotations(raw: mne.io.BaseRaw) -> List[dict]:
    """
    Read experimental block metadata from Raw annotations.

    Args:
        raw: MNE Raw object whose annotations should contain block_XX descriptions.

    Returns:
        List of dictionaries sorted by actual onset time, each containing block_num, onset_sec, and duration_sec.
    """
    blocks = []
    for onset, duration, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        mm = BLOCK_PATTERN.match(str(desc))
        if mm is None:
            continue
        blocks.append(
            {
                "block_num": int(mm.group(1)),
                "onset_sec": float(onset),
                "duration_sec": float(duration),
            }
        )
    blocks.sort(key=lambda x: x["onset_sec"])
    return blocks


def zscore_channels_inplace(data: np.ndarray) -> None:
    """
    Z-score channel x time data in place, channel by channel.

    Args:
        data: Continuous neural data with shape (n_channels, n_times).
    """
    ch_mean = np.mean(data, axis=1, keepdims=True)
    ch_std = np.std(data, axis=1, keepdims=True)
    ch_std[ch_std == 0] = 1.0

    data -= ch_mean
    data /= ch_std


def trial_clip_inplace(segment: np.ndarray) -> None:
    """
    Clip amplitudes channel by channel within one block segment.

    Args:
        segment: Block data segment with shape (n_channels, n_times).

    """
    ch_mean = segment.mean(axis=-1)
    ch_std = segment.std(axis=-1)
    max_th = ch_mean + TRIAL_CLIP_STD_MULT * ch_std
    min_th = ch_mean - TRIAL_CLIP_STD_MULT * ch_std

    # Bounds are channel-specific; per-channel clipping preserves in-place writes and avoids extra large arrays.
    for ci in range(segment.shape[0]):
        np.clip(segment[ci], min_th[ci], max_th[ci], out=segment[ci])


def get_feature_names(feature_dim_obj: object) -> List[str]:
    """
    Extract feature row names from an Eelbrain categorical dimension.

    Args:
        feature_dim_obj: Feature dimension object from the NDVar.

    Returns:
        Feature-name list; when readable labels are absent, returns a copy of FEATURE_NAME_FALLBACK.
    """
    # Eelbrain versions differ in categorical-label attribute names, so try them in compatibility order.
    for attr in ("cells", "values", "_values"):
        if hasattr(feature_dim_obj, attr):
            try:
                return [str(v) for v in list(getattr(feature_dim_obj, attr))]
            except TypeError:
                pass
    return FEATURE_NAME_FALLBACK.copy()


def load_block_onsets(block_num: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read one block's stimulus NDVar and return word/character and sentence onset times.

    Args:
        block_num: Block number corresponding to block_<n>_stim_ndvar.pkl.

    Returns:
        (char_rel_sec, sent_rel_sec) in seconds, both relative to the block onset.
    """
    stim_path = STIM_DIR / f"block_{block_num}_stim_ndvar.pkl"
    with stim_path.open("rb") as f:
        ndvar = pickle.load(f)

    x = np.asarray(ndvar.x)
    dims = list(ndvar.dims)
    feature_names = get_feature_names(dims[0])

    char_row = feature_names.index(CHAR_FEATURE_NAME)
    sent_row = feature_names.index(SENT_FEATURE_NAME)
    # When time-axis metadata are missing, use the common 0 s origin and 10 ms step expected by these stimulus files.
    tmin_stim = float(getattr(dims[1], "tmin", 0.0))
    tstep_stim = float(getattr(dims[1], "tstep", 0.01))

    # Onset rows may use 0/1 or other positive codes; uniformly interpret positive values as events.
    char_idx = np.where(x[char_row] > 0)[0]
    sent_idx = np.where(x[sent_row] > 0)[0]
    char_rel_sec = tmin_stim + char_idx * tstep_stim
    sent_rel_sec = tmin_stim + sent_idx * tstep_stim
    return char_rel_sec.astype(np.float64), sent_rel_sec.astype(np.float64)


def build_concatenated_data_and_events(
    raw: mne.io.BaseRaw,
    blocks: List[dict],
    subj: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build cross-block concatenated continuous data and map events to global samples after concatenation.

    Args:
        raw: Lazily loaded MNE Raw object; data are read from disk by block.
        blocks: Block metadata list returned by parse_block_annotations.
        subj: Subject ID used for logging.

    Returns:
        data: Concatenated data with shape (n_channels, n_total_samples).
        char_idx: Word/character onset sample indices in the concatenated data.
        sent_idx: Sentence onset sample indices in the concatenated data.
        used_blocks: Block numbers that actually contributed valid data.
    """
    sfreq = float(raw.info["sfreq"])
    raw_total_samples = int(raw.n_times)
    raw_end_sec = (raw_total_samples - 1) / sfreq

    data_segments = []
    char_global_idx = []
    sent_global_idx = []
    used_blocks = []
    cumulative_samples = 0

    for block in blocks:
        block_num = int(block["block_num"])
        block_onset = float(block["onset_sec"])
        block_duration = float(block["duration_sec"])

        # An annotation can slightly exceed the raw recording, so clamp the block endpoint before reading.
        block_end = min(block_onset + block_duration, raw_end_sec)
        actual_duration = block_end - block_onset
        if actual_duration <= CUT_DURA_SEC:
            continue

        char_rel_sec, sent_rel_sec = load_block_onsets(block_num)

        # Events must fall inside the retained post-crop interval; the right edge is open to avoid pointing outside the block.
        valid_char_mask = (char_rel_sec >= CUT_DURA_SEC) & (char_rel_sec < actual_duration)
        valid_sent_mask = (sent_rel_sec >= CUT_DURA_SEC) & (sent_rel_sec < actual_duration)
        valid_char_rel = char_rel_sec[valid_char_mask]
        valid_sent_rel = sent_rel_sec[valid_sent_mask]

        # Read from the true block onset and crop after filtering to reduce edge-artifact contamination in the analysis window.
        read_start_sec = block_onset
        keep_start_sec = block_onset + CUT_DURA_SEC
        read_end_sec = block_end

        read_start_smp = max(0, int(round(read_start_sec * sfreq)))
        keep_start_smp = max(0, int(round(keep_start_sec * sfreq)))
        read_end_smp = min(raw_total_samples, int(round(read_end_sec * sfreq)))
        if read_end_smp <= read_start_smp:
            continue

        print(f"[info] sub-{subj}: reading block_{block_num:02d} samples {read_start_smp}:{read_end_smp}")

        # Streaming by block reduces peak memory; MNE returns V, then downstream processing uses microvolts.
        segment_full = raw.get_data(start=read_start_smp, stop=read_end_smp).astype(np.float64) * UNIT_SCALE
        if APPLY_FILTER:
            segment_full = mne.filter.filter_data(
                segment_full,
                sfreq=sfreq,
                l_freq=FILTER_LFREQ,
                h_freq=FILTER_HFREQ,
                verbose=False,
            )

        keep_offset = keep_start_smp - read_start_smp
        if keep_offset < 0:
            keep_offset = 0
        if keep_offset >= segment_full.shape[1]:
            continue

        segment = segment_full[:, keep_offset:]
        if APPLY_TRIAL_CLIP:
            trial_clip_inplace(segment)
        seg_len = segment.shape[1]
        if seg_len == 0:
            continue

        # Event times use block onset as zero; cropped segments use CUT_DURA_SEC as zero, so subtract the crop duration first.
        char_local = np.round((valid_char_rel - CUT_DURA_SEC) * sfreq).astype(np.int64)
        sent_local = np.round((valid_sent_rel - CUT_DURA_SEC) * sfreq).astype(np.int64)
        # Rounding can push near-boundary events outside the segment, so check boundaries again after mapping.
        char_local = char_local[(char_local >= 0) & (char_local < seg_len)]
        sent_local = sent_local[(sent_local >= 0) & (sent_local < seg_len)]

        if char_local.size > 0:
            char_global_idx.extend((char_local + cumulative_samples).tolist())
        if sent_local.size > 0:
            sent_global_idx.extend((sent_local + cumulative_samples).tolist())

        data_segments.append(segment)
        used_blocks.append(block_num)
        cumulative_samples += seg_len

    data = np.concatenate(data_segments, axis=1)
    # Keep unique samples when duplicated markers produce the same event; sorting supports time-ordered epoch extraction.
    char_idx = np.unique(np.asarray(char_global_idx, dtype=np.int64))
    sent_idx = np.unique(np.asarray(sent_global_idx, dtype=np.int64))
    used_blocks_arr = np.asarray(used_blocks, dtype=np.int64)
    return data, char_idx, sent_idx, used_blocks_arr


def extract_epochs(data: np.ndarray, event_idx: np.ndarray, sfreq: float) -> np.ndarray:
    """
    Extract fixed-length epochs around event samples.

    Args:
        data: Continuous data with shape (n_channels, n_times).
        event_idx: Event sample indices on the data time axis.
        sfreq: Sampling frequency in Hz.

    Returns:
        Epoch array with shape (n_epochs, n_channels, n_epoch_times).

    """
    n_pre = int(round(abs(EPOCH_TMIN_SEC) * sfreq))
    n_post = int(round(EPOCH_TMAX_SEC * sfreq))
    epochs = []
    for idx in event_idx:
        start = int(idx) - n_pre
        end = int(idx) + n_post
        # ERP averaging uses only full windows, avoiding variable-length windows or zero-padding assumptions at edges.
        if start >= 0 and end <= data.shape[1]:
            epochs.append(data[:, start:end])

    return np.stack(epochs, axis=0)


def save_subject_npz(
    subj: str,
    raw: mne.io.BaseRaw,
    sfreq: float,
    erp_char: np.ndarray,
    erp_sent: np.ndarray,
    n_char_epochs: int,
    n_sent_epochs: int,
    used_blocks: np.ndarray,
) -> None:
    """
    Save one subject's ERP results and required metadata.

    Args:
        subj: Subject ID.
        raw: Original Raw object, used to read channel names.
        sfreq: Sampling frequency in Hz.
        erp_char: Word/character-onset ERP with shape (n_channels, n_times).
        erp_sent: Sentence-onset ERP with shape (n_channels, n_times).
        n_char_epochs: Number of epochs included in the word/character ERP average.
        n_sent_epochs: Number of epochs included in the sentence ERP average.
        used_blocks: Block numbers that actually contributed valid data.

    """
    n_times = erp_char.shape[1]
    times = EPOCH_TMIN_SEC + np.arange(n_times, dtype=np.float64) / sfreq
    out_path = OUTPUT_DIR / f"sub-{subj}_erp_char_sent.npz"
    np.savez(
        out_path,
        erp_char=erp_char,
        erp_sent=erp_sent,
        times=times,
        ch_names=np.asarray(raw.ch_names, dtype=object),
        sfreq=np.float64(sfreq),
        n_char_epochs=np.int64(n_char_epochs),
        n_sent_epochs=np.int64(n_sent_epochs),
        used_blocks=used_blocks,
        apply_zscore=np.bool_(APPLY_ZSCORE),
    )
    print(
        f"[done] sub-{subj}: {out_path.name}, "
        f"char_epochs={n_char_epochs}, sent_epochs={n_sent_epochs}, blocks={used_blocks.tolist()}"
    )


def process_one_subject(fif_path: Path) -> None:
    """
    Process one subject and generate/save an ERP npz from continuous FIF data.

    Args:
        fif_path: Preprocessed FIF file path for this subject.
    """
    subj = get_subject_id(fif_path)

    # preload=False reads only headers; signal data are lazily loaded by block to reduce memory use for large files.
    raw = mne.io.read_raw_fif(fif_path, preload=False, verbose=False)
    sfreq = float(raw.info["sfreq"])

    blocks = parse_block_annotations(raw)

    data, char_idx, sent_idx, used_blocks = build_concatenated_data_and_events(
        raw=raw,
        blocks=blocks,
        subj=subj,
    )

    # Concatenate before z-scoring so each channel shares one set of standardization parameters over all valid blocks.
    if APPLY_ZSCORE:
        zscore_channels_inplace(data)

    epochs_char = extract_epochs(data, char_idx, sfreq)
    epochs_sent = extract_epochs(data, sent_idx, sfreq)
    erp_char = epochs_char.mean(axis=0).astype(np.float64)
    erp_sent = epochs_sent.mean(axis=0).astype(np.float64)
    n_char_epochs = int(epochs_char.shape[0])
    n_sent_epochs = int(epochs_sent.shape[0])

    save_subject_npz(
        subj=subj,
        raw=raw,
        sfreq=sfreq,
        erp_char=erp_char,
        erp_sent=erp_sent,
        n_char_epochs=n_char_epochs,
        n_sent_epochs=n_sent_epochs,
        used_blocks=used_blocks,
    )


def main() -> None:
    """Create the output directory, then compute and save ERP results subject by subject."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fif_files = get_input_files()
    if len(fif_files) == 0:
        raise RuntimeError("No input fif files found.")

    for fif_path in fif_files:
        process_one_subject(fif_path)

    print("[all done] ERP calculation finished.")


if __name__ == "__main__":
    main()
