#!/usr/bin/env python3
'''
Draw the single-electrode continuous high-gamma example for Fig. 3.

Workflow:
1. SUBJECT and CHANNEL select the subject and bipolar channel; BLOCK_NUM, START_SENT_INDEX,
   N_CONSEC_SENT, and PAD_SEC select consecutive sentences and surrounding padding.
2. Read the character-onset CSV for the selected block and split sentences using the s_onsets row in the Eelbrain NDVar,
   producing text, onset, and offset for each sentence.
3. Read the corresponding aud{block}.wav, crop the target sentence segment, plot the audio waveform, and place each sentence's text above its time span.
4. Read the selected subject's high-gamma FIF and use block annotations to extract this channel's data from all task blocks.
5. Filter each task block at 0.01-8 Hz, compute z-score parameters from all task blocks,
   then crop the target sentence segment and plot the standardized high-gamma waveform.

Output data:
- derivatives/Figures/Fig_3/single_sentence_highgamma.svg
'''

import csv
import pickle
import re
from functools import lru_cache
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import scipy.io.wavfile as wavfile
from matplotlib.ticker import MultipleLocator

# Font family and size match Fig3_ERP.py.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
# Use 7 pt text throughout the figure.
FONT_SIZE = 7
plt.rcParams["font.size"] = FONT_SIZE
plt.rcParams["axes.labelsize"] = FONT_SIZE
plt.rcParams["xtick.labelsize"] = FONT_SIZE
plt.rcParams["ytick.labelsize"] = FONT_SIZE
# Hide top/right spines for a clean manuscript-panel style.
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

# Physical size is configured in millimeters and converted to inches for matplotlib.
MM_TO_INCH = 1 / 25.4
FIG_WIDTH_MM = 200
FIG_HEIGHT_MM = 60


# ============================================================
# Fixed configuration.
# ============================================================
# When running from the dataset root, input and output paths are based on the current working directory.
DATA_ROOT = Path.cwd().resolve()
# Character-onset CSV times are in seconds with zero at the current block onset.
ONSET_CSV_DIR = DATA_ROOT / "stimuli" / "character_and_phoneme_onset_csv" / "character"
NDVAR_DIR = DATA_ROOT / "stimuli" / "eelbrain_stimuli_ndvar"
# Audio files, character-onset CSVs, and NDVars share the same block-relative time axis.
AUDIO_DIR = DATA_ROOT / "stimuli" / "audio"
HGA_DIR = DATA_ROOT / "derivatives" / "sEEGprep"
OUTPUT_DIR = DATA_ROOT

# High-gamma curve color and y-axis range.
LINE_COLOR = "#4388c4"
Y_LIM = (-2.0, 6.0)
Y_TICKS = [-2, 0, 2, 4, 6]
SENT_SHADE = "0.95"
# The audio waveform is for display only; downsampling reduces SVG complexity.
AUDIO_PLOT_FS = 4000.0
# Filter the high-gamma envelope in the low-frequency ERP range before display.
HGA_FILTER_L_FREQ = 0.01
HGA_FILTER_H_FREQ = 8.0
# Fourth-order Butterworth IIR paired with MNE zero-phase filtering.
HGA_FILTER_IIR_PARAMS = {"order": 4, "ftype": "butter"}

# Subject, channel, and sentence range for the single-electrode example.
SUBJECT = "10"
CHANNEL = "W5-W6"
BLOCK_NUM = 4
START_SENT_INDEX = 22
N_CONSEC_SENT = 3
PAD_SEC = 0.5

NDVAR_FS = 100.0
NDVAR_SENT_FEATURE = "s_onsets"
BLOCK_PATTERN = re.compile(r"^block_0*(\d+)$")

def fif_path(subject: str) -> Path:
    """Build the high-gamma FIF path for one subject."""
    subject_id = str(subject).zfill(2)
    filename = f"sub-{subject_id}_task-TSH_desc-br+highgamma_ieeg.fif"
    path = HGA_DIR / f"sub-{subject_id}" / "ieeg" / filename
    
    return path



def read_char_csv(block_num: int):
    """Read one block's character-onset CSV and return text labels, onsets, and offsets."""
    path = ONSET_CSV_DIR / f"character_onset_block_{block_num}.csv"
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    labels = [str(r["label"]) for r in rows]
    onsets = np.array([float(r["onset"]) for r in rows], dtype=np.float64)
    offsets = np.array([float(r["offset"]) for r in rows], dtype=np.float64)
    return labels, onsets, offsets


def load_audio_segment(block_num: int, t_lo_sec: float, t_hi_sec: float):
    """
    Read the target time segment from the full block audio.

    Returns:
        seg: Downsampled and normalized mono waveform.
        plot_fs: Sampling frequency after downsampling.
        seg_start_sec: Actual crop start, in block-relative seconds.
    """
    sr, data = wavfile.read(str(AUDIO_DIR / f"aud{block_num}.wav"))
    if data.ndim > 1:
        data = data[:, 0]

    i0 = max(0, int(round(t_lo_sec * sr)))
    i1 = min(len(data), int(round(t_hi_sec * sr)))
    seg = data[i0:i1].astype(np.float64)

    # The audio panel only shows waveform shape; max-amplitude normalization keeps the y-axis fixed.
    if seg.size and np.abs(seg).max() > 0:
        seg = seg / np.abs(seg).max()
    factor = max(1, int(round(sr / AUDIO_PLOT_FS)))
    seg = seg[::factor]
    plot_fs = sr / factor
    return seg, plot_fs, i0 / sr


@lru_cache(maxsize=None)
def load_sentence_onset_series(block_num: int) -> np.ndarray:
    """Read the sentence-onset pulse series for one block from the stimulus NDVar."""
    path = NDVAR_DIR / f"block_{block_num}_stim_ndvar.pkl"
    with path.open("rb") as f:
        ndvar = pickle.load(f)
    return np.asarray(ndvar.sub(feature=NDVAR_SENT_FEATURE).x, dtype=np.float64)


def load_sentence_onset_mask(block_num: int, onsets: np.ndarray) -> np.ndarray:
    """Map each character onset to a boolean marker for sentence onset."""
    s_series = load_sentence_onset_series(block_num)
    samp = (onsets * NDVAR_FS).astype(np.int64)
    return s_series[samp] > 0.5


def split_sentences(block_num: int):
    """Split one block's character sequence into sentences using NDVar sentence-onset markers."""
    labels, onsets, offsets = read_char_csv(block_num)
    sent_start_idx = np.flatnonzero(load_sentence_onset_mask(block_num, onsets))
    sentences = []
    for start, stop in zip(sent_start_idx[:-1], sent_start_idx[1:]):
        sentences.append(
            {
                "labels": labels[start:stop],
                "onsets": onsets[start:stop],
                "offsets": offsets[start:stop],
            }
        )
    return sentences


def parse_blocks(raw):
    """Parse block onsets and durations from Raw annotations."""
    blocks = {}
    for on, _du, de in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        mm = BLOCK_PATTERN.match(str(de))
        if mm is not None:
            block_num = int(mm.group(1))
            blocks[block_num] = {"onset": float(on), "duration": float(_du)}
    return blocks


def filter_hga(values: np.ndarray, sfreq: float) -> np.ndarray:
    """Band-pass filter a single-electrode high-gamma envelope at 0.01-8 Hz."""
    data_2d = values[np.newaxis, :]
    filtered = mne.filter.filter_data(
        data_2d,
        sfreq=sfreq,
        l_freq=HGA_FILTER_L_FREQ,
        h_freq=HGA_FILTER_H_FREQ,
        method="iir",
        iir_params=HGA_FILTER_IIR_PARAMS,
        copy=True,
        verbose=False,
    )
    return filtered[0].astype(np.float64, copy=False)


def load_filtered_block_data(raw, ch_idx, blocks):
    """Read and filter the selected electrode's data in each task block."""
    sfreq = float(raw.info["sfreq"])
    block_nums = sorted(blocks)
    filtered_blocks = {}
    for block_num in block_nums:
        block = blocks[block_num]
        smp_lo = int(round(block["onset"] * sfreq))
        smp_hi = int(round((block["onset"] + block["duration"]) * sfreq))

        raw_block = raw.get_data(picks=[ch_idx], start=smp_lo, stop=smp_hi)[0].astype(np.float64)

        # Filter the full block before cropping short sentence segments to reduce filtering edge effects.
        filtered_blocks[block_num] = filter_hga(raw_block, sfreq)

    return filtered_blocks, block_nums


def compute_block_zscore_stats(filtered_blocks, block_nums):
    """Compute z-score mean and standard deviation from all filtered task-block data."""
    block_data = [filtered_blocks[block_num] for block_num in block_nums]

    # Use the full task-block distribution as this electrode's standardization baseline.
    task_data = np.concatenate(block_data)

    mean = float(np.mean(task_data))
    std = float(np.std(task_data, ddof=0))
    return mean, std


def shade_sentences(ax, run, origin):
    """Draw a light gray background for each sentence span."""
    for sent in run:
        s_on = sent["onsets"][0] - origin
        s_off = sent["offsets"][-1] - origin
        ax.axvspan(s_on, s_off, color=SENT_SHADE, zorder=0, linewidth=0)


def draw_audio_panel(ax, run, origin):
    """Draw the upper-panel audio waveform and sentence text."""
    seg_start_sec = run[0]["onsets"][0] - PAD_SEC
    seg_end_sec = run[-1]["offsets"][-1] + PAD_SEC
    seg, plot_fs, real_start = load_audio_segment(BLOCK_NUM, seg_start_sec, seg_end_sec)
    # Align x-axis zero to the first character onset of the selected first sentence.
    t_axis = (real_start - origin) + np.arange(seg.shape[0]) / plot_fs

    shade_sentences(ax, run, origin)
    ax.plot(t_axis, seg, color="black", lw=0.4, zorder=2)
    for sent in run:
        mid = (sent["onsets"][0] + sent["offsets"][-1]) / 2 - origin
        ax.text(
            mid, 1.08, "".join(sent["labels"]),
            transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=FONT_SIZE, color="black",
            # Specify a CJK font so Chinese sentence labels render reliably.
            fontfamily="Noto Sans CJK JP",
        )
    ax.set_yticks([])
    ax.set_ylim(-1.1, 1.1)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)


def draw_panel(ax, run, origin):
    """
    Draw the single-electrode z-score high-gamma waveform for the selected sentence range.

    Args:
        ax: matplotlib axis.
        run: Selected consecutive sentences.
        origin: Plot x-axis zero, in block-relative seconds.
    """
    raw = mne.io.read_raw_fif(fif_path(SUBJECT), preload=False, verbose=False)
    sfreq = float(raw.info["sfreq"])
    blocks = parse_blocks(raw)
    ch_idx = raw.ch_names.index(CHANNEL)

    filtered_blocks, block_nums = load_filtered_block_data(raw, ch_idx, blocks)
    z_mean, z_std = compute_block_zscore_stats(filtered_blocks, block_nums)

    seg_start_sec = run[0]["onsets"][0] - PAD_SEC
    seg_end_sec = run[-1]["offsets"][-1] + PAD_SEC
    rel_smp_lo = int(round(seg_start_sec * sfreq))
    rel_smp_hi = int(round(seg_end_sec * sfreq))

    seg = filtered_blocks[BLOCK_NUM][rel_smp_lo:rel_smp_hi]
    seg = (seg - z_mean) / z_std

    n = seg.shape[0]
    t0_sec = rel_smp_lo / sfreq - origin
    t_axis = t0_sec + np.arange(n) / sfreq

    shade_sentences(ax, run, origin)
    ax.plot(t_axis, seg, color=LINE_COLOR, lw=1.1, zorder=2)

    ax.set_ylim(*Y_LIM)
    ax.set_yticks(Y_TICKS)
    ax.set_ylabel("HGA(z)", fontsize=FONT_SIZE)
    ax.margins(x=0.005)


def output_svg_path():
    """Return the single-electrode high-gamma SVG output path."""
    return OUTPUT_DIR / "derivatives" / "Figures" / "Fig_3" / "single_sentence_highgamma.svg"


def plot_figure(run, origin):
    """
    Draw the single-electrode figure with an audio panel and a high-gamma panel.

    Args:
        run: Selected consecutive sentences.
        origin: Plot x-axis zero, in block-relative seconds.
    """
    # The audio panel is shorter, leaving more vertical space for the high-gamma panel.
    fig, axes = plt.subplots(
        2, 1, figsize=(FIG_WIDTH_MM * MM_TO_INCH, FIG_HEIGHT_MM * MM_TO_INCH), sharex=True,
        gridspec_kw={"height_ratios": [0.5, 1.0]},
    )

    draw_audio_panel(axes[0], run, origin)
    draw_panel(axes[1], run, origin)
    print(f"[done] Single-electrode panel: sub-{SUBJECT} {CHANNEL}")

    bottom = axes[-1]
    bottom.xaxis.set_major_locator(MultipleLocator(1.0))
    bottom.set_xlabel("Time (s)")

    # Leave top space for sentence text and left space for the y-axis label.
    fig.tight_layout(rect=(0.0, 0.0, 0.98, 0.82))

    output_svg = output_svg_path()
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_svg, format="svg")
    plt.close(fig)
    print(f"[done] Saved figure: {output_svg}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sentences = split_sentences(BLOCK_NUM)
    start = int(START_SENT_INDEX)
    run = sentences[start:start + N_CONSEC_SENT]
    origin = run[0]["onsets"][0]
    full_text = " / ".join("".join(s["labels"]) for s in run)
    print(f"[info] block {BLOCK_NUM} sentences #{start}..#{start + N_CONSEC_SENT - 1}, character counts={[len(s['labels']) for s in run]}")
    print(f"[info] content: {full_text}")

    plot_figure(run, origin)


if __name__ == "__main__":
    main()
