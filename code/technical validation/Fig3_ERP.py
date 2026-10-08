#!/usr/bin/env python3
'''
Generate the Fig. 3 ERP main plot, two colorbars, and per-electrode peak/color data.

Input:
    /workspace/TSH sEEG dataset/derivatives/Proc/ERP/sub-*_erp_char_sent.npz

Output:
    /workspace/TSH sEEG dataset/derivatives/Figures/Fig_3/
        ERP_color_map_Word_Onset.svg
        ERP_color_map_Sentence_Onset.svg
        ERP_final_color_guided.svg
    /workspace/TSH sEEG dataset/derivatives/Proc/ERP/
        ERP_electrode_peak_color_map.npz

'''

from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator


# ============================================================
# 1. Fixed input/output paths.
# ============================================================

# Dataset root; all later input/output paths are derived from here to avoid repeated absolute paths.
DATA_ROOT = Path("/workspace/TSH sEEG dataset")

# Official Fig. 3 ERP input directory; ERP_new, sentence, and skip_first_char subdirectories are no longer read.
ERP_DIR = DATA_ROOT / "derivatives" / "Proc" / "ERP"

# Official Fig. 3 output directory; all SVG and npz outputs are written here directly, without sentence subdirectories.
FIG_DIR = DATA_ROOT / "derivatives" / "Figures" / "Fig_3"

# Per-electrode peak/color data filename; stored with ERP processing results under Proc/ERP.
PEAK_COLOR_DATA_FILE = "ERP_electrode_peak_color_map.npz"

# Ensure the output directory exists; parents=True creates missing parent directories.
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Canvas, axes, and colormap configuration.
# ============================================================

# matplotlib figsize uses inches; manuscript layouts often use millimeters, so convert once here.
MM_TO_INCH = 1 / 25.4

# Physical size of standalone colorbars; width is derived from height to keep both colorbars visually consistent.
COLORBAR_HEIGHT_MM = 40
COLORBAR_WIDTH_MM = COLORBAR_HEIGHT_MM * 1.5 / 6

# Physical size of the ERP main figure; preserves the original 8:14 vertical two-panel layout.
FIG_HEIGHT_MM = 100
FIG_WIDTH_MM = FIG_HEIGHT_MM * 8 / 14

PLOT_CONFIG = {
    "FIG_SIZE": (FIG_WIDTH_MM * MM_TO_INCH, FIG_HEIGHT_MM * MM_TO_INCH),
    "LABEL_SIZE": 7,
    "TICK_SIZE": 7,
    "LINE_WIDTH_MEAN": 1.2,
    "LINE_WIDTH_BG": 0.25,
    "Y_TICKS_N": 5,
    "X_TICKS": [-500, 0, 500, 1000],
    "XLIM": (-500, 1000),
    "CMAP": "magma_r",
    "CMAP_TRUNC_MAX": 0.85,
    "VMAX_PERCENTILE": 100,
    "VMIN": 0,
    "LINE_ALPHA": 0.5,
    "HIGHLIGHT_COLOR": "#2f6f9f",
    "ZERO_LINE_COLOR": "#2b2b2b",
    "TOP_CHANNEL_FRACTION": 0.05,
    "COLORBAR_VMIN": 0,
    "COLORBAR_VMAX_PERCENTILE": 100,
    "COLORBAR_TICK_COUNT": 6,
}


@dataclass(frozen=True)
class ConditionSpec:
    """Describe how an ERP condition maps to npz fields, output fields, and figure filenames."""

    prefix: str
    erp_key: str
    epoch_count_key: str
    fig3_condition_name: str


# Both conditions come from the same sub-XX_erp_char_sent.npz:
# sentence maps to erp_sent, and word maps to erp_char.
CONDITION_SPECS = (
    ConditionSpec(
        prefix="sentence",
        erp_key="erp_sent",
        epoch_count_key="n_sent_epochs",
        fig3_condition_name="Sentence_Onset",
    ),
    ConditionSpec(
        prefix="word",
        erp_key="erp_char",
        epoch_count_key="n_char_epochs",
        fig3_condition_name="character_Onset",
    ),
)


# ============================================================
# 3. General helpers.
# ============================================================


def repeated_text(value: str, count: int) -> np.ndarray:
    """Build a repeated string array without letting numpy truncate longer strings."""
    # np.full(count, value, dtype=str) can infer a dtype that is too short.
    # For example, value="sub-01" with a wrong dtype can truncate later labels.
    # Use a Python list first, then let np.asarray infer a long-enough Unicode dtype.
    return np.asarray([value] * count, dtype=str)


def channel_names_from_npz(data: np.lib.npyio.NpzFile, valid_mask: np.ndarray) -> np.ndarray:
    """Read valid channel names from an ERP npz, or generate row-number labels for older files."""
    # New and old ERP files should contain ch_names, but keep this compatibility branch for old caches.
    if "ch_names" in data.files:
        # astype(str) normalizes object/string arrays to plain string arrays for more stable npz output.
        return np.asarray(data["ch_names"]).astype(str)[valid_mask]

    # Without ch_names, generate readable labels such as channel_001 from original channel row numbers.
    # np.flatnonzero(valid_mask) returns row numbers retained from the original matrix.
    return np.asarray([f"channel_{idx + 1:03d}" for idx in np.flatnonzero(valid_mask)], dtype=str)


def require_same_times(times_ref: np.ndarray | None, times: np.ndarray, file_path: Path) -> np.ndarray:
    """Ensure all subject ERP files share the same time axis."""
    # The first valid subject establishes the reference time axis; all later subjects must match it.
    if times_ref is None:
        return times.copy()

    # ERP arrays cannot be concatenated when time axes differ, because the same column would mean different times.
    if not np.allclose(times_ref, times):
        raise RuntimeError(f"Time axis mismatch in file: {file_path.name}")

    # If axes match, keep reusing the first reference axis so the output contains only one times array.
    return times_ref


def make_truncated_cmap() -> mpl.colors.Colormap:
    """Create the truncated magma_r colormap shared by the main plot and colorbars."""
    # Read the matplotlib built-in colormap first; the name is managed by PLOT_CONFIG.
    base_cmap = plt.get_cmap(PLOT_CONFIG["CMAP"])

    # Keep only the first 85% of the original colormap to remove the darkest, near-black end after magma_r reversal.
    color_samples = base_cmap(np.linspace(0.0, PLOT_CONFIG["CMAP_TRUNC_MAX"], 256))

    # Rebuild a new 0..1 colormap from sampled colors.
    return mpl.colors.LinearSegmentedColormap.from_list(f"{PLOT_CONFIG['CMAP']}_no_black_erp", color_samples)


def rgba_to_hex_strings(colors: np.ndarray) -> np.ndarray:
    """Convert floating-point RGBA colors to #RRGGBBAA strings for external scripts."""
    # keep_alpha=True preserves transparency so external readers of the hex field keep line alpha information.
    return np.asarray([mpl.colors.to_hex(color, keep_alpha=True) for color in colors], dtype=str)


def plot_window_mask(times_sec: np.ndarray) -> np.ndarray:
    """Build the time-point mask from the main-plot x-axis range."""
    # ERP files store time in seconds; main-plot x-axis config uses milliseconds, so normalize units first.
    times_ms = times_sec * 1000.0

    # The main plot uses the closed interval [XLIM left, XLIM right]; exported peaks must use the same time points.
    mask = (times_ms >= PLOT_CONFIG["XLIM"][0]) & (times_ms <= PLOT_CONFIG["XLIM"][1])

    # If no samples fall inside the window, the ERP time axis and plot configuration are mismatched.
    if not np.any(mask):
        raise ValueError(f"Display window {PLOT_CONFIG['XLIM']} ms has no samples on the ERP time axis")

    return mask


# ============================================================
# 4. Read and concatenate ERP data.
# ============================================================


def load_and_concatenate_erp() -> dict[str, np.ndarray]:
    """Read all subject ERP files and concatenate valid electrodes along rows."""
    # Sort by filename so the same input set produces the same electrode order across runs.
    npz_files = sorted(ERP_DIR.glob("sub-*_erp_char_sent.npz"))

    # Stop immediately when there is no input, avoiding empty figures or empty npz outputs.
    if not npz_files:
        raise RuntimeError(f"No ERP npz files found in: {ERP_DIR}")

    # ERP matrices for the two conditions are collected in separate lists and vstacked at the end.
    word_erp_list: list[np.ndarray] = []
    sentence_erp_list: list[np.ndarray] = []

    # Epoch counts are subject-level values; repeat them per electrode so each output npz row can be queried directly.
    word_epoch_count_list: list[np.ndarray] = []
    sentence_epoch_count_list: list[np.ndarray] = []

    # These lists hold per-electrode metadata and must stay exactly aligned with ERP matrix row order.
    subject_id_list: list[np.ndarray] = []
    ch_name_list: list[np.ndarray] = []
    source_file_list: list[np.ndarray] = []

    # The first valid subject defines the shared time axis; later subjects must match it.
    times_ref: np.ndarray | None = None

    # subject_stats is only for runtime summaries to inspect valid channels and epoch counts by subject.
    subject_stats: list[tuple[str, int, int, int]] = []

    for file_path in npz_files:
        # Subject ID comes directly from the BIDS-style filename, e.g. the prefix before sub-01_... is sub-01.
        subject_id = file_path.name.split("_", 1)[0]

        # allow_pickle=True supports object-typed ch_names.
        with np.load(file_path, allow_pickle=True) as data:
            # Word ERP is erp_char and sentence ERP is erp_sent; rows represent electrodes in both arrays.
            erp_word = np.asarray(data["erp_char"], dtype=np.float64)
            erp_sentence = np.asarray(data["erp_sent"], dtype=np.float64)

            # An electrode must be finite at all time points in both word and sentence ERPs to enter the plot/export table.
            valid_mask = np.isfinite(erp_word).all(axis=1) & np.isfinite(erp_sentence).all(axis=1)

            # If all electrodes from one subject are invalid, skip that subject and continue with the remaining files.
            if int(valid_mask.sum()) == 0:
                print(f"[warning] {file_path.name}: no valid channels after finite filtering, skipped")
                continue

            # Time axes must match across subjects before columns can be concatenated into one matrix.
            times = np.asarray(data["times"], dtype=np.float64)
            times_ref = require_same_times(times_ref, times, file_path)

            # Keep only ERP rows and channel names corresponding to valid electrodes.
            erp_word = erp_word[valid_mask]
            erp_sentence = erp_sentence[valid_mask]
            ch_names = channel_names_from_npz(data, valid_mask)

            # Convert subject-level epoch counts to int for printing and for repeated per-electrode arrays.
            n_word_epochs = int(np.asarray(data["n_char_epochs"]).item())
            n_sentence_epochs = int(np.asarray(data["n_sent_epochs"]).item())

        # Append ERP matrices by electrode; word and sentence use the same valid_mask, so row order stays aligned.
        word_erp_list.append(erp_word)
        sentence_erp_list.append(erp_sentence)

        # Store one subject-level epoch count per valid electrode so later code can query by electrode row.
        word_epoch_count_list.append(np.full(erp_word.shape[0], n_word_epochs, dtype=np.int64))
        sentence_epoch_count_list.append(np.full(erp_sentence.shape[0], n_sentence_epochs, dtype=np.int64))

        # Append per-electrode metadata in the same order so label i matches ERP matrix row i.
        subject_id_list.append(repeated_text(subject_id, ch_names.shape[0]))
        ch_name_list.append(ch_names)
        source_file_list.append(repeated_text(file_path.name, ch_names.shape[0]))

        # Save the current subject summary for a consolidated printout later.
        subject_stats.append((file_path.name, erp_word.shape[0], n_word_epochs, n_sentence_epochs))

    # If every file was skipped, there is no data to plot or export.
    if not word_erp_list or times_ref is None:
        raise RuntimeError("All files were skipped after filtering.")

    # Concatenate valid electrodes from all subjects into all-electrode matrices.
    word_erp = np.vstack(word_erp_list)
    sentence_erp = np.vstack(sentence_erp_list)

    # Concatenate per-electrode metadata; these array lengths should equal the ERP matrix row count.
    subject_ids = np.concatenate(subject_id_list)
    ch_names = np.concatenate(ch_name_list)
    source_files = np.concatenate(source_file_list)

    # electrode_labels are stable, human-checkable labels: subject ID + channel name.
    electrode_labels = np.asarray(
        [f"{subject_id}:{ch_name}" for subject_id, ch_name in zip(subject_ids, ch_names)],
        dtype=str,
    )

    # Print a runtime summary to confirm this run read the official input path.
    print("ERP_DIR:", ERP_DIR)
    print("FIG_DIR:", FIG_DIR)
    print("Subjects loaded:", len(subject_stats))
    print("Total channels (all subjects):", word_erp.shape[0])
    print("ERP shape (word):", word_erp.shape)
    print("ERP shape (sentence):", sentence_erp.shape)
    print("Time range (s):", float(times_ref[0]), "->", float(times_ref[-1]))
    print("--- Per subject summary: (file, n_valid_channels, n_word_epochs, n_sentence_epochs) ---")
    for row in subject_stats:
        print(row)

    return {
        "word_erp": word_erp,
        "sentence_erp": sentence_erp,
        "times": times_ref,
        "subject_ids": subject_ids,
        "ch_names": ch_names,
        "source_files": source_files,
        "electrode_labels": electrode_labels,
        "word_epoch_counts": np.concatenate(word_epoch_count_list),
        "sentence_epoch_counts": np.concatenate(sentence_epoch_count_list),
    }


# ============================================================
# 5. Peak, color, and colorbar-data computation.
# ============================================================


def line_color_data_from_peaks(peaks: np.ndarray, cmap: mpl.colors.Colormap) -> dict[str, np.ndarray]:
    """Convert per-electrode peaks to line-color data using the main-plot rules."""
    # Main-plot color lower bound comes from PLOT_CONFIG, with a tiny positive floor to avoid zero-width Normalize ranges.
    v_min = max(float(PLOT_CONFIG["VMIN"]), 1e-6)

    # Main-plot color upper bound uses the configured percentile; the previous official Fig. 3 used the 99.3 percentile.
    v_max = max(float(np.percentile(peaks, PLOT_CONFIG["VMAX_PERCENTILE"])), v_min * (1.0 + 1e-6))

    # Clip peaks to [v_min, v_max] first so extremes do not distort the color-mapping range.
    safe_peaks = np.clip(peaks, v_min, v_max)

    # Normalize manually to 0..1; if bounds nearly coincide, use the colormap start for every line.
    div = v_max - v_min
    if np.isclose(div, 0.0):
        color_values = np.zeros_like(safe_peaks)
    else:
        color_values = (safe_peaks - v_min) / div

    # Clip once more so values entering the colormap are always in the valid range.
    color_values = np.clip(color_values, 0.0, 1.0)

    # Colormaps usually return alpha=1; the main plot also applies LINE_ALPHA.
    line_rgba = cmap(color_values)

    # This version multiplies in LineCollection alpha so external scripts can directly reproduce translucent lines.
    line_rgba_with_alpha = line_rgba.copy()
    line_rgba_with_alpha[:, 3] = line_rgba_with_alpha[:, 3] * float(PLOT_CONFIG["LINE_ALPHA"])

    return {
        "line_color_values": color_values,
        "line_rgba": line_rgba,
        "line_rgba_with_alpha": line_rgba_with_alpha,
        "line_hex": rgba_to_hex_strings(line_rgba),
        "line_hex_with_alpha": rgba_to_hex_strings(line_rgba_with_alpha),
        "line_color_vmin": np.asarray(v_min),
        "line_color_vmax": np.asarray(v_max),
    }


def colorbar_data_from_peaks(full_epoch_peaks: np.ndarray) -> dict[str, np.ndarray]:
    """Compute colorbar limits and ticks using the colorbar rules."""
    # Colorbar lower bound is fixed at 0.01; this differs from the 1e-6 safety floor used for main-plot line color.
    v_min = float(PLOT_CONFIG["COLORBAR_VMIN"])

    # Colorbar upper bound uses the 99.3 percentile of full-epoch peaks and is forced strictly above v_min.
    v_max = max(
        float(np.percentile(full_epoch_peaks, PLOT_CONFIG["COLORBAR_VMAX_PERCENTILE"])),
        v_min * (1.0 + 1e-6),
    )

    # Colorbars always show 6 evenly spaced ticks to keep the two colorbar layouts consistent.
    tick_values = np.linspace(v_min, v_max, int(PLOT_CONFIG["COLORBAR_TICK_COUNT"]))

    # The first tick is displayed visually as 0; other ticks keep two decimals, matching the original annotation style.
    tick_labels = np.asarray(["0" if i == 0 else f"{value:.2f}" for i, value in enumerate(tick_values)], dtype=str)

    return {
        "colorbar_peak_values_full_epoch": full_epoch_peaks,
        "colorbar_vmin": np.asarray(v_min),
        "colorbar_vmax": np.asarray(v_max),
        "colorbar_vmax_percentile": np.asarray(PLOT_CONFIG["COLORBAR_VMAX_PERCENTILE"]),
        "colorbar_tick_values": tick_values,
        "colorbar_tick_labels": tick_labels,
    }


def prefixed_fields(prefix: str, fields: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Add the sentence_ or word_ prefix to output fields for one condition."""
    # npz is a flat key-value structure, so prefixes avoid collisions such as sentence/word peak_values.
    return {f"{prefix}_{name}": value for name, value in fields.items()}


def condition_output_fields(
    spec: ConditionSpec,
    erp_data: dict[str, np.ndarray],
    mask: np.ndarray,
    cmap: mpl.colors.Colormap,
    cmap_rgba_samples: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute all fields that one condition needs to save into the npz."""
    # Select the ERP matrix by condition prefix, such as sentence_erp or word_erp.
    erp = erp_data[f"{spec.prefix}_erp"]

    # Main-plot line colors use per-electrode maxima inside the display window.
    peak_values = np.max(erp[:, mask], axis=1)

    # Standalone colorbars use per-electrode maxima over the full epoch, matching plot_colorbar_final_fixed().
    full_epoch_peak_values = np.max(erp, axis=1)

    # Compute each main-plot electrode line's color, hex value, and color-normalization range.
    line_color_data = line_color_data_from_peaks(peak_values, cmap)

    # Compute colorbar limits and ticks for this condition.
    colorbar_data = colorbar_data_from_peaks(full_epoch_peak_values)

    # These fields belong to the current condition and will be prefixed to avoid collisions with the other condition.
    fields = {
        "fig3_condition_name": np.asarray(spec.fig3_condition_name),
        "erp_key": np.asarray(spec.erp_key),
        "epoch_count_key": np.asarray(spec.epoch_count_key),
        "erp": erp,
        "epoch_counts": erp_data[f"{spec.prefix}_epoch_counts"],
        "peak_values": peak_values,
        "peak_window_ms": np.asarray(PLOT_CONFIG["XLIM"], dtype=np.float64),
        "colormap_rgba_samples": cmap_rgba_samples,
        **line_color_data,
        **colorbar_data,
    }

    return prefixed_fields(spec.prefix, fields)


def save_peak_color_data(erp_data: dict[str, np.ndarray]) -> Path:
    """Save per-electrode ERP, peak, and color-mapping data as an npz."""
    # The main plot and export must use the same truncated colormap.
    cmap = make_truncated_cmap()

    # Save 256 colormap samples so external scripts can reproduce or inspect color mapping.
    cmap_rgba_samples = cmap(np.linspace(0.0, 1.0, 256))

    # Sentence and word conditions share one time axis, so the display-window mask is computed once.
    mask = plot_window_mask(erp_data["times"])

    # Compute output fields per condition; sentence and word each have their own peaks, line colors, and colorbar data.
    condition_fields: dict[str, np.ndarray] = {}
    for spec in CONDITION_SPECS:
        condition_fields.update(condition_output_fields(spec, erp_data, mask, cmap, cmap_rgba_samples))

    # Peak/color data are ERP processing results, saved under Proc/ERP alongside the input ERP npz files.
    out_path = ERP_DIR / PEAK_COLOR_DATA_FILE

    # Compressed output noticeably reduces ERP matrix size while keeping all fields needed to reproduce colors later.
    np.savez_compressed(
        out_path,
        condition_name=np.asarray("ERP"),
        input_erp_dir=np.asarray(str(ERP_DIR)),
        figure_dir=np.asarray(str(FIG_DIR)),
        condition_prefixes=np.asarray([spec.prefix for spec in CONDITION_SPECS], dtype=str),
        subject_ids=erp_data["subject_ids"],
        ch_names=erp_data["ch_names"],
        electrode_labels=erp_data["electrode_labels"],
        source_files=erp_data["source_files"],
        times=erp_data["times"],
        colormap_name=np.asarray(PLOT_CONFIG["CMAP"]),
        colormap_trunc_max=np.asarray(PLOT_CONFIG["CMAP_TRUNC_MAX"]),
        colormap_rgba_samples=cmap_rgba_samples,
        line_alpha=np.asarray(PLOT_CONFIG["LINE_ALPHA"]),
        line_color_vmax_percentile=np.asarray(PLOT_CONFIG["VMAX_PERCENTILE"]),
        colorbar_vmin_setting=np.asarray(PLOT_CONFIG["COLORBAR_VMIN"]),
        colorbar_vmax_percentile_setting=np.asarray(PLOT_CONFIG["COLORBAR_VMAX_PERCENTILE"]),
        **condition_fields,
    )

    print(f"Saved: {out_path}")
    return out_path


# ============================================================
# 6. Draw colorbars and the ERP main plot.
# ============================================================


def plot_colorbar_final_fixed(full_epoch_peaks: np.ndarray, condition_name: str) -> None:
    """Draw the standalone vertical colorbar for one condition."""
    # Use a fixed font to avoid SVG layout differences from system fallback fonts.
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

    # Colorbar range and ticks come from the shared helper so exported npz and SVG match exactly.
    colorbar_data = colorbar_data_from_peaks(full_epoch_peaks)
    v_min = float(colorbar_data["colorbar_vmin"])
    v_max = float(colorbar_data["colorbar_vmax"])

    # Create a narrow, tall canvas dedicated to the colorbar.
    fig, ax = plt.subplots(figsize=(COLORBAR_WIDTH_MM * MM_TO_INCH, COLORBAR_HEIGHT_MM * MM_TO_INCH))

    # Put the colorbar axis in a narrow central region, leaving side space for ticks and labels.
    fig.subplots_adjust(left=0.45, right=0.65, top=0.96, bottom=0.04)

    # The main plot and colorbar use the same truncated colormap.
    cmap = make_truncated_cmap()

    # Normalize maps real peak values to the colormap's 0..1 input range.
    norm = mpl.colors.Normalize(vmin=v_min, vmax=v_max)

    # ScalarMappable only needs a colormap and norm; no image data are required.
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation="vertical")

    # Put ticks on the left and label on the right to match the original Fig. 3 colorbar style.
    colorbar.ax.yaxis.set_ticks_position("left")
    colorbar.set_ticks(colorbar_data["colorbar_tick_values"])
    colorbar.set_ticklabels(colorbar_data["colorbar_tick_labels"])
    colorbar.ax.tick_params(labelsize=PLOT_CONFIG["TICK_SIZE"])
    colorbar.ax.yaxis.set_label_position("right")
    colorbar.set_label(
        "Peak HGA (z)",
        rotation=90,
        y=0.35,
        ha="left",
        va="center",
        fontsize=PLOT_CONFIG["LABEL_SIZE"],
        labelpad=6,
    )

    # condition_name goes directly into the filename, such as Word_Onset or Sentence_Onset.
    out_file = FIG_DIR / f"ERP_color_map_{condition_name}.svg"
    fig.savefig(out_file, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"Saved: {out_file}")


def plot_final_color_guided(erp_data: dict[str, np.ndarray]) -> None:
    """Draw the two-panel Fig. 3 ERP main plot."""
    # The upper panel is fixed to sentence onset and the lower panel to word onset.
    panel_order = (
        ("sentence", erp_data["sentence_erp"]),
        ("word", erp_data["word_erp"]),
    )

    # Create a two-row, one-column main-figure canvas.
    fig, axes = plt.subplots(2, 1, figsize=PLOT_CONFIG["FIG_SIZE"])

    # Convert the time axis from seconds to milliseconds to match x ticks and XLIM.
    times_ms_full = erp_data["times"] * 1000.0

    # Both panels use the same time-point mask.
    mask = plot_window_mask(erp_data["times"])
    plot_times = times_ms_full[mask]

    # Electrode lines in the main plot and colorbars use the same truncated colormap.
    cmap = make_truncated_cmap()

    for panel_idx, ax1 in enumerate(axes):
        # Select the ERP matrix for the current panel and crop it to the display window.
        _, data = panel_order[panel_idx]
        plot_data = data[:, mask]

        # Each electrode's peak is used for sorting and line-color mapping.
        peaks = np.max(plot_data, axis=1)

        # Sort peaks ascending so weaker response lines draw first and stronger lines stay visible.
        sort_idx = np.argsort(peaks)
        sorted_data = plot_data[sort_idx]
        sorted_peaks = peaks[sort_idx]

        # Use a small fraction of highest-peak electrodes for the highlighted mean; keep at least one electrode.
        n_top = max(1, int(len(sorted_peaks) * PLOT_CONFIG["TOP_CHANNEL_FRACTION"]))
        top_data = sorted_data[-n_top:]

        # The highlighted curve is the mean of top electrodes at each time point.
        mean_trace = np.mean(top_data, axis=0)

        # The SEM band uses the same top-electrode set.
        sem_trace = np.std(top_data, axis=0) / np.sqrt(n_top)

        # Compute colors for sorted lines with the same helper used by npz export to avoid divergent rules.
        color_data = line_color_data_from_peaks(sorted_peaks, cmap)

        # LineCollection needs one point sequence per line with shape (n_channels, n_times, 2).
        t_mat = np.tile(plot_times, (sorted_data.shape[0], 1))
        segments = np.stack((t_mat, sorted_data), axis=2)

        # Draw all background electrode lines at once; this is faster than per-line ax.plot and keeps color mapping unified.
        line_collection = LineCollection(
            segments,
            cmap=cmap,
            norm=mpl.colors.Normalize(vmin=0, vmax=1),
            alpha=PLOT_CONFIG["LINE_ALPHA"],
            linewidths=PLOT_CONFIG["LINE_WIDTH_BG"],
            zorder=2,
        )
        line_collection.set_array(color_data["line_color_values"])
        ax1.add_collection(line_collection)

        # Lower SEM boundary, used both for plotting and to compute the minimum y value the left axis must cover.
        sem_lower = mean_trace - sem_trace

        # Upper SEM boundary, used both for plotting and to compute the maximum y value the left axis must cover.
        sem_upper = mean_trace + sem_trace

        # The left axis contains background electrode lines, the top-electrode mean, and the SEM band.
        # Therefore the y-axis range must include SEM boundaries, not only background lines.
        y_min = min(float(sorted_data.min()), float(sem_lower.min()))
        y_max = max(float(sorted_data.max()), float(sem_upper.max()))

        # Add 10% padding so outer electrode lines or SEM bands do not touch the frame.
        # If all values are identical, use a tiny fixed range to avoid matplotlib auto-expansion warnings.
        y_margin = (y_max - y_min) * 0.1
        if np.isclose(y_margin, 0.0):
            y_margin = max(abs(y_min), 1.0) * 0.1

        # The left axis shows all graphical elements; the x-axis range still uses the shared configuration.
        ax1.set_xlim(PLOT_CONFIG["XLIM"])
        ax1.set_ylim(y_min - y_margin, y_max + y_margin)
        ax1.set_xticks(PLOT_CONFIG["X_TICKS"])
        ax1.yaxis.set_major_locator(MaxNLocator(nbins=PLOT_CONFIG["Y_TICKS_N"]))
        ax1.tick_params(axis="both", labelsize=PLOT_CONFIG["TICK_SIZE"])
        ax1.set_ylabel("HGA (z)", fontsize=PLOT_CONFIG["LABEL_SIZE"])

        # x=0 is stimulus onset; a dark gray vertical line helps locate onset within the -500 to 1000 ms window.
        # zorder is below background and mean lines so the reference line does not obscure data curves.
        ax1.axvline(0, color=PLOT_CONFIG["ZERO_LINE_COLOR"], linewidth=0.6, alpha=0.95, zorder=1)

        # Keep the x-axis title only on the lower panel to avoid duplicate text.
        if panel_idx == len(axes) - 1:
            ax1.set_xlabel("Time lag (ms)", fontsize=PLOT_CONFIG["LABEL_SIZE"])
        else:
            ax1.set_xlabel("")

        # Draw the highlighted mean line directly on the left axis, sharing the y-axis with background electrode lines.
        target_color = PLOT_CONFIG["HIGHLIGHT_COLOR"]
        ax1.plot(plot_times, mean_trace, color=target_color, linewidth=PLOT_CONFIG["LINE_WIDTH_MEAN"], zorder=4)
        ax1.fill_between(
            plot_times,
            sem_lower,
            sem_upper,
            color=target_color,
            alpha=0.2,
            zorder=3,
        )

        # Hide the top spine for a clean manuscript style.
        ax1.spines["top"].set_visible(False)

        # The main plot keeps only the left y-axis; hide the right spine to avoid suggesting a second y-axis.
        ax1.spines["right"].set_visible(False)

        # Keep each panel nearly square to preserve the original Fig. 3 proportions.
        ax1.set_box_aspect(1)

    # Tighten layout automatically, then leave a small gap between the two panels.
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.35)

    # Save the main figure SVG.
    out_file = FIG_DIR / "ERP_sentence_character.svg"
    fig.savefig(out_file, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"Saved: {out_file}")


# ============================================================
# 7. Main entry point.
# ============================================================


def main() -> None:
    """Read ERP data, save peak/color data, and generate all Fig. 3 figure files."""
    # Read all ERP and electrode metadata once; later export and plotting reuse the same data.
    erp_data = load_and_concatenate_erp()

    # Save per-electrode peak/color data first so it uses the same parameters as this plotting run.
    save_peak_color_data(erp_data)

    # The two standalone colorbars use full-epoch peaks.
    for spec in CONDITION_SPECS:
        full_epoch_peaks = np.max(erp_data[f"{spec.prefix}_erp"], axis=1)
        plot_colorbar_final_fixed(full_epoch_peaks, spec.fig3_condition_name)

    # Generate the two-panel ERP main figure last.
    plot_final_color_guided(erp_data)


if __name__ == "__main__":
    main()
