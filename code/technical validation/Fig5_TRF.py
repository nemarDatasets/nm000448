'''
Summarize and visualize sEEG TRF (Temporal Response Function) results for the TSH project.

This script reads per-subject TRF npz files already estimated by eelbrain, merges electrodes from different
subjects along the channel axis, and generates the multi-panel SVG and companion peak/color-mapping npz used
for Fig. 5. TRF represents each electrode's response strength to stimulus features at different time lags;
Peak refers to the positive peak of each of the 7 stimulus-feature TRFs within the 0-500 ms window.

Input:
    derivatives/Proc/TRF/sub-*_trf_eelbrain.npz
    Each file corresponds to one subject and contains at least:
    - TRF_standardized_scale: TRF on the standardized feature scale, with shape
      (n_channels, n_lags, n_features)。
    - lags: Lag time axis in seconds, with shape (n_lags,). All subjects must use the same time axis.
    - ch_names: Channel names for the current subject, with shape (n_channels,).

Workflow:
    1. load_and_merge_trf() reads subject npz files one by one, checks TRF dimensions, channel-name counts,
       and lag-axis consistency; it converts TRF from (n_channels, n_lags, n_features) to
       (n_features, n_channels, n_lags), then merges all subjects along the channel axis.
    2. main() builds an all-True channel mask, meaning all electrodes participate as background curves.
    3. plot_final_trf_multicolor() draws separate TRF panels for 7 features: background lines are colored by
       a shared color mapping from 0-500 ms peaks; for each feature, electrodes in the top 5% of all-electrode
       peaks and with peak > 0 are used for the mean curve and SEM, and their peak latencies are summarized in
       the lower-right violin/box panel.

Output:
    - derivatives/Figures/Fig_5/TRFs.svg: Standardized-scale TRF figure.
    - derivatives/Proc/TRF/TRFs_scale_peak_values_colormap.npz: all-electrode peaks, peak latencies,
      RGBA colors, selected top-5% mask, and subject_ids, ch_names,
      electrode_labels。
'''

from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter, MaxNLocator


# ============================================================
# Fixed configuration.
# ============================================================
# One TRF npz per subject; only edit this path when moving the processing-result directory.
TRF_DIR = Path("/workspace/TSH sEEG dataset/derivatives/Proc/TRF")
# Match only per-subject TRF files, where * corresponds to the subject ID.
TRF_PATTERN = "sub-*_trf_eelbrain.npz"
# This figure uses the standardized feature scale.
TRF_SCALE_KEY = "TRF_standardized_scale"
# Figure output directory.
OUTPUT_DIR = Path("/workspace/TSH sEEG dataset/derivatives/Figures/Fig_5")
OUTPUT_NAME = "TRFs.svg"
# The peak/color npz is a TRF processing artifact saved under Proc/TRF to support color-mapping reproduction.
PEAK_COLOR_OUTPUT_DIR = TRF_DIR
PEAK_COLOR_OUTPUT_NAME = "TRFs_scale_peak_values_colormap.npz"

PEAK_WINDOW_MS = (0, 500)       # Peak window used by mean-curve electrode selection and panel d latencies.
TOP_PEAK_FRACTION = 0.05        # Select the top 5% of all-electrode peaks for each feature first.
VIOLIN_XLIM = (-100, 600)       # Latency display range for panel d.
# Manual y-axis lower bounds for feature panels; order must exactly match FULL_NAMES.
Y_AXIS_MIN_BY_FEATURE = [-0.01, -0.001, -0.002, -0.004, -0.002, -0.002, -0.002]

# Display names for the 7 modeled stimulus features; order corresponds to TRF feature-axis indices 0..6.
FULL_NAMES = [
    "Envelope",             # Broadband speech amplitude envelope.
    "Envelope Peak",        # Envelope peak/onset boundary.
    "Rate Peak",            # Acoustic rate-signal peak.
    "Character Onset",      # Character/word onset event.
    "Sentence Onset",       # Sentence onset event.
    "Character Frequency",  # Character frequency.
    "Surprisal",            # Character-level surprisal.
]
# Short labels used by the violin panel.
SHORT_NAMES = ["Env", "Env\nPeak", "Rate\nPeak", "Char\nOnset", "Sent\nOnset", "Char\nFreq", "Surp"]

# ============================================================
# Figure style.
# ============================================================
# Use a fixed font so SVG layout stays consistent across machines.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial"]
# Use Arial for math text too, so axis exponent text matches regular text.
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Arial"
plt.rcParams["mathtext.it"] = "Arial:italic"
plt.rcParams["mathtext.bf"] = "Arial:bold"

MM_TO_INCH = 1 / 25.4
FIG_WIDTH_MM = 185              # 185 mm corresponds to a common two-column journal figure width.
FIG_HEIGHT_MM = 185 * 12 / 20  # Height derived from a 20:12 aspect ratio.

# Centralized font sizes, line widths, and axis ranges simplify figure-wide visual adjustments.
PLOT_CONFIG = {
    "FONT_ABC": 8,
    "FONT_TITLE": 7,
    "FONT_LABEL": 7,
    "FONT_TICK": 7,
    "FONT_LEGEND": 7,
    "LINE_WIDTH_MEAN": 1.2,
    "LINE_WIDTH_BG": 0.25,
    "LINE_WIDTH_GRID": 0.6,
    "XLIM": (-100, 1000),
    "XTICKS": [0, 200, 400, 600, 800],
    "CMAP": "magma_r",
}


def get_feature_peak_values_and_indices(data_2d, peak_time_mask):
    """Compute each channel's maximum positive response in the peak window and its global lag index.

    Args:
        data_2d: TRF matrix for the current feature, with shape (n_channels, n_lags).
        peak_time_mask: Boolean mask defining the peak window, with length equal to the full lag axis.

    Returns:
        peak_values: Maximum value for each channel within the peak window.
        full_peak_indices: Indices of those peaks on the full lag axis, directly mappable to times_ms.
    """
    # Locate local peaks inside the window first, then map back to the full lag axis so latency indices align.
    peak_window_indices = np.flatnonzero(peak_time_mask)
    if peak_window_indices.size == 0:
        raise ValueError(f"No lag samples found in peak window {PEAK_WINDOW_MS} ms")

    # All peaks, top-5% electrodes, and panel d latencies use this same window so selection only reflects the target interval.
    window_data = data_2d[:, peak_time_mask]

    local_peak_indices = np.argmax(window_data, axis=1)
    peak_values = window_data[np.arange(window_data.shape[0]), local_peak_indices]
    full_peak_indices = peak_window_indices[local_peak_indices]
    return peak_values, full_peak_indices


def select_top_peak_rows(peak_values, top_fraction):
    """Select channel row indices in the top peak fraction across all electrodes and with peak > 0.

    Args:
        peak_values: One-dimensional peak array with length equal to the current feature's electrode count.
        top_fraction: Selection fraction computed from the all-electrode count.

    Returns:
        selected_rows: Original row indices satisfying the rule.
    """
    # Treat nan/inf as -inf during sorting so finite peaks are prioritized for the top 5%.
    peak_values = np.asarray(peak_values, dtype=np.float64)
    safe_peak_values = np.where(np.isfinite(peak_values), peak_values, -np.inf)

    n_keep = max(1, int(np.ceil(safe_peak_values.size * top_fraction)))
    candidate_rows = np.argsort(safe_peak_values)[-n_keep:]

    selected_rows = candidate_rows[peak_values[candidate_rows] > 0]
    return selected_rows


def get_y_axis_min(feature_index):
    """Return the manually configured y-axis lower bound for a feature panel.

    Args:
        feature_index: Feature index in FULL_NAMES.

    Returns:
        y-axis lower bound for the current feature.

    """
    configured_min = list(Y_AXIS_MIN_BY_FEATURE)
    if len(configured_min) != len(FULL_NAMES):
        raise ValueError(
            f"Y_AXIS_MIN_BY_FEATURE should have {len(FULL_NAMES)} values, "
            f"got {len(configured_min)} values"
        )
    return float(configured_min[feature_index])


def set_single_axis_limits(ax, data_arrays, y_axis_min):
    """Set the left y-axis range for one TRF panel.

    Args:
        ax: matplotlib axis whose y-range should be set.
        data_arrays: Visible data arrays in the panel, such as background matrix, mean curve, and SEM boundaries.
        y_axis_min: Manual y-axis lower bound for the current feature.
    """
    # Many background channels are present; updating min/max array by array avoids memory-heavy large concatenations.
    data_min = np.inf
    data_max = -np.inf
    for values in data_arrays:
        if values is None:
            continue
        values = np.asarray(values, dtype=np.float64)
        finite_values = values[np.isfinite(values)]
        if finite_values.size:
            data_min = min(data_min, float(np.min(finite_values)))
            data_max = max(data_max, float(np.max(finite_values)))

    # Give empty-data panels a stable range so they can still render normally.
    if not np.isfinite(data_min) or not np.isfinite(data_max):
        ax.set_ylim(y_axis_min, 0)
        return

    # The lower bound is fixed manually; the upper bound adds 5% data-driven padding so curves clear the panel top.
    padding = max((data_max - y_axis_min) * 0.05, 1e-6)
    # Include at least 0 in the upper bound so the TRF baseline remains visible.
    y_max = max(data_max + padding, 0)
    ax.set_ylim(y_axis_min, y_max)


def build_shared_color_norm(TRF_data, mask_gray, peak_time_mask, times_ms):
    """Build peak-color normalization shared by all feature panels.

    Args:
        TRF_data: Merged TRF with shape (n_features, all_channels, n_lags).
        mask_gray: Background-channel boolean mask with length all_channels.
        peak_time_mask: Peak-window boolean mask with length n_lags.
        times_ms: Full lag axis in milliseconds.

    Returns:
        norm: matplotlib Normalize object.
        peak_values_by_feature: Peak matrix with shape (n_features, all_channels).
        peak_latencies_by_feature: Peak-latency matrix aligned to peak_values_by_feature, in ms.
    """
    # Pool peaks across all features and background electrodes so one color has the same magnitude throughout the figure.
    all_peak_values = []
    peak_values_by_feature = []
    peak_latencies_by_feature = []
    for feature_index in range(TRF_data.shape[0]):
        raw_data = TRF_data[feature_index, mask_gray, :]
        peak_values, peak_indices = get_feature_peak_values_and_indices(raw_data, peak_time_mask)
        peak_values_by_feature.append(peak_values)
        peak_latencies_by_feature.append(times_ms[peak_indices])
        # Use only finite values for the color range so Normalize input stays stable.
        finite_peak_values = peak_values[np.isfinite(peak_values)]
        if finite_peak_values.size:
            all_peak_values.append(finite_peak_values)

    peak_values_by_feature = np.asarray(peak_values_by_feature, dtype=np.float64)
    peak_latencies_by_feature = np.asarray(peak_latencies_by_feature, dtype=np.float64)

    all_peak_values = np.concatenate(all_peak_values)
    color_min = float(np.min(all_peak_values))
    color_max = float(np.max(all_peak_values))
    # If all peaks are identical, Normalize bounds coincide; add a tiny range only to make color mapping defined.
    if np.isclose(color_min, color_max):
        color_max = color_min + 1e-12
    print(f"Shared color peak range: [{color_min:.6g}, {color_max:.6g}]")
    norm = mpl.colors.Normalize(vmin=color_min, vmax=color_max)
    return norm, peak_values_by_feature, peak_latencies_by_feature


def save_peak_color_npz(peak_values, peak_latencies_ms, color_norm, electrode_metadata):
    """Save all-electrode peaks, peak latencies, and the color mapping actually used in the figure.

    Args:
        peak_values: Peak matrix with shape (n_features, all_channels).
        peak_latencies_ms: Peak-latency matrix aligned to peak_values, in ms.
        color_norm: Peak-color normalization object shared by the whole figure.
        electrode_metadata: Channel metadata containing subject_ids, ch_names, and electrode_labels.
    """
    n_channels = peak_values.shape[1]
    for field_name in ("subject_ids", "ch_names", "electrode_labels"):
        field_values = np.asarray(electrode_metadata[field_name])
        if field_values.ndim != 1 or field_values.shape[0] != n_channels:
            raise ValueError(
                f"{field_name} should be a 1D array with {n_channels} rows, got {field_values.shape}"
            )

    # Save both the colormap name and sampled RGBA table so the npz alone can reproduce color mapping.
    cmap_name = PLOT_CONFIG["CMAP"]
    cmap = plt.get_cmap(cmap_name)
    peak_colors_rgba = cmap(color_norm(peak_values))
    colormap_sample_positions = np.linspace(0, 1, 256)
    colormap_sample_rgba = cmap(colormap_sample_positions)

    # Save the electrode mask used by the mean curves and panel d so selected electrodes can be reviewed later.
    selected_top5_positive_mask = np.zeros_like(peak_values, dtype=bool)
    for feature_index in range(peak_values.shape[0]):
        selected_rows = select_top_peak_rows(peak_values[feature_index], TOP_PEAK_FRACTION)
        selected_top5_positive_mask[feature_index, selected_rows] = True

    # Peak/color data are reproducible figure-processing results, so they are saved with the TRF npz files.
    PEAK_COLOR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PEAK_COLOR_OUTPUT_DIR / PEAK_COLOR_OUTPUT_NAME
    np.savez_compressed(
        out_path,
        input_trf_dir=np.asarray(str(TRF_DIR)),
        figure_dir=np.asarray(str(OUTPUT_DIR)),
        subject_ids=electrode_metadata["subject_ids"],
        ch_names=electrode_metadata["ch_names"],
        electrode_labels=electrode_metadata["electrode_labels"],
        peak_values=peak_values,
        peak_latencies_ms=peak_latencies_ms,
        peak_colors_rgba=peak_colors_rgba,
        selected_top5_positive_mask=selected_top5_positive_mask,
        feature_names=np.asarray(FULL_NAMES),
        short_feature_names=np.asarray(SHORT_NAMES),
        colormap_name=np.asarray(cmap_name),
        colormap_vmin=np.asarray(color_norm.vmin),
        colormap_vmax=np.asarray(color_norm.vmax),
        colormap_sample_positions=colormap_sample_positions,
        colormap_sample_rgba=colormap_sample_rgba,
        peak_window_ms=np.asarray(PEAK_WINDOW_MS),
        top_peak_fraction=np.asarray(TOP_PEAK_FRACTION),
    )
    print(f"Saved peak/color data: {out_path}")


def load_and_merge_trf():
    """Read all subject TRFs and merge them along the channel axis.

    Returns:
        trf_scale_merged: Standardized-scale TRF with shape (n_features, all_channels, n_lags).
        lags_ref: Shared lag axis for all subjects, in seconds.
        electrode_metadata: subject_ids, ch_names, and electrode_labels aligned row-by-row with all_channels.
    """
    # Fix file order so the merged channel axis and metadata order are reproducible.
    file_paths = sorted(TRF_DIR.glob(TRF_PATTERN))
    if not file_paths:
        raise FileNotFoundError(f"No TRF files found under: {TRF_DIR} with pattern {TRF_PATTERN}")

    print(f"Found {len(file_paths)} TRF files. Loading...")
    trf_scale_list = []
    subject_id_list = []
    ch_name_list = []
    lags_ref = None

    for file_path in file_paths:
        print(f"Loading: {file_path.name}")
        # npz files saved by eelbrain may contain object fields, so allow pickle when reading.
        data = np.load(file_path, allow_pickle=True)

        # Normalize to float64 so peak detection, means, and plotting use consistent numerical precision.
        trf_scale_sub = np.asarray(data[TRF_SCALE_KEY], dtype=np.float64)
        lags_sub = np.asarray(data["lags"], dtype=np.float64)

        if trf_scale_sub.ndim != 3:
            raise ValueError(f"{file_path.name}: {TRF_SCALE_KEY} shape should be 3D, got {trf_scale_sub.shape}")

        # Subject ID comes from the filename prefix and is copied to each channel for electrode provenance.
        subject_id = file_path.name.split("_", 1)[0]
        if "ch_names" not in data.files:
            raise KeyError(f"{file_path.name}: missing required field 'ch_names'")
        ch_names_sub = np.asarray(data["ch_names"]).astype(str)
        n_channels_sub = trf_scale_sub.shape[0]
        if ch_names_sub.ndim != 1 or ch_names_sub.shape[0] != n_channels_sub:
            raise ValueError(
                f"{file_path.name}: ch_names should be 1D with {n_channels_sub} rows, got {ch_names_sub.shape}"
            )
        # dtype=object lets NumPy store full subject-ID strings, such as "sub-01".
        subject_id_list.append(np.full(n_channels_sub, subject_id, dtype=object))
        ch_name_list.append(ch_names_sub)

        # All subjects must share the lag axis before responses can be merged at the same time points.
        if lags_ref is None:
            lags_ref = lags_sub
        elif lags_sub.shape != lags_ref.shape or not np.allclose(lags_sub, lags_ref, atol=1e-8):
            raise ValueError(f"{file_path.name}: lags mismatch across subjects")

        # After moving the feature axis first, TRF_data[i] contains all electrode curves for feature i.
        trf_scale_sub = np.transpose(trf_scale_sub, (2, 0, 1))
        trf_scale_list.append(trf_scale_sub)

    # axis=1 is the merged channel axis; metadata are concatenated in the same file and channel order.
    trf_scale_merged = np.concatenate(trf_scale_list, axis=1)
    subject_ids = np.concatenate(subject_id_list)
    ch_names = np.concatenate(ch_name_list)
    # Keep the subject:channel format consistent with ERP output for manual cross-result checks.
    electrode_labels = np.asarray(
        [f"{subject_id}:{ch_name}" for subject_id, ch_name in zip(subject_ids, ch_names)],
        dtype=str,
    )
    electrode_metadata = {
        "subject_ids": subject_ids,
        "ch_names": ch_names,
        "electrode_labels": electrode_labels,
    }
    print(f"Merged scale TRF shape: {trf_scale_merged.shape}")
    print(f"Merged electrode metadata rows: {subject_ids.shape[0]}")

    return trf_scale_merged, lags_ref, electrode_metadata


def plot_final_trf_multicolor(
    TRF_data,
    output_name,
    scale_label,
    mask_gray,
    lags,
    electrode_metadata,
    full_feature_names,
    short_feature_names,
):
    """Draw the multi-panel TRF figure and save it as SVG.

    Args:
        TRF_data: Merged TRF with shape (n_features, all_channels, n_lags).
        output_name: SVG output filename.
        scale_label: Scale label for terminal logs.
        mask_gray: Background-channel mask with length all_channels.
        lags: Full lag axis in seconds.
        electrode_metadata: Electrode metadata aligned to the channel axis and passed to the peak/color npz.
        full_feature_names: Titles for feature panels.
        short_feature_names: Short y-axis labels for panel d.
    """
    print(f"Plotting {scale_label} TRF figure...")
    # Three feature groups use three highlight colors: acoustic, character/word onset, and lexical/predictive features.
    COLOR_ROW_A = "#4C0384"
    COLOR_ROW_B = "#990A5DFF"
    COLOR_ROW_C = "#D62728"

    n_feats = TRF_data.shape[0]
    n_lags = TRF_data.shape[-1]
    # Use the lag axis saved in the npz so main panels and panel d latencies come from actual model time points.
    lags = np.asarray(lags, dtype=np.float64)
    if lags.shape[0] != n_lags:
        raise ValueError(f"lags length ({lags.shape[0]}) does not match TRF lag dimension ({n_lags})")
    # Floating-point error can store nominal 0 ms as a tiny negative value; rounding keeps 0 ms inside the peak window.
    times_ms = np.round(lags * 1000, decimals=9)

    mask_time = (times_ms >= PLOT_CONFIG["XLIM"][0]) & (times_ms <= PLOT_CONFIG["XLIM"][1])
    plot_times = times_ms[mask_time]
    peak_time_mask = (times_ms >= PEAK_WINDOW_MS[0]) & (times_ms <= PEAK_WINDOW_MS[1])
    shared_norm, peak_values_by_feature, peak_latencies_by_feature = build_shared_color_norm(
        TRF_data,
        mask_gray,
        peak_time_mask,
        times_ms,
    )
    save_peak_color_npz(peak_values_by_feature, peak_latencies_by_feature, shared_norm, electrode_metadata)

    fig = plt.figure(figsize=(FIG_WIDTH_MM * MM_TO_INCH, FIG_HEIGHT_MM * MM_TO_INCH))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.8, wspace=0.55)

    # Seven feature panels occupy 7 cells of a 3x3 grid; the lower-right two rows hold the latency summary panel.
    grid_locations = [
        gs[0, 0],
        gs[0, 1],
        gs[0, 2],
        gs[1, 0],
        gs[1, 1],
        gs[2, 0],
        gs[2, 1],
    ]

    all_peak_latencies = []

    # ---- Draw each feature TRF panel -------------------------------------
    for i in range(n_feats):
        ax1 = fig.add_subplot(grid_locations[i])
        feat_name = full_feature_names[i]

        if i in [0, 1, 2]:
            target_color = COLOR_ROW_A
        elif i in [3, 4]:
            target_color = COLOR_ROW_B
        elif i in [5, 6]:
            target_color = COLOR_ROW_C
        else:
            target_color = "black"

        # ---- Background channels: draw one faint line per channel, colored by peak ----
        sorted_data_bg = None
        data_bg = None
        selected_rows = np.array([], dtype=int)
        peak_indices_bg = np.array([], dtype=int)
        if np.sum(mask_gray) > 0:
            # Keep an explicit channel mask so the same logic can later exclude bad channels.
            data_bg = TRF_data[i, mask_gray, :]
            plot_data_bg = data_bg[:, mask_time]

            # The same 0-500 ms peaks drive background-line colors, mean-curve electrode selection, and panel d latencies.
            peaks_bg, peak_indices_bg = get_feature_peak_values_and_indices(data_bg, peak_time_mask)
            selected_rows = select_top_peak_rows(peaks_bg, TOP_PEAK_FRACTION)

            # Draw weak peaks first and strong peaks later to reduce strong-response curves being hidden by background lines.
            sort_idx_bg = np.argsort(peaks_bg)
            sorted_data_bg = plot_data_bg[sort_idx_bg, :]
            sorted_peaks_bg = peaks_bg[sort_idx_bg]

        # ---- Top 5% positive-peak channels: draw mean and SEM ----
        n_sig = int(selected_rows.size)
        mean_curve = None
        if n_sig > 0 and data_bg is not None:
            # The mean curve must use the same original curves selected by the peak rule so selection and plotting match.
            data_sig = data_bg[selected_rows, :]
            plot_data_sig = data_sig[:, mask_time]
            mean_curve = np.mean(plot_data_sig, axis=0)
            sem_curve = np.std(plot_data_sig, axis=0) / np.sqrt(n_sig)
            selected_peak_latencies = times_ms[peak_indices_bg[selected_rows]]
            all_peak_latencies.append(selected_peak_latencies)
            # Terminal summaries help quickly check the input distribution for panel d.
            print(
                f"{scale_label} | {feat_name}: top {TOP_PEAK_FRACTION:.0%} peak latency "
                f"median={np.median(selected_peak_latencies):.1f} ms, "
                f"IQR=[{np.percentile(selected_peak_latencies, 25):.1f}, "
                f"{np.percentile(selected_peak_latencies, 75):.1f}] ms"
            )
        else:
            all_peak_latencies.append([])

        # ---- Render background lines in batches with LineCollection ----
        if sorted_data_bg is not None:
            cmap = plt.get_cmap(PLOT_CONFIG["CMAP"])
            t_mat = np.tile(plot_times, (sorted_data_bg.shape[0], 1))
            segments = np.stack((t_mat, sorted_data_bg), axis=2)
            # Batched drawing is better than per-channel ax.plot for thousands of background curves.
            lc = LineCollection(
                segments,
                cmap=cmap,
                norm=shared_norm,
                alpha=0.15,
                linewidths=PLOT_CONFIG["LINE_WIDTH_BG"],
            )
            lc.set_array(sorted_peaks_bg)
            ax1.add_collection(lc)
        else:
            ax1.set_ylim(-1, 1)

        ax1.set_xlim(PLOT_CONFIG["XLIM"])
        ax1.set_xticks(PLOT_CONFIG["XTICKS"])
        ax1.tick_params(axis="x", labelsize=PLOT_CONFIG["FONT_TICK"], length=0)
        ax1.xaxis.grid(
            True,
            linestyle="--",
            linewidth=PLOT_CONFIG["LINE_WIDTH_GRID"],
            color="gray",
            alpha=0.3,
        )

        # Display y-axis ticks scaled by 100 so small TRF weights remain readable in compact panels.
        def format_left_axis(x, pos):
            if x == 0:
                return "0"
            val = x * 100
            return f"{val:.1f}"

        ax1.yaxis.set_major_formatter(FuncFormatter(format_left_axis))
        ax1.yaxis.set_major_locator(MaxNLocator(nbins=4))

        ax1.spines["top"].set_visible(False)
        ax1.spines["left"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        # Each panel keeps its own y ticks; the first panel of each row shows the y-axis title to reduce repeated labels.
        ax1.spines["left"].set_visible(True)
        if i in [0, 3, 5]:
            ax1.set_ylabel("TRF weights (z)", fontsize=PLOT_CONFIG["FONT_LABEL"], labelpad=2)
        else:
            ax1.set_ylabel("")
        ax1.tick_params(axis="y", labelleft=True, length=3, labelsize=PLOT_CONFIG["FONT_TICK"])

        ax1.set_xlabel("Time lag (ms)", fontsize=PLOT_CONFIG["FONT_LABEL"])
        ax1.tick_params(axis="x", labelbottom=True)

        # ---- Draw mean and SEM on the same left y-axis ----
        if mean_curve is not None:
            ax1.plot(
                plot_times,
                mean_curve,
                color=target_color,
                lw=PLOT_CONFIG["LINE_WIDTH_MEAN"],
                zorder=10,
            )
            ax1.fill_between(
                plot_times,
                mean_curve - sem_curve,
                mean_curve + sem_curve,
                color=target_color,
                alpha=0.2,
                zorder=9,
                edgecolor="none",
            )
        # Set y-axis limits after drawing all visible curves so the SEM band is fully shown.
        sem_low = None if mean_curve is None else mean_curve - sem_curve
        sem_high = None if mean_curve is None else mean_curve + sem_curve
        y_axis_min = get_y_axis_min(i)
        set_single_axis_limits(
            ax1,
            [sorted_data_bg, mean_curve, sem_low, sem_high],
            y_axis_min,
        )

        # Tick scaling is handled by format_left_axis, so hide matplotlib's automatic exponent text.
        ax1.yaxis.get_offset_text().set_visible(False)

        ax1.axhline(
            0,
            color="gray",
            linestyle="--",
            alpha=0.5,
            linewidth=PLOT_CONFIG["LINE_WIDTH_GRID"],
        )
        ax1.set_title(feat_name, fontsize=PLOT_CONFIG["FONT_TITLE"], loc="left", pad=5)

    # fig.axes follows creation order; in this single-axis layout, first panels by row are indices 0, 3, and 5.
    label_offset_x = -0.25
    label_offset_y = 1.4
    fig.axes[0].text(
        label_offset_x,
        label_offset_y,
        "a",
        transform=fig.axes[0].transAxes,
        fontsize=PLOT_CONFIG["FONT_ABC"],
        fontweight="bold",
        va="top",
    )
    fig.axes[3].text(
        label_offset_x,
        label_offset_y,
        "b",
        transform=fig.axes[3].transAxes,
        fontsize=PLOT_CONFIG["FONT_ABC"],
        fontweight="bold",
        va="top",
    )
    fig.axes[5].text(
        label_offset_x,
        label_offset_y,
        "c",
        transform=fig.axes[5].transAxes,
        fontsize=PLOT_CONFIG["FONT_ABC"],
        fontweight="bold",
        va="top",
    )

    # ---- panel d: violin + box summary of peak latencies from each feature's top 5% electrodes ----
    ax_violin = fig.add_subplot(gs[1:, 2])
    colors_map = [COLOR_ROW_A] * 3 + [COLOR_ROW_B] * 2 + [COLOR_ROW_C] * 2
    # Empty features use nan placeholders so violin/boxplot row counts match the number of panels.
    safe_data = [d if len(d) > 0 else [np.nan] for d in all_peak_latencies]

    parts = ax_violin.violinplot(safe_data, vert=False, showmeans=False, showextrema=False, widths=0.7)
    for k, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors_map[k])
        pc.set_edgecolor(None)
        pc.set_alpha(0.5)

    # Thin boxplots are overlaid on violins to show medians and quartiles.
    lw_box = 0.4
    bp = ax_violin.boxplot(
        safe_data,
        vert=False,
        patch_artist=True,
        widths=0.15,
        showfliers=False,
        zorder=3,
        boxprops=dict(linewidth=lw_box),
        whiskerprops=dict(linewidth=lw_box),
        capprops=dict(linewidth=lw_box),
        medianprops=dict(linewidth=lw_box, color="black"),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_edgecolor("black")
    for median in bp["medians"]:
        median.set_color("black")

    ax_violin.spines["top"].set_visible(False)
    ax_violin.spines["right"].set_visible(False)
    ax_violin.set_xlim(VIOLIN_XLIM)
    ax_violin.set_xticks([0, 200, 400, 600])
    ax_violin.xaxis.grid(
        True,
        linestyle="--",
        linewidth=PLOT_CONFIG["LINE_WIDTH_GRID"],
        color="gray",
        alpha=0.3,
    )
    ax_violin.tick_params(axis="x", length=0)
    ax_violin.set_xlabel("Peak Latency (ms)", fontsize=PLOT_CONFIG["FONT_LABEL"])
    ax_violin.tick_params(axis="both", labelsize=PLOT_CONFIG["FONT_TICK"])
    ax_violin.set_yticks(np.arange(1, n_feats + 1))
    ax_violin.set_yticklabels(short_feature_names)
    # Reverse the y-axis so feature 0 is at the top, matching the left-panel reading order.
    ax_violin.invert_yaxis()
    ax_violin.text(
        -0.2,
        1.15,
        "d",
        transform=ax_violin.transAxes,
        fontsize=PLOT_CONFIG["FONT_ABC"],
        fontweight="bold",
        va="top",
    )

    # ---- Layout and save ----
    plt.subplots_adjust(left=0.08, right=0.92, top=0.92, bottom=0.08)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / output_name
    plt.savefig(out_path, format="svg", bbox_inches="tight", transparent=True)
    print(f"Saved figure: {out_path}")
    plt.close(fig)


def main():
    """Run the complete TRF visualization workflow."""
    trf_scale, lags, electrode_metadata = load_and_merge_trf()
    # This figure uses all merged electrodes as background curves; keep mask form for future bad-channel exclusion.
    mask_gray = np.ones(trf_scale.shape[1], dtype=bool)

    plot_final_trf_multicolor(
        TRF_data=trf_scale,
        output_name=OUTPUT_NAME,
        scale_label="scale",
        mask_gray=mask_gray,
        lags=lags,
        electrode_metadata=electrode_metadata,
        full_feature_names=FULL_NAMES,
        short_feature_names=SHORT_NAMES,
    )


if __name__ == "__main__":
    main()
