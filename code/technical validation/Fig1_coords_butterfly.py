'''
Draw the electrode-coordinate butterfly summary for Fig. 1.

Workflow:
1. Read electrode coordinates, lobes, region abbreviations, and hemisphere information from coords/sub-*.tsv.
2. Read each subject's sub-XX_channels.tsv and keep only electrodes with status=good and type=SEEG.
3. Further keep gray-matter electrodes and normalize raw Lobe_Group values to five target lobe categories.
4. Count electrodes by lobe, region, abbreviation, and hemisphere, then sort by anatomical abbreviation and draw a left/right symmetric butterfly bar chart.
5. Save the main figure and five-color legend as separate SVG files for manuscript layout.

Input data:
- coords/sub-*.tsv: electrode coordinates and anatomical labels for each subject.
- sub-XX/ieeg/sub-XX_channels.tsv: channel quality and channel-type information.

Output data:
- derivatives/Figures/Fig_1/coords_butterfly.svg
- derivatives/Figures/Fig_1/coords_butterfly_legend.svg
'''

import glob
import os
from pathlib import Path

from matplotlib import font_manager
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ================= 1. Vector-figure base configuration =================
def mm2inch(mm):
    """Convert millimeters to inches for matplotlib figsize."""
    return mm / 25.4


def choose_available_font(preferred_fonts):
    """Choose the first preferred font installed in the current environment."""
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}

    for font_name in preferred_fonts:
        if font_name in available_fonts:
            return font_name

    return 'DejaVu Sans'


# Main figure size follows the manuscript layout at 55 x 117 mm.
TARGET_WIDTH_MM = 55
TARGET_HEIGHT_MM = 117

FIGURE_FONT = choose_available_font(['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'])

plt.rcParams['font.family'] = [FIGURE_FONT, 'sans-serif']
plt.rcParams['font.size'] = 8
plt.rcParams['svg.fonttype'] = 'none'

# Keep title, region-abbreviation, tick, and legend font sizes separate for figure-specific tuning.
FONT_SIZES = {
    'title': 7,
    'region': 5,
    'tick': 7,
    'legend': 7,
}

# The x-axis shows at least 40; larger real maxima expand automatically to a multiple of 10.
AXIS_MIN_MAX = 40

# One tick per 10 electrodes works well for small manuscript figures.
X_TICK_STEP = 10

# Centralized paths so moving the data root only requires editing this section.
DATA_ROOT = Path('/workspace/TSH sEEG dataset')
COORDS_DIR = DATA_ROOT / 'coords'
FIG_DIR = DATA_ROOT / 'derivatives' / 'Figures' / 'Fig_1'
FIG_NAME = 'coords_butterfly'
LEGEND_NAME = 'coords_butterfly_legend'

# Display order for the five lobes.
LOBE_ORDER = ['Temporal Lobe', 'Frontal Lobe', 'Parietal Lobe', 'Occipital Lobe', 'Insula']

LOBE_LABELS = {
    'Temporal Lobe': 'Temporal',
    'Frontal Lobe': 'Frontal',
    'Parietal Lobe': 'Parietal',
    'Occipital Lobe': 'Occipital',
    'Insula': 'Insula',
}

# Fixed colors for the five lobes keep category semantics consistent between the main plot and legend.
LOBE_COLORS = {
    'Temporal Lobe': '#4E79A7',
    'Frontal Lobe': '#E15759',
    'Parietal Lobe': '#59A14F',
    'Occipital Lobe': '#B07AA1',
    'Insula': '#F28E2B',
}

# Sort weights for anatomical-abbreviation suffixes keep anterior/middle/posterior and superior/inferior entries grouped within a region family.
ANATOMY_RANK = {
    'Ant': 5,
    'dAnt': 5,
    'vAnt': 5,
    'Mid': 4,
    'Post': 3,
    'dPost': 3,
    'vPost': 3,
    'Sup': 5,
    'Inf': 3,
    'lat': 4,
    'mes': 3,
    'BKG': 0,
    'Other': 0,
}


# ================= 2. Data processing helpers =================
def parse_anatomy_info(abbr):
    """Parse an anatomical abbreviation and return the region family plus sort weight."""
    abbr = str(abbr)

    if abbr == 'nan':
        return 'Unknown', 0

    parts = abbr.split('_') if '_' in abbr else [abbr, 'None']

    family, suffix = parts[0], parts[-1]

    rank = ANATOMY_RANK.get(suffix, 4)

    # Compound suffixes can contain keywords such as dAnt or vPost; substring matching preserves direction information.
    for key, val in ANATOMY_RANK.items():
        if key in suffix:
            rank = val
            break

    return family, rank


def get_good_seeg_channels(sub_id):
    """Read the channel-name set with status=good and type=SEEG for one subject."""
    channels_path = DATA_ROOT / f'sub-{sub_id}' / 'ieeg' / f'sub-{sub_id}_channels.tsv'

    if not channels_path.exists():
        print(f'[warning] Missing channels file: {channels_path}')
        return set()

    channels_df = pd.read_csv(channels_path, sep='\t')

    # Normalize status/type case before comparison to tolerate source-file case differences.
    good_mask = (
        channels_df['status'].astype(str).str.lower().eq('good')
        & channels_df['type'].astype(str).str.upper().eq('SEEG')
    )

    good_names = set(channels_df.loc[good_mask, 'name'].astype(str).tolist())
    return good_names


def load_and_prep_data(coords_dir):
    """
    Read all subject coordinate tables and keep gray-matter SEEG electrodes available for Fig. 1.

    Args:
        coords_dir: Directory containing coords/sub-*.tsv files.

    Returns:
        Merged electrode table with a normalized Lobe_Clean column.
    """
    coord_files = sorted(glob.glob(os.path.join(coords_dir, 'sub-*.tsv')))

    kept_subjects = 0
    rows_before = 0
    rows_after_good = 0

    merged_list = []

    for coord_file in coord_files:
        sub_name = Path(coord_file).stem
        sub_id = sub_name.split('-')[-1]

        coord_df = pd.read_csv(coord_file, sep='\t')

        rows_before += len(coord_df)
        good_names = get_good_seeg_channels(sub_id)

        if not good_names:
            print(f'[warning] sub-{sub_id}: no good SEEG channels found, skipped')
            continue

        coord_df = coord_df[coord_df['Channel'].astype(str).isin(good_names)].copy()

        rows_after_good += len(coord_df)

        if len(coord_df) == 0:
            print(f'[warning] sub-{sub_id}: no rows left after good-channel filtering')
            continue

        merged_list.append(coord_df)
        kept_subjects += 1

    if not merged_list:
        return pd.DataFrame()

    df = pd.concat(merged_list, ignore_index=True)

    df = df[df['Tissue Type'].astype(str).str.contains('Gray', case=False, na=False)].copy()

    def clean_lobe(name):
        for lobe in LOBE_ORDER:
            if lobe.split()[0] in str(name):
                return lobe

        return 'Drop'

    df['Lobe_Clean'] = df['Lobe_Group'].apply(clean_lobe)
    df = df[df['Lobe_Clean'].isin(LOBE_ORDER)].copy()

    print(f'Subjects with valid data: {kept_subjects}')
    print(f'Rows before good filter: {rows_before}')
    print(f'Rows after good filter: {rows_after_good}')
    print(f'Rows after gray+lobe filter: {len(df)}')
    return df


def save_solid_color_legend_svg():
    """Save the fixed-color legend for the five lobes as a standalone SVG."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    legend_width_mm = 70
    legend_height_mm = 12

    fig = plt.figure(figsize=(mm2inch(legend_width_mm), mm2inch(legend_height_mm)))

    legend_handles = []
    legend_labels = []
    for lobe in LOBE_ORDER:
        proxy = mpatches.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=LOBE_COLORS[lobe],
            edgecolor='none',
        )
        legend_handles.append(proxy)
        legend_labels.append(LOBE_LABELS[lobe])

    # One row with five columns maps directly to the five lobe categories in the main figure.
    fig.legend(
        handles=legend_handles,
        labels=legend_labels,
        loc='center',
        ncol=5,
        frameon=False,
        fontsize=FONT_SIZES['legend'],
        handlelength=1.5,
        handleheight=0.4,
        handletextpad=0.2,
        columnspacing=0.3,
    )

    legend_svg = FIG_DIR / f'{LEGEND_NAME}.svg'
    fig.savefig(legend_svg, format='svg', dpi=300, bbox_inches='tight', transparent=True)

    plt.close(fig)
    print(f'Legend saved to {legend_svg}')


# ================= 3. Main plotting logic =================
def plot_butterfly_svg(df):
    """Draw and save the five-color butterfly plot."""
    if df.empty:
        print('[warning] No data to plot.')
        return

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    group_cols = ['Lobe_Clean', 'Region', 'Abbreviation', 'Hemisphere']
    counts = df.groupby(group_cols).size().unstack(fill_value=0)

    # Some data may contain only one hemisphere; fill missing columns so plotting logic stays consistent.
    for col in ['Left', 'Right']:
        if col not in counts.columns:
            counts[col] = 0

    counts['Total'] = counts['Left'] + counts['Right']

    # In the butterfly plot, hemispheres extend outward from the center; x-limit uses the maximum single-side count.
    max_side_count = counts[['Left', 'Right']].max().max()

    axis_max = max(AXIS_MIN_MAX, int(np.ceil(max_side_count / X_TICK_STEP) * X_TICK_STEP))

    counts = counts.reset_index()

    counts['Family'], counts['Anatomy_Rank'] = zip(*counts['Abbreviation'].map(parse_anatomy_info))

    # Within each lobe, cluster by region-family total first, then sort by anatomical direction.
    counts['Family_Total'] = counts.groupby(['Lobe_Clean', 'Family'])['Total'].transform('sum')

    plot_data = []

    for lobe in reversed(LOBE_ORDER):
        sub_df = counts[counts['Lobe_Clean'] == lobe].copy()

        if sub_df.empty:
            continue

        sub_df = sub_df.sort_values(by=['Family_Total', 'Anatomy_Rank'], ascending=[True, True])
        lobe_color = LOBE_COLORS[lobe]

        for row in sub_df.itertuples():
            plot_data.append(
                {
                    'Lobe': lobe,
                    'Region': row.Region,
                    'Abbr': str(row.Abbreviation),
                    'Left': row.Left,
                    'Right': row.Right,
                    'Color': lobe_color,
                }
            )

    pdf = pd.DataFrame(plot_data)

    fig_width = mm2inch(TARGET_WIDTH_MM)
    fig_height = mm2inch(TARGET_HEIGHT_MM)

    # constrained_layout reduces clipping of long region abbreviations and tick labels.
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)

    y_pos = np.arange(len(pdf))

    # The center gap holds region abbreviations and scales with the x-axis range.
    gap = axis_max * 0.25

    bar_kws = {'height': 1.0, 'align': 'center', 'edgecolor': 'white', 'linewidth': 0.2}

    ax.barh(y_pos, -pdf['Left'], left=-gap, color=pdf['Color'], **bar_kws)
    ax.barh(y_pos, pdf['Right'], left=gap, color=pdf['Color'], **bar_kws)

    for i, row in pdf.iterrows():
        label = row['Abbr'] if row['Abbr'] and row['Abbr'] != 'nan' else row['Region'][:3]
        display_label = label.replace('_', ' ')
        ax.text(0, i, display_label, ha='center', va='center', fontsize=FONT_SIZES['region'], color='#000000')

    limit = gap + axis_max + 0.3
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-0.5, len(pdf) - 0.5)

    # Left-side tick positions are negative, but labels show positive electrode counts.
    ticks_val = np.arange(0, axis_max + 1, X_TICK_STEP)
    xticks_loc = []
    xticks_lbl = []
    for t in ticks_val:
        xticks_loc.append(-gap - t)
        xticks_lbl.append(str(int(t)))
        xticks_loc.append(gap + t)
        xticks_lbl.append(str(int(t)))

    ax.set_xticks(xticks_loc)
    ax.set_xticklabels(xticks_lbl, fontsize=FONT_SIZES['tick'])

    ax.tick_params(axis='x', length=0, pad=2)

    ax.xaxis.grid(True, color='lightgray', linestyle='--', alpha=0.5, zorder=0, linewidth=0.5)
    ax.set_axisbelow(True)

    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    line_y = -0.6
    ax.plot([-(gap + axis_max), -gap], [line_y, line_y], color='gray', linewidth=0.6, clip_on=False)
    ax.plot([gap, gap + axis_max], [line_y, line_y], color='gray', linewidth=0.6, clip_on=False)

    ax.text(-gap / 2 - axis_max / 2 * 1.2, len(pdf) + 0.2, 'Left Hemisphere', ha='center', fontsize=FONT_SIZES['title'])
    ax.text(gap / 2 + axis_max / 2 * 1.2, len(pdf) + 0.2, 'Right Hemisphere', ha='center', fontsize=FONT_SIZES['title'])

    save_svg = FIG_DIR / f'{FIG_NAME}.svg'
    plt.savefig(save_svg, format='svg', dpi=300, bbox_inches='tight')
    print(f'Figure saved to {save_svg} (Size: {TARGET_WIDTH_MM}x{TARGET_HEIGHT_MM}mm, x-axis max: {axis_max})')

    plt.show()


def main():
    """Read coordinate data, save the legend, and draw the main butterfly plot."""
    full_df = load_and_prep_data(COORDS_DIR)
    save_solid_color_legend_svg()
    plot_butterfly_svg(full_df)


if __name__ == '__main__':
    main()
