'''
Render the four-view electrode-coordinate panel for Fig. 1.

Workflow:
1. Read coords/sub-XX.tsv and sub-XX_channels.tsv for each subject.
2. Keep electrodes with status=good, type=SEEG, and gray-matter localization.
3. Normalize lobe categories from Lobe_Group and assign fixed colors; use region abbreviations to choose medial or lateral views.
4. Convert MNI coordinates into the current kimg_pipe template-brain coordinate system and render LH lateral, LH medial, RH medial, and RH lateral views.
5. Save four single-view PNGs and combine them into one 2x2 overview image.
'''


import glob
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from mayavi import mlab


ROOT = Path(__file__).resolve().parents[2]
# kimg_pipe reads template-brain data from SUBJECTS_DIR.
os.environ['SUBJECTS_DIR'] = str(ROOT / 'code' / 'utils' / 'MNI_template')
os.environ['FREESURFER_HOME'] = ''
# This project uses kimg_pipe from the local virtual environment.
sys.path.append(str(ROOT / '.venv' / 'Lib' / 'site-packages' / 'kimg_pipe'))

from kimg_pipe import kimg_pipe
from kimg_pipe.plotting.ctmr_brain_plot import el_add


# LOBE_ORDER controls both the retained lobe set and the color-mapping order.
LOBE_ORDER = ['Temporal Lobe', 'Frontal Lobe', 'Parietal Lobe', 'Occipital Lobe', 'Insula']
LOBE_COLORS = {
    'Temporal Lobe': '#4E79A7',
    'Frontal Lobe': '#E15759',
    'Parietal Lobe': '#59A14F',
    'Occipital Lobe': '#B07AA1',
    'Insula': '#F28E2B',
}
# These region-abbreviation prefixes are better shown in the template-brain medial view.
MEDIAL_PREFIXES = (
    'HiF', 'Amg', 'PHG', 'Ent', 'Perirhinal',
    'CgG', 'ACC', 'PCC', 'Rsc',
    'OFC', 'GRe', 'MOrG', 'AOrG', 'POrG', 'LOrG',
    'Pcu', 'PcL',
    'Cun', 'LiG',
    'FuG', 'Ins',
    'Callosum',
)
# Lateral prefixes explicitly cover major lateral regions; unmatched electrodes fall back to lateral to keep all usable points.
LATERAL_PREFIXES = (
    'STG', 'MTG', 'ITG', 'tmp',
    'SFG', 'MFG', 'IFG', 'TrIFG', 'OplFG', 'OrlFG', 'PrG',
    'PoG', 'SPL', 'IPL', 'SMG', 'AnG',
    'SOG', 'IOG', 'MOcG',
)
OUTPUT_DIR = ROOT / 'derivatives' / 'Figures' / 'Fig_1'


def clean_lobe(name):
    """Normalize raw Lobe_Group text to a standard lobe name from LOBE_ORDER."""

    for lobe in LOBE_ORDER:
        if lobe.split()[0] in str(name):
            return lobe
    return 'Drop'


def classify_view(abbr):
    """Classify whether an electrode should appear in the medial or lateral view from its region abbreviation."""

    abbr = str(abbr)

    for prefix in MEDIAL_PREFIXES:
        if abbr.startswith(prefix):
            return 'medial'

    for prefix in LATERAL_PREFIXES:
        if abbr.startswith(prefix):
            return 'lateral'

    return 'lateral'


def classify_hemisphere(row):
    """Classify hemisphere from the Hemisphere field or MNI x coordinate."""

    hemisphere = str(row.get('Hemisphere', '')).lower()

    if hemisphere.startswith('left'):
        return 'lh'

    if hemisphere.startswith('right'):
        return 'rh'

    return 'lh' if row['x_MNI'] < 0 else 'rh'


def load_coords():
    """Read and merge gray-matter good SEEG electrodes available for plotting across subjects."""

    dfs = []

    for coord_file in sorted(glob.glob(str(ROOT / 'coords' / 'sub-*.tsv'))):
        sub_id = Path(coord_file).stem.split('-')[-1]

        coord_df = pd.read_csv(coord_file, sep='\t')
        channels_df = pd.read_csv(ROOT / f'sub-{sub_id}' / 'ieeg' / f'sub-{sub_id}_channels.tsv', sep='\t')

        good_channels = channels_df[
            channels_df['status'].astype(str).str.lower().eq('good')
            & channels_df['type'].astype(str).str.upper().eq('SEEG')
        ]['name'].astype(str)

        coord_df = coord_df[coord_df['Channel'].astype(str).isin(good_channels)].copy()
        dfs.append(coord_df)

    df = pd.concat(dfs, ignore_index=True)

    df = df[df['Tissue Type'].astype(str).str.contains('Gray', case=False, na=False)].copy()

    df['Lobe_Clean'] = df['Lobe_Group'].apply(clean_lobe)
    df = df[df['Lobe_Clean'].isin(LOBE_ORDER)].copy()

    df['View_Type'] = df['Abbreviation'].apply(classify_view)
    df['Hem'] = df.apply(classify_hemisphere, axis=1)

    return df


def mni_to_plot_coords(df):
    """Convert table MNI coordinates to the coordinate matrix used by kimg_pipe/mayavi."""

    # The current kimg_pipe template-brain coordinate scale is 1000x larger than table MNI coordinates.
    coords = df[['x_MNI', 'y_MNI', 'z_MNI']].to_numpy(dtype=float) * 1000
    # Small offsets in all three directions make electrode points better follow the current template-brain surface.
    coords[:, 0] += 3
    coords[:, 1] += 15
    coords[:, 2] -= 20

    return coords


def lobe_colors(df):
    """Generate an RGB color array from each electrode's normalized lobe name."""

    weight_map = dict(zip(LOBE_ORDER, np.linspace(0, 1, len(LOBE_ORDER))))

    weights = df['Lobe_Clean'].map(weight_map).to_numpy()
    cmap = ListedColormap([LOBE_COLORS[lobe] for lobe in LOBE_ORDER])

    return cmap(weights)[:, :3]


def add_colored_electrodes(coords, colors):
    """Add electrode points to the current mayavi scene grouped by color."""

    # Batching el_add by color keeps point size and lighting parameters consistent within each lobe.
    for individual_color in np.unique(colors, axis=0):
        indices = np.where((colors == individual_color).all(axis=1))[0]

        el_add(
            coords[indices],
            color=tuple(individual_color),
            msize=4,
            specular=0,
        )


def render_single_view(df, elecmatrix, elec_colors, hemisphere, view_type):
    """Render one hemisphere/view combination and return the screenshot array."""

    patient = kimg_pipe.freeCoG(subj='cvs_avg35_inMNI152_copy', hem=hemisphere)

    pial = patient.roi(
        f'{hemisphere}_pial',
        opacity=0.3,
        representation='surface',
        color=(0.7, 0.7, 0.7),
        gaussian=False,
    )

    # The four views use different azimuths so lateral/medial surfaces face the viewer.
    azimuth = {
        ('lh', 'lateral'): 180,
        ('lh', 'medial'): 0,
        ('rh', 'medial'): 180,
        ('rh', 'lateral'): 0,
    }[(hemisphere, view_type)]

    mask = (df['Hem'].to_numpy() == hemisphere) & (df['View_Type'].to_numpy() == view_type)

    coords_vis = elecmatrix[mask]
    colors_vis = elec_colors[mask]

    mlab.clf()

    _, _, mlab_obj, _, fh = patient.plot_brain(
        rois=[pial],
        showfig=False,
        screenshot=False,
        helper_call=True,
        azimuth=azimuth,
        elevation=90,
    )

    add_colored_electrodes(coords_vis, colors_vis)

    # Reset the view after adding electrodes so the screenshot still uses the target lateral/medial direction.
    mlab_obj.view(azimuth, elevation=90)

    img = mlab_obj.screenshot(antialiased=True)

    mlab.close(fh)

    return img


# Read and clean electrode tables from all subjects.
df = load_coords()

elecmatrix = mni_to_plot_coords(df)
elec_colors = lobe_colors(df)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# View order matches the reading order in the final 2x2 overview.
views = [
    ('lh', 'lateral', 'LH lateral'),
    ('lh', 'medial', 'LH medial'),
    ('rh', 'medial', 'RH medial'),
    ('rh', 'lateral', 'RH lateral'),
]

rendered = []

for hemisphere, view_type, title in views:
    img = render_single_view(df, elecmatrix, elec_colors, hemisphere, view_type)

    rendered.append((img, title))

    plt.imsave(OUTPUT_DIR / f'coords_{hemisphere}_{view_type}.png', img)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, (img, title) in zip(axes.flat, rendered):
    ax.imshow(img)
    ax.set_title(title)
    ax.axis('off')

fig.tight_layout()

# Tight bounds with small padding reduce whitespace while preserving title margins.
fig.savefig(OUTPUT_DIR / 'coords_four_views.png', dpi=300, bbox_inches='tight', pad_inches=0.05)

plt.close(fig)
