'''
Organize raw sEEG EDF recordings and electrode-localization tables into a BIDS iEEG dataset.

Workflow:
1. Collect raw EDF files, coords/sub-XX.tsv files, and MRI/CT paths per subject under the dataset root.
2. Read sampling frequency and recording duration from each EDF header and write sub-XX_task-TSH_ieeg.json.
3. Extract subject-native SCS and MNI152 coordinates from the coordinate table, then write electrodes.tsv
   and coordsystem.json files.
4. Cross-match EDF channels against the coordinate table, record localization and tissue type, and use them
   to generate status and status_description in BIDS channels.tsv.

Input data:
- sub-XX/ieeg/sub-XX_task-TSH_ieeg.edf: raw intracranial EEG continuous recording.
- coords/sub-XX.tsv: SCS and MNI coordinates for each contact, plus Tissue Type.
- sub-XX/anat/*T1w.nii* and sub-XX/anat/*CT.nii*: structural image paths referenced by coordinate-system metadata.

Output data:
- sub-XX/ieeg/sub-XX_task-TSH_ieeg.json
- sub-XX/ieeg/sub-XX_space-Other_electrodes.tsv
- sub-XX/ieeg/sub-XX_space-Other_coordsystem.json
- sub-XX/ieeg/sub-XX_space-MNI152_electrodes.tsv
- sub-XX/ieeg/sub-XX_space-MNI152_coordsystem.json
- sub-XX/ieeg/sub-XX_channels.tsv
'''

import json
from glob import glob
from os import path
from typing import Optional

import numpy as np
import pandas as pd

from edf_channels import edf_to_channels_df
from mne.io import read_raw_edf
from mne_bids import BIDSPath

# Coordinate-table columns used for the two spaces.
COL_NAMES_SCS = ["Channel", "x_SCS", "y_SCS", "z_SCS"]
COL_NAMES_MNI = ["Channel", "x_MNI", "y_MNI", "z_MNI"]

# Exposed electrode surface area written to BIDS electrodes.tsv, in mm^2.
ELEC_SURF_AREA = np.pi*0.8*2.0

# iEEG JSON sidecar template; sampling frequency and duration are filled from each EDF header.
IEEG_SIDECAR = {
    "TaskName": "TSH",
    "TaskDescription": "Passive listening to a around 80 minute audio stimulus.",
    "Instructions": "Listen to the story",
    "InstitutionName": "Zhejiang University",
    "InstitutionalDepartmentName": "The First Affiliated Hospital, Zhejiang University School of Medicine",
    "InstitutionAddress": "No. 79, Qingchun Road, Hangzhou, Zhejiang Province",
    "Manufacturer": "Natus",
    "ManufacturersModelName": "Quantum SEEG",
    "ElectrodeManufacturer": "Sinovation",
    "PowerLineFrequency": 50,
    "RecordingType": "continuous",
    "SoftwareFilters": "n/a",
    "SamplingFrequency": 0,
    "RecordingDuration": 0,
}


def get_paths(root_dir: Optional[str] = None):
    """
    Collect raw input file paths and return the dataset root used as the BIDS root.

    Args:
        root_dir: Dataset root directory; if omitted, use two levels above the current working directory.

    Returns:
        edf_paths, mri_paths, ct_paths, coord_paths, and root. Lists are sorted and depend on the same
        subject order for pairing.
    """
    root = root_dir or path.abspath(path.join("..", ".."))
    coord_paths = sorted(glob(path.join(root, "coords", "sub-*.tsv")))
    edf_paths = sorted(glob(path.join(root, "sub-*", "ieeg", "sub-*_task-TSH_ieeg.edf")))
    mri_paths = sorted(glob(path.join(root, "sub-*", "anat", "*T1w.nii*")))
    ct_paths = sorted(glob(path.join(root, "sub-*", "anat", "*CT.nii*")))
    return edf_paths, mri_paths, ct_paths, coord_paths, root


def write_json(dest_path, payload):
    """Write a dictionary to disk as indented JSON."""
    with open(dest_path, "w") as f:
        json.dump(payload, f, indent=2)


def build_ieeg_sidecar(edf_src):
    """Read one subject's EDF header and build an iEEG sidecar dictionary."""
    ieeg_sidecar = IEEG_SIDECAR.copy()
    # Read only metadata here to avoid loading EDF signal data into memory.
    raw = read_raw_edf(edf_src, verbose=False)
    ieeg_sidecar["SamplingFrequency"] = raw.info["sfreq"]
    ieeg_sidecar["RecordingDuration"] = raw.times[-1].item()
    del raw
    return ieeg_sidecar


def build_electrodes_df(elec_src, columns, rename_map):
    """
    Extract one coordinate space from a coordinate TSV and build a BIDS electrodes table.

    Args:
        elec_src: Path to coords/sub-XX.tsv.
        columns: Columns to keep for the current space.
        rename_map: Mapping from source column names to BIDS name/x/y/z columns.

    Returns:
        DataFrame ready to write as electrodes.tsv.
    """
    elec_df = pd.read_csv(elec_src, sep="\t", index_col=False, header=0, usecols=columns)
    elec_df.insert(4, "size", ELEC_SURF_AREA)
    elec_df.rename(columns=rename_map, inplace=True)
    return elec_df


def write_space_files(base_path, space, elec_df, coordsystem, check=False):
    """
    Write electrodes.tsv and coordsystem.json for one coordinate space.

    Args:
        base_path: BIDSPath containing only base entities such as subject and root.
        space: BIDS space entity, such as Other or MNI152.
        elec_df: Electrode coordinate table for the current space.
        coordsystem: Coordinate-system metadata for the current space.
        check: Whether to enable strict mne-bids validation.
    """
    elec_dest = base_path.copy().update(
        task=None,
        space=space,
        suffix="electrodes",
        extension=".tsv",
        datatype="ieeg",
        check=check,
    )
    elec_dest.mkdir()
    elec_df.to_csv(elec_dest, sep="\t", index=False)

    coords_dest = base_path.copy().update(
        task=None,
        space=space,
        suffix="coordsystem",
        extension=".json",
        datatype="ieeg",
        check=check,
    )
    write_json(coords_dest.fpath, coordsystem)


def build_channels_df(edf_src, coord_src):
    """
    Cross-match EDF channels with the localization table and build BIDS channels.tsv.

    Args:
        edf_src: Raw EDF path.
        coord_src: Current subject coords/sub-XX.tsv path.

    Returns:
        Channel DataFrame containing status and status_description.
    """
    channels_df = edf_to_channels_df(edf_src)
    elec_df = pd.read_csv(coord_src, sep="\t", index_col=False, header=0)

    localized_elecs = elec_df["Channel"].to_numpy()
    edf_channels = channels_df["name"].to_numpy()
    channels_df["localized"] = np.isin(edf_channels, localized_elecs)

    tissue_map = dict(zip(elec_df["Channel"], elec_df["Tissue Type"]))
    channels_df["tissues_segment"] = channels_df["name"].map(tissue_map).fillna("n/a")
    # Non-SEEG channels are triggers, auxiliaries, or other recording channels; keep quality status by channel type.
    channels_df.loc[channels_df["type"] != "SEEG", "localized"] = True

    valid_tissues = ["Gray Matter", "White Matter"]
    condition_good = (
        (channels_df["localized"] == True)
        & (channels_df["tissues_segment"].isin(valid_tissues))
    )
    channels_df["status"] = np.where(condition_good, "good", "bad")

    channels_df["status_description"] = np.where(
        ~channels_df["localized"],
        "no localization",
        channels_df["tissues_segment"],
    )

    channels_df.drop(columns="localized", inplace=True)
    channels_df.drop(columns="tissues_segment", inplace=True)
    channels_df.replace("", None, inplace=True)
    channels_df.fillna("n/a", inplace=True)
    return channels_df


def process_subject(sub_id, edf_paths, coord_paths, bids_root):
    """
    Generate all BIDS iEEG sidecars for one subject.

    Args:
        sub_id: Zero-based subject index, converted to BIDS subject labels such as sub-01 and sub-02.
        edf_paths: Sorted EDF path list.
        coord_paths: Sorted coordinate-table path list.
        bids_root: BIDS root where sidecars are written.

    Side Effects:
        Writes the iEEG JSON, two electrodes/coordsystem file pairs, and channels.tsv.
    """
    subject = f"{sub_id + 1:02d}"
    base_path = BIDSPath(subject=subject, root=bids_root)
    edf_src = edf_paths[sub_id]
    coord_src = coord_paths[sub_id]

    ieeg_sidecar = build_ieeg_sidecar(edf_src)
    edf_dest = base_path.copy().update(datatype="ieeg", suffix="ieeg", extension=".edf", task="TSH")
    edf_dest.mkdir()
    json_dest = edf_dest.copy().update(extension=".json")
    write_json(json_dest.fpath, ieeg_sidecar)

    scs_df = build_electrodes_df(
        coord_src,
        COL_NAMES_SCS,
        {"Channel": "name", "x_SCS": "x", "y_SCS": "y", "z_SCS": "z"},
    )
    # Native-space coordinates are registered to the current subject's T1w and CT.
    scs_coordsystem = {
        "intended_for_list": [
            f"bids::sub-{subject}/anat/sub-{subject}_T1w.nii.gz",
            f"bids::sub-{subject}/anat/sub-{subject}_CT.nii.gz",
        ],
        "iEEGCoordinateSystem": "Other",
        "iEEGCoordinateSystemDescription": "subject native space",
        "iEEGCoordinateUnits": "n/a",
    }
    write_space_files(base_path, "Other", scs_df, scs_coordsystem, check=False)

    mni_df = build_electrodes_df(
        coord_src,
        COL_NAMES_MNI,
        {"Channel": "name", "x_MNI": "x", "y_MNI": "y", "z_MNI": "z"},
    )
    # MNI coordinate values are in millimeters, e.g. -20.784 means -20.784 mm.
    mni_coordsystem = {
        "iEEGCoordinateSystem": "MNI152Lin",
        "iEEGCoordinateUnits": "mm",
    }
    write_space_files(base_path, "MNI152", mni_df, mni_coordsystem, check=False)

    channels_df = build_channels_df(edf_src, coord_src)
    channels_dest = base_path.copy().update(suffix="channels", extension=".tsv", datatype="ieeg")
    channels_df.to_csv(channels_dest, sep="\t", index=False)


def run_all(root_dir: Optional[str] = None):
    """Discover all subjects and generate BIDS sidecars one by one."""
    edf_paths, mri_paths, ct_paths, coord_paths, bids_root = get_paths(root_dir)
    n_subjects = len(coord_paths)
    for sub_id in range(n_subjects):
        process_subject(sub_id, edf_paths, coord_paths, bids_root)


if __name__ == "__main__":
    run_all()
