'''
Preprocess the TSH sEEG BIDS data and generate bipolar-reference derivative FIF files.

Workflow:
1. Select subjects from DEFAULT_SUBJECTS; "all" discovers all task-TSH EDF files under the BIDS root.
2. For each subject, read the raw iEEG EDF and sidecars, keep only SEEG channels, and exclude channels marked bad in BIDS.
3. Read the MNI152 electrodes/coordsystem sidecars and attach MNI coordinates to each monopolar contact in Raw.
4. Detect transient spikes in each SEEG channel with median/IQR thresholds and repair flagged samples with PCHIP interpolation.
5. Resample data to TARGET_SFREQ, then create bipolar references from adjacent contacts with consecutive numbers on the same shaft
   (deep minus shallow); each bipolar channel coordinate is the midpoint of the two endpoint contacts.
6. Apply notch filtering at line_freq and its harmonics, then save the br+broadband derivative FIF.
7. Extract configured frequency bands; currently only highgamma is enabled: 70-200 Hz IIR bandpass, Hilbert envelope,
   100 Hz resampling, and br+highgamma derivative FIF output.

Input data:
- sub-XX/ieeg/sub-XX_task-TSH_ieeg.edf
- sub-XX/ieeg/sub-XX_channels.tsv
- sub-XX/ieeg/sub-XX_space-MNI152_electrodes.tsv
- sub-XX/ieeg/sub-XX_space-MNI152_coordsystem.json

Output data:
- derivatives/sEEGprep/sub-XX/ieeg/*_desc-br+broadband_ieeg.fif
- derivatives/sEEGprep/sub-XX/ieeg/*_desc-br+highgamma_ieeg.fif
'''

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mne
import numpy as np
from mne_bids import BIDSPath, read_raw_bids
from mne_bids.dig import _read_dig_bids
from mne_bids.path import _find_matching_sidecar
from scipy import interpolate, stats
from scipy.ndimage import binary_dilation
from tqdm import tqdm


# ----------------------------
# Fixed configuration.
# ----------------------------
DEFAULT_BIDS_ROOT = Path("/workspace/TSH sEEG dataset")
DEFAULT_DERIV_ROOT = Path("/workspace/TSH sEEG dataset/derivatives/sEEGprep")
DEFAULT_TASK = "TSH"
DEFAULT_SUBJECTS = "all"  # Supports "all" or comma-separated IDs such as "01,02,03".

# Despiking parameters: thresholds use median/IQR, and dilation covers spike shoulders.
DESPIKE_IQR_MULT = 4
DESPIKE_DIL_LEN_SEC = 0.10

# All subjects are normalized to 512 Hz before bipolar rereferencing and notch filtering.
TARGET_SFREQ = 512
NOTCH_WIDTHS = 2
NOTCH_HARMONICS = (1, 2, 3, 4)

# Current downstream analyses only use the high-gamma envelope.
BANDS: Dict[str, Tuple[float, float]] = {
    "highgamma": (70, 200),
}
IIR_PARAMS = dict(order=4, ftype="butter")


# ----------------------------
# Despiking helpers.
# ----------------------------
def find_spike_events(data_1d: np.ndarray, fs: float, iqr_mult: float, dil_len: float) -> np.ndarray:
    """
    Detect likely spike samples in one channel with a robust IQR threshold.

    Args:
        data_1d: Single-channel time series with shape (n_samples,).
        fs: Sampling frequency in Hz.
        iqr_mult: Mark samples as spikes when their distance from the median exceeds this many IQRs.
        dil_len: Spike-mask dilation window length in seconds.

    Returns:
        Boolean mask with the same length as data_1d; True marks samples to repair by interpolation.
    """
    # Median/IQR is robust to a few large spikes and prevents spikes from inflating mean/std estimates.
    med = np.median(data_1d)
    iqr = stats.iqr(data_1d)

    if iqr == 0:
        return np.zeros(data_1d.shape, dtype=bool)

    spike_mask = np.abs(data_1d - med) > (iqr * iqr_mult)

    # Spikes often affect adjacent rising/falling samples, so dilation repairs the spike shoulders too.
    if dil_len > 0:
        n_samples = int(dil_len * fs)
        if n_samples > 0:
            structure = np.ones(n_samples, dtype=bool)
            spike_mask = binary_dilation(spike_mask, structure=structure)

    return spike_mask


def interpolate_spikes(data_1d: np.ndarray, spike_mask: np.ndarray) -> np.ndarray:
    """
    Repair flagged spike samples with PCHIP interpolation.

    Args:
        data_1d: Single-channel time series modified in place.
        spike_mask: Boolean mask returned by find_spike_events.

    Returns:
        The same array object after repair.

    Constraint:
        Only repair spike positions bracketed by valid samples to avoid boundary extrapolation.
    """
    if not np.any(spike_mask):
        return data_1d

    x_good = np.flatnonzero(~spike_mask)
    x_bad = np.flatnonzero(spike_mask)

    if len(x_good) < 2:
        return data_1d

    # PCHIP interpolates only within the valid-sample span; boundary spikes keep their original values.
    if x_bad[0] < x_good[0] or x_bad[-1] > x_good[-1]:
        valid_mask = (x_bad > x_good[0]) & (x_bad < x_good[-1])
        x_bad_safe = x_bad[valid_mask]
    else:
        x_bad_safe = x_bad

    if len(x_bad_safe) == 0:
        return data_1d

    try:
        # Shape-preserving PCHIP overshoots less around spike gaps than a standard cubic spline.
        y_good = data_1d[~spike_mask]
        xnew = interpolate.pchip_interpolate(x_good, y_good, x_bad_safe)
        data_1d[x_bad_safe] = xnew
    except Exception:
        # Keep the original channel data if interpolation fails so the subject pipeline can continue.
        pass

    return data_1d


def despike(raw: mne.io.BaseRaw, iqr_mult: float, dil_len: float, verbose: bool = True) -> mne.io.BaseRaw:
    """
    Despike all SEEG channels in a Raw object in place.

    Args:
        raw: MNE Raw object.
        iqr_mult: IQR multiplier for spike thresholding.
        dil_len: Spike-mask dilation window length in seconds.
        verbose: Whether to show the progress bar and summary.

    Returns:
        The same Raw object with spike samples repaired in SEEG channels.
    """
    if not raw.preload:
        raw.load_data()

    picks = mne.pick_types(raw.info, seeg=True, exclude=[])
    fs = float(raw.info["sfreq"])

    total_fixed = 0
    iterator = tqdm(picks, desc="Despiking") if verbose else picks

    for ch_idx in iterator:
        # raw._data[ch_idx] is a backing data view, so interpolation writes directly into Raw.
        channel_data = raw._data[ch_idx]
        mask = find_spike_events(channel_data, fs, iqr_mult, dil_len)
        n_fixed = int(np.sum(mask))

        if n_fixed > 0:
            total_fixed += n_fixed
            interpolate_spikes(channel_data, mask)

    if verbose:
        print(f"Despike finished. Total repaired samples: {total_fixed}")

    return raw


# ----------------------------
# Bipolar rereferencing helpers.
# ----------------------------
def parse_seeg_channel(name: str) -> Tuple[Optional[str], Optional[int]]:
    """
    Split an SEEG channel name into the shaft prefix and trailing contact number.

    Examples:
        A1 -> ("A", 1)
        T2b-Ha1 -> ("T2b-Ha", 1)
    """
    # A non-greedy prefix plus trailing digits ensures T2b-Ha1 parses as T2b-Ha + 1.
    match = re.search(r"^(.*?)(\d+)$", name)
    if not match:
        return None, None

    prefix = match.group(1)
    number = int(match.group(2))
    return prefix, number


def get_contiguous_groups(raw: mne.io.BaseRaw, picks: Sequence[int]) -> List[List[Dict[str, object]]]:
    """
    Group contacts by consecutive numbers within the same prefix.

    Gaps split the electrode chain. For example, A1,A2,A3,A5,A6 becomes
    [A1,A2,A3] and [A5,A6].

    Returns:
        A list of contiguous contact chains used later for adjacent-contact bipolar pairing.
    """
    groups: List[List[Dict[str, object]]] = []
    current: List[Dict[str, object]] = []

    # Channel order is usually shaft/number sorted; a single pass preserves the original pairing order.
    for ch_idx in picks:
        ch_name = raw.ch_names[ch_idx]
        prefix, number = parse_seeg_channel(ch_name)

        if prefix is None:
            if current:
                groups.append(current)
                current = []
            continue

        item = {"idx": ch_idx, "prefix": prefix, "num": number, "name": ch_name}

        if not current:
            current.append(item)
            continue

        prev = current[-1]
        if prefix == prev["prefix"] and number == prev["num"] + 1:
            current.append(item)
        else:
            groups.append(current)
            current = [item]

    if current:
        groups.append(current)

    return groups


def bipolar_reference_with_coords(raw: mne.io.BaseRaw, verbose: bool = True) -> mne.io.BaseRaw:
    """
    Apply bipolar rereferencing and set each bipolar channel coordinate to the endpoint midpoint.

    Pairing rule:
        Consecutive contacts on the same shaft are subtracted in order, such as A1-A2 and A2-A3.

    Returns:
        A new Raw object containing only bipolar channels.
    """
    raw_bip = raw.copy().load_data()
    picks = mne.pick_types(raw_bip.info, seeg=True, exclude="bads")
    groups = get_contiguous_groups(raw_bip, picks)

    if verbose:
        print(f"Found {len(groups)} contiguous electrode groups for bipolar pairing.")

    anode: List[str] = []
    cathode: List[str] = []
    new_names: List[str] = []
    midpoint_map: Dict[str, np.ndarray] = {}

    for group in groups:
        if len(group) < 2:
            continue

        for i in range(len(group) - 1):
            deep = group[i]
            shallow = group[i + 1]

            bip_name = f"{deep['name']}-{shallow['name']}"
            anode.append(str(deep["name"]))
            cathode.append(str(shallow["name"]))
            new_names.append(bip_name)

            loc_deep = raw_bip.info["chs"][int(deep["idx"])] ["loc"][:3]
            loc_shallow = raw_bip.info["chs"][int(shallow["idx"])] ["loc"][:3]

            # The virtual bipolar contact is localized at the geometric midpoint of the two monopolar endpoints.
            if not np.isnan(loc_deep).any() and not np.isnan(loc_shallow).any():
                midpoint_map[bip_name] = (loc_deep + loc_shallow) / 2
            else:
                midpoint_map[bip_name] = np.array([np.nan, np.nan, np.nan])

    if not new_names:
        raise RuntimeError("No valid bipolar pairs found. Please check channel naming and bad channel status.")

    raw_bip = mne.set_bipolar_reference(
        raw_bip,
        anode=anode,
        cathode=cathode,
        ch_name=new_names,
        drop_refs=False,
        verbose=False,
    )

    raw_bip.pick(new_names)

    # MNE handles signal subtraction; coordinates are written back using this project's midpoint convention.
    for ch_idx, ch_name in enumerate(raw_bip.ch_names):
        raw_bip.info["chs"][ch_idx]["loc"][:3] = midpoint_map[ch_name]

    if verbose:
        print(f"Bipolar rereference completed. Generated {len(new_names)} channels.")

    return raw_bip


# ----------------------------
# I/O and pipeline helpers.
# ----------------------------
def attach_mni_coordinates(raw: mne.io.BaseRaw, ieeg_bids_path: BIDSPath) -> None:
    """
    Read MNI152 coordinates from BIDS electrodes/coordsystem sidecars and attach them to Raw.

    Args:
        raw: Loaded Raw object for one subject.
        ieeg_bids_path: BIDSPath pointing to the raw EDF.

    Side Effects:
        Updates loc[:3] coordinates for each SEEG channel in raw.info.
    """
    mni_path = ieeg_bids_path.copy().update(space="MNI152")

    electrodes_fname = _find_matching_sidecar(
        mni_path,
        suffix="electrodes",
        extension=".tsv",
    )
    coordsystem_fname = _find_matching_sidecar(
        mni_path,
        suffix="coordsystem",
        extension=".json",
    )

    _read_dig_bids(
        electrodes_fname,
        coordsystem_fname,
        raw=raw,
        datatype=ieeg_bids_path.datatype,
    )

    # _read_dig_bids() may only warn on coordinate-system/unit problems, so verify coordinates were attached.
    seeg_picks = mne.pick_types(raw.info, seeg=True, exclude=[])
    valid_coord_mask = [
        np.isfinite(raw.info["chs"][ch_idx]["loc"][:3]).all()
        for ch_idx in seeg_picks
    ]

    if not any(valid_coord_mask):
        raise RuntimeError(
            "No valid SEEG coordinates were attached. "
            f"Please check {coordsystem_fname} and {electrodes_fname}."
        )

    # Bipolar channels depend on endpoint coordinates for midpoints, so completeness affects localization analyses.
    if not all(valid_coord_mask):
        missing_names = [
            raw.ch_names[ch_idx]
            for ch_idx, has_coord in zip(seeg_picks, valid_coord_mask)
            if not has_coord
        ]
        raise RuntimeError(
            "Some SEEG channels are missing coordinates after attaching montage: "
            f"{missing_names[:20]}"
        )


def process_subject(subject: str, bids_root: Path, deriv_root: Path, task: str) -> None:
    """
    Run bipolar rereferencing and high-gamma preprocessing for one subject.

    Args:
        subject: Two-digit BIDS subject ID.
        bids_root: Root directory of the raw BIDS data.
        deriv_root: Root directory for derivative FIF outputs.
        task: BIDS task label.

    Side Effects:
        Writes br+broadband and br+highgamma FIF files.
    """
    print(f"\n=== Processing sub-{subject} ===")

    ieeg_path = BIDSPath(
        subject=subject,
        task=task,
        root=bids_root,
        datatype="ieeg",
        suffix="ieeg",
        extension=".edf",
        check=False,
    )

    if not ieeg_path.fpath.exists():
        raise FileNotFoundError(f"Input EDF not found: {ieeg_path.fpath}")

    # Read the EDF and its BIDS sidecars, then keep analyzable SEEG channels.
    raw = read_raw_bids(ieeg_path, verbose="ERROR")
    raw.pick("seeg", exclude="bads")

    attach_mni_coordinates(raw, ieeg_path)

    raw = despike(raw, iqr_mult=DESPIKE_IQR_MULT, dil_len=DESPIKE_DIL_LEN_SEC, verbose=True)

    if float(raw.info["sfreq"]) != float(TARGET_SFREQ):
        print(f"Resampling from {raw.info['sfreq']} Hz to {TARGET_SFREQ} Hz")
        raw = raw.resample(sfreq=TARGET_SFREQ)

    br_raw = bipolar_reference_with_coords(raw, verbose=True)

    # Prefer the BIDS-recorded line frequency; default to this dataset's common 50 Hz value.
    line_freq = br_raw.info.get("line_freq")
    if line_freq is None:
        line_freq = 50

    notch_freqs = [line_freq * m for m in NOTCH_HARMONICS]
    # Keep only frequencies below Nyquist so notch frequencies are representable at the current sampling rate.
    notch_freqs = [f for f in notch_freqs if f < br_raw.info["sfreq"] / 2]

    if notch_freqs:
        br_raw.notch_filter(freqs=notch_freqs, notch_widths=NOTCH_WIDTHS, n_jobs=1, verbose="ERROR")

    outpath_broadband = ieeg_path.copy().update(
            root=deriv_root,
            datatype="ieeg",
            description=f"br+broadband",
            suffix="ieeg",
            extension=".fif",
            check=False,
        )
    Path(outpath_broadband.fpath).parent.mkdir(parents=True, exist_ok=True)
    br_raw.save(outpath_broadband, overwrite=True, verbose="ERROR")
    print(f"Saved: {outpath_broadband.fpath}")

    # Each band starts from the same broadband bipolar data to avoid stacking filters across bands.
    for band, (fmin, fmax) in BANDS.items():
        print(f"Running band: {band} ({fmin}-{fmax} Hz)")
        band_raw = br_raw.copy()
        band_raw = band_raw.filter(
            fmin,
            fmax,
            picks="data",
            method="iir",
            iir_params=IIR_PARAMS,
            verbose="ERROR",
        )

        # Downstream high-gamma analyses use the amplitude envelope; resampling after Hilbert reduces file size.
        if band == "highgamma":
            band_raw = band_raw.apply_hilbert(envelope=True)
            band_raw = band_raw.resample(sfreq=100, verbose="ERROR")

        outpath = ieeg_path.copy().update(
            root=deriv_root,
            datatype="ieeg",
            description=f"br+{band}",
            suffix="ieeg",
            extension=".fif",
            check=False,
        )

        Path(outpath.fpath).parent.mkdir(parents=True, exist_ok=True)
        band_raw.save(outpath, overwrite=True, verbose="ERROR")
        print(f"Saved: {outpath.fpath}")


if __name__ == "__main__":
    bids_root = DEFAULT_BIDS_ROOT
    deriv_root = DEFAULT_DERIV_ROOT
    task = DEFAULT_TASK
    subjects_config = DEFAULT_SUBJECTS

    if subjects_config.strip().lower() == "all":
        # A BIDSPath without subject acts as a template; match() returns all EDF files for the task.
        template = BIDSPath(
            root=bids_root,
            datatype="ieeg",
            task=task,
            suffix="ieeg",
            extension=".edf",
            check=False,
        )
        matched_paths = template.match()
        subjects = sorted({bp.subject for bp in matched_paths if bp.subject is not None})
        if not subjects:
            raise RuntimeError("No subjects found under BIDS root.")
    else:
        parts = [p.strip() for p in subjects_config.split(",") if p.strip()]
        subjects = []
        for part in parts:
            if not part.isdigit():
                raise ValueError(f"Invalid subject id: {part}")
            subjects.append(part.zfill(2))
        subjects = sorted(set(subjects))

    print(f"Subjects to process: {subjects}")
    for subject in subjects:
        process_subject(subject=subject, bids_root=bids_root, deriv_root=deriv_root, task=task)
    print("\nAll requested subjects completed.")
