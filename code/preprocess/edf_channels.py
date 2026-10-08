"""
Build BIDS `*_channels.tsv` sidecar files from raw EDF recordings.

https://bids-specification.readthedocs.io/en/stable/modality-specific-files/intracranial-electroencephalography.html#channels-description-_channelstsv

================================ Module purpose ================================
This is a small *utility module* used by the sEEG preprocessing pipeline. Its job
is to look at a raw EDF file (the European Data Format file produced by the
clinical recording system) and produce the per-channel metadata table that the
BIDS standard requires next to every intracranial-EEG recording, i.e. the
`sub-XX_task-TSH_channels.tsv` sidecar.

To do that it needs two pieces of information about every channel:
  - the channel *name*  (e.g. "EEG A1", "EKG", "DC01", ...)
  - the channel *type*  (SEEG / ECG / MISC, in BIDS vocabulary)
  - plus units, filter cutoffs and sampling frequency.

The raw channel names and most of the metadata live in the fixed-size EDF
*header*, which this module parses by hand (byte by byte) because the layout of
that header is rigidly specified by the EDF standard.

--------------------------------- What it provides ---------------------------------
Low-level header readers (used internally):
  - read(f, n_bytes, cast)            : read one fixed-width ASCII field and cast it.
  - read_list(f, n_bytes, n_times)    : read a row of `n_times` fixed-width fields.
  - read_edf_header(filename)         : parse the whole EDF header into a dict.

Channel-level helpers:
  - infer_channel_type(names)         : map each channel name to a BIDS type.
  - clean_channel_name(edf_path)      : get the (MNE-cleaned) channel names.

Top-level entry point:
  - edf_to_channels_df(edf_path)      : assemble the final channels DataFrame.

------------------------------- Who calls this & how -------------------------------
This module is imported by other preprocessing scripts that convert the dataset
into BIDS layout. It is also runnable as a standalone script: the
`if __name__ == "__main__"` block at the bottom loops over every subject
(sub-01 .. sub-18), builds the channels table, and writes it next to the EDF as a
tab-separated `*_channels.tsv` file.

Typical call flow:
  1. Resolve the EDF path for a subject (via mne_bids.BIDSPath).
  2. edf_to_channels_df(edf_path)
       -> read_edf_header()      reads units / sampling info from the EDF header.
       -> clean_channel_name()   reads the cleaned channel names through MNE.
       -> infer_channel_type()   classifies each name into a BIDS channel type.
       returns a pandas DataFrame with one row per channel.
  3. Write that DataFrame to disk as the `*_channels.tsv` BIDS sidecar.

Key inputs / outputs:
  - Input : path to a raw `.edf` recording.
  - Output: a pandas.DataFrame (and, in script mode, a `.tsv` file) with columns
            name, type, units, low_cutoff, high_cutoff, sampling_frequency.
=================================================================================
"""

import pandas as pd
from mne_bids import BIDSPath


def read(f, n_bytes, cast=str):
    """
    Read exactly one fixed-width ASCII field from an open EDF file.

    The EDF header is a sequence of fixed-size text fields (e.g. the version is
    always 8 bytes, the patient id is always 80 bytes). This helper reads one
    such field and turns it into a usable Python value.

    Args:
        f       : an open binary file object positioned at the start of the field.
        n_bytes : the exact width of the field in bytes (defined by the EDF spec).
        cast    : the type to convert the cleaned text into (str / int / float).

    Returns:
        The field value, converted by `cast`.
    """
    # Read exactly `n_bytes` raw bytes from the current file position.
    # `.strip()` removes the trailing/leading spaces EDF uses to pad short values
    #   to the fixed field width; `.decode()` turns the raw bytes into ASCII text;
    #   `cast(...)` converts that text to the requested Python type (str/int/float).
    return cast(f.read(n_bytes).strip().decode())


def read_list(f, n_bytes, n_times, cast=str):
    """
    Read a whole row of `n_times` identical fixed-width fields back to back.

    In the EDF header the per-channel information is stored as contiguous runs:
    first all channel labels, then all transducer types, and so on. Each run is
    `n_times` fields (one per channel) of width `n_bytes`. This helper reads one
    such run in order.

    Args:
        f       : open binary file object positioned at the start of the run.
        n_bytes : width in bytes of each individual field in the run.
        n_times : how many fields to read (here: the number of channels).
        cast    : type to convert each field into.

    Returns:
        A list of length `n_times` with the converted field values.
    """
    # Call read() once per channel; the file pointer advances automatically after
    #   every read, so consecutive calls walk straight through the contiguous run.
    return [read(f, n_bytes, cast) for _ in range(n_times)]


def read_edf_header(filename: str):
    """
    Parse the fixed-layout header of an EDF file into a dictionary.

    The EDF header has two parts with an exactly defined byte layout:
      - A 256-byte global section describing the whole recording (version,
        patient/recording ids, start date/time, record count, etc.).
      - A per-channel section that is `nChans * 256` bytes long, holding one
        value per channel for labels, transducers, units, ranges, filters, etc.

    Because the layout is rigid, we can read it field by field with the `read`
    / `read_list` helpers above, asserting along the way that the file pointer
    lands exactly where the EDF spec says it should.

    Args:
        filename : path to the `.edf` file to read.

    Returns:
        A dict with all parsed header fields. The fields most relevant to the
        channels table are "physicalDims" (units), "recordSamples" and
        "recDurSec" (used to derive the sampling frequency).
    """
    # Accumulator for every header field we parse; filled in EDF order below.
    header = {}
    # Open the EDF in binary mode: the header is raw fixed-width bytes, not text lines.
    with open(filename, "rb") as fid:
        # ---- 256-byte global header section (one value per field) ----
        header["version"] = read(fid, 8, int)        # EDF format version, 8-byte field
        header["patientId"] = read(fid, 80)          # local patient identification, 80 bytes
        header["recordingId"] = read(fid, 80)        # local recording identification, 80 bytes
        header["startDate"] = read(fid, 8)           # recording start date (dd.mm.yy), 8 bytes
        header["startTime"] = read(fid, 8)           # recording start time (hh.mm.ss), 8 bytes
        header["headerBytes"] = read(fid, 8)         # number of bytes in the whole header record, 8 bytes
        header["subtype"] = read(fid, 44)            # reserved/format subtype field, 44 bytes
        header["nRecords"] = read(fid, 8, int)       # number of data records in the file, 8 bytes
        header["recDurSec"] = read(fid, 8, float)    # duration of one data record in seconds, 8 bytes
        header["nChans"] = read(fid, 4, int)         # number of signals/channels (ns), 4 bytes
        # Sanity check: the global header section is exactly 256 bytes long per the EDF spec.
        assert fid.tell() == 256

        # Number of channels drives how many entries every per-channel run has.
        nChans = header["nChans"]
        # ---- per-channel section: each call reads one contiguous run of nChans values ----
        header["labels"] = read_list(fid, 16, nChans)          # channel labels, 16 bytes each
        header["transducers"] = read_list(fid, 80, nChans)     # transducer type per channel, 80 bytes each
        header["physicalDims"] = read_list(fid, 8, nChans)     # physical dimension (units, e.g. uV), 8 bytes each
        header["physicalMins"] = read_list(                    # physical minimum per channel, 8 bytes each
            fid,
            8,
            nChans,
        )
        header["physicalMaxs"] = read_list(                    # physical maximum per channel, 8 bytes each
            fid,
            8,
            nChans,
        )
        header["digitalMins"] = read_list(fid, 8, nChans, int)   # digital minimum per channel (integer), 8 bytes each
        header["digitalMaxs"] = read_list(fid, 8, nChans, int)   # digital maximum per channel (integer), 8 bytes each
        header["prefilters"] = read_list(fid, 80, nChans)        # prefiltering text per channel (HP/LP/Notch), 80 bytes each
        header["recordSamples"] = read_list(fid, 8, nChans, int) # samples per data record per channel (integer), 8 bytes each
        header["reserved"] = read_list(fid, 32, nChans)          # reserved field per channel, 32 bytes each
        # Sanity check: total header size must be 256 (global) + nChans * 256 (per-channel).
        assert fid.tell() == 256 + nChans * 256

    # Hand back the fully parsed header for downstream use.
    return header


def infer_channel_type(names: list[str]):
    """
    Map each raw channel name to its BIDS channel-type label.

    BIDS requires a controlled `type` value for every channel. The recording
    system, however, only gives us free-form names. This generator inspects each
    name and yields the matching BIDS type, using simple name conventions:
      - names starting with "EEG"  -> these are the intracranial contacts  -> SEEG
      - names starting with "DC"   -> auxiliary DC inputs (triggers etc.)   -> MISC
      - names starting with "EKG"  -> the electrocardiogram channel         -> ECG
      - a handful of known auxiliary signals (PR, TRIG, OSAT, Pleth, ...)    -> MISC
      - anything else is assumed to be an intracranial contact              -> SEEG

    Args:
        names : the list of channel names to classify (one per channel).

    Yields:
        One BIDS type string ("SEEG" / "MISC" / "ECG") per input name, in order.
    """
    # BIDS controlled vocabulary for the `type` column is documented here:
    # https://bids-specification.readthedocs.io/en/stable/glossary.html#type-sense-1-columns
    # Walk through the channel names one by one and decide each channel's type.
    for name in names:
        # Intracranial sEEG contacts are exported with an "EEG ..." prefix here.
        if name.startswith("EEG"):
            yield "SEEG"
        # "DC" channels are auxiliary direct-current inputs (e.g. trigger lines), not brain signal.
        elif name.startswith("DC"):
            yield "MISC"
        # "EKG"-prefixed channels carry the electrocardiogram trace.
        elif name.startswith("EKG"):
            yield "ECG"
        # "PR" = pulse rate auxiliary channel.
        elif name == "PR":
            yield "MISC"
        # The EDF Annotations stream is metadata, not a physiological signal.
        elif name == "EDF Annotations":
            yield "MISC"
        # "TRIG" is the trigger/event marker channel.
        elif name == "TRIG":
            yield "MISC"
        # "OSAT" = oxygen saturation auxiliary channel.
        elif name == "OSAT":
            yield "MISC"
        # "Pleth" = photoplethysmography (pulse oximetry waveform).
        elif name == "Pleth":
            yield "MISC"
        # Fallback: any unrecognized name is treated as an intracranial sEEG contact.
        else:
            yield "SEEG"



def clean_channel_name(edf_path):
    """
    Return the channel names exactly as MNE reads them from the EDF.

    We deliberately use MNE here (rather than the labels parsed in
    `read_edf_header`) so the names match what the rest of the MNE/MNE-BIDS
    pipeline will see, including any normalization MNE applies on load.

    Args:
        edf_path : path to the `.edf` file.

    Returns:
        A list of channel names, in channel order.
    """
    # Import MNE lazily inside the function: MNE is a heavy dependency, so this
    #   keeps the module importable even where MNE is not needed/installed.
    import mne
    # Read the raw EDF; verbose='WARNING' silences MNE's normal info chatter and
    #   only surfaces real warnings. We do not load the signal data, just the names.
    raw = mne.io.read_raw_edf(edf_path, verbose='WARNING')

    # Hand back just the ordered list of channel names.
    return raw.ch_names


def edf_to_channels_df(edf_path):
    """
    Build the BIDS `_channels.tsv` table (as a DataFrame) for one EDF file.

    This is the module's main entry point. It combines the header metadata and
    the MNE-cleaned names into a single table with one row per channel and the
    columns BIDS expects for an iEEG channels sidecar.

    Args:
        edf_path : path to the `.edf` recording.

    Returns:
        A pandas.DataFrame with columns:
            name, type, units, low_cutoff, high_cutoff, sampling_frequency.
    """
    # Parse the EDF header once; we reuse it for units and sampling info below.
    header = read_edf_header(edf_path)

    # Start from an empty frame and add one column at a time, all aligned by row
    #   index (= channel order), which is consistent across every source here.
    df = pd.DataFrame()
    # Column 1: channel names, taken from MNE so they match the rest of the pipeline.
    df["name"] = clean_channel_name(edf_path)
    # Column 2: BIDS channel type, derived from each name (SEEG / MISC / ECG).
    df["type"] = list(infer_channel_type(df["name"]))
    # Column 3: physical units per channel, read straight from the header (e.g. uV).
    df["units"] = header["physicalDims"]

    # The hardware prefilter info is stored as free text like 'HP:0.000 Hz LP:0.0 Hz N:0.0'.
    # Parsing it into numeric cutoffs is left as future work (TODO), so for now we
    #   fall back to "n/a" unless the header happens to expose lowpass/highpass keys
    #   (it does not in this parser, so these default to "n/a").
    # TODO parse prefilters ['HP:0.000 Hz LP:0.0 Hz N:0.0']
    df["low_cutoff"] = header.get("lowpass", "n/a")    # low cutoff frequency (Hz) or "n/a"
    df["high_cutoff"] = header.get("highpass", "n/a")  # high cutoff frequency (Hz) or "n/a"

    # Sampling frequency = samples-per-record / record-duration-in-seconds.
    # First put the per-channel sample counts in the column...
    df["sampling_frequency"] = header["recordSamples"]
    # ...then divide elementwise by the record duration (s) to get Hz per channel.
    df["sampling_frequency"] /= header["recDurSec"]
    # Replace any remaining missing values with the BIDS "n/a" sentinel so the
    #   exported TSV never contains empty cells.
    df.fillna("n/a", inplace=True)

    # Return the finished per-channel table to the caller.
    return df


if __name__ == "__main__":
    # Script mode: regenerate the channels sidecar for every subject in the study.
    # Loop over subject numbers 1..18 (range stops before 19).
    for sub_id in range(1, 19):
        # Format the subject id as a zero-padded two-digit string (1 -> "01", ... 18 -> "18").
        subject = f"{sub_id:02d}"
        # Build the BIDS path that points at this subject's raw EDF iEEG recording.
        edf_path = BIDSPath(
            subject, task="TSH", suffix="ieeg", datatype="ieeg", extension=".edf"
        )

        # Parse that EDF into the per-channel DataFrame (the heavy lifting above).
        df = edf_to_channels_df(edf_path)
        # Reuse the same BIDSPath, but repoint it at the channels sidecar (`*_channels.tsv`).
        edf_path.update(suffix="channels", extension=".tsv")
        # Write the table out as tab-separated values, with no row index column,
        #   matching the BIDS `_channels.tsv` format.
        df.to_csv(edf_path, sep="\t", index=False)
