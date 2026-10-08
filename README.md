# TSH sEEG Dataset

We introduce a large stereo-electroencephalography (sEEG) dataset of 19 participants with 2,882 electrode contacts while listening to an 80-minute Mandarin Chinese audiobook, *The Straw House*. Alongside the recordings, we provide features of the speech materials, spanning acoustic metrics, segmentation boundaries, and lexical properties. We validate the recordings with event-related responses and multivariate temporal response function analyses, and provide detailed tutorials for raw-data preprocessing and the validation analyses. This large-scale dataset serves as a benchmark for studying natural Mandarin Chinese speech comprehension.

## Data Download

Large raw recordings, anatomical images, audio files, stimulus derivatives, and neural derivatives are distributed through the data release: `[TBD]`


## Dataset Contents

The complete release is organized in an iEEG-BIDS compatible structure:

- `sub-XX/`: subject-level BIDS folders with raw sEEG recordings and anatomical images.
- `coords/`: electrode contact coordinates and anatomical labels in native/world coordinate spaces.
- `stimuli/`: the derivatives of the speech materials. 
- `derivatives/`: preprocessed broadband and high-gamma neural signals, ERP/TRF validation outputs, and generated figures.
- `Tutorial/`: notebooks for preprocessing, stimulus generation, ERP analysis, and TRF fitting.
- `code/`: codes for preprocessing, stimulus generation, and validation analyses.


## Stimulus Features 

We provide features of the speech materials in three categories: (1) acoustic metrics, including the broadband envelope, envelope peaks, rate peaks, and mel spectrogram; (2) segmentation boundaries, including the onsets and offsets of phonemes, characters, and sentences; and (3) lexical properties, including character frequency, along with surprisal, entropy, and contextual character embeddings from GPT-2.

Additionally, syntactic annotations were generated with HanLP, including phrase boundaries, part-of-speech tags, dependency parse tree, and constituency parse tree.

## Neural Derivatives

Preprocessed broadband and high-gamma neural signals are under `derivatives/sEEGprep/`. Code for extracting other frequency bands is provided at `code/preprocess/4_preprocess.py`

## Environment

The `TSH-base` environment supports tutorials, preprocessing, stimulus-feature generation, ERP/TRF analyses, and most validation scripts. The `TSH-mlab-vis` environment supports Mayavi-based 3D brain-surface rendering.

Construct a virtual environment for this project.

```bash
conda env create -f base_environment.yml
conda env create -f mlab_vis_environment.yml
# Notice: Mayavi-based rendering in the `TSH-mlab-vis` environment requires a graphical display and may not work on a headless server or over a plain SSH session.
```

## Reproducing the figures

To reproduce figures in the paper, run the following commands.

Figure 1：

```bash
conda run -n TSH-base python "code/technical validation/Fig1_coords_butterfly.py"
conda run -n TSH-mlab-vis python "code/technical validation/Fig1_coords_labels.py"
```

Figure 3：

```bash
conda run -n TSH-base python "code/technical validation/Fig3_plot_single_sentence_highgamma.py"
conda run -n TSH-base python "code/technical validation/Fig3_ERP.py"
conda run -n TSH-mlab-vis python "code/technical validation/Fig3_ERP_peak_coords.py"
```

Figure 5：

```bash
conda run -n TSH-base python "code/technical validation/Fig5_TRF.py"
conda run -n TSH-mlab-vis python "code/technical validation/Fig5_TRF_peak_coords.py"
```

## Citation

Please cite the TSH dataset manuscript when available:

- Manuscript citation: `[TBD]`

## Redistribution on NEMAR

This copy redistributes Science Data Bank doi:10.57760/sciencedb.43127 (version V1, published 2026-07-20; record
title "An sEEG dataset of natural Mandarin narrative comprehension"; licence CC BY 4.0, unchanged). All 512 files were
downloaded and checked against the repository MD5 sums. Changes made for this copy:

- `sub-XX/anat/sub-XX_T1w.nii.gz` were defaced with FreeSurfer `mri_deface` (Bischoff-Grethe et al., 2007): voxels in
  the face region were set to 0; all other voxels and the header geometry are unchanged.
- `sub-XX/anat/sub-XX_CT.nii.gz` (post-implantation CT) are **not included**, because the face can be reconstructed
  from them. Contact coordinates in subject-native space (`space-Other`) and in MNI152Lin space are included.
- The EDF recordings are unchanged (byte-identical to the deposit). Their header patient, recording, start-date and
  start-time fields are blank in the deposit, so no recording date is available.
- `sub-08`: the sidecar `SamplingFrequency` (16385.05 Hz) is the value in the deposit; it comes from that EDF header
  (record duration 0.003906 s), whereas all other subjects are 2048 Hz. It was not changed.
- `sub-XX_channels.tsv` renamed to `sub-XX_task-TSH_channels.tsv` (BIDS requires the task entity); content unchanged.
- `participants.tsv`: columns renamed to BIDS style (`Age`->`age`, `Sex`->`sex`, `Handedness`->`handedness`,
  `Implanted contacts`->`n_implanted_contacts`); two columns added (`n_contacts_in_coords_table`, `regions_sampled`).
- `sub-XX_space-Other_coordsystem.json`: the deposit key `intended_for_list` was written as BIDS `IntendedFor`
  (the T1w only, since the CT is not included).
- `sub-XX_space-MNI152_electrodes.tsv`: per-contact anatomical labels from the deposit `coords/sub-XX.tsv` were added
  as columns (`anat_label` ... `tissue_type`; the deposit column "Hemisphere" is `anat_hemisphere`), plus an AAL3-lookup column (`atlas_label_AAL3_coarse`) computed from the
  MNI coordinates for this redistribution (see `space-MNI152_electrodes.json`).
- The deposit's `.gitignore` and `__pycache__/*.pyc` files are not included in the tree (the `.gitignore` is kept as
  `sourcedata/scidb_v1/gitignore.txt`). The original EDF files and the edited text files are kept unchanged under
  `sourcedata/scidb_v1/`.
- Diagnosis, ethics approval and the recording reference are not stated in the deposit and are left as `n/a`.

## Additional description (compiled from the deposit for this redistribution)

**Task/paradigm.** Participants listened passively to an audiobook: "Passive listening to a around 80 minute audio stimulus", instructions "Listen to the story" (sub-XX_task-TSH_ieeg.json). The README describes "an 80-minute Mandarin Chinese audiobook, *The Straw House*", with stimulus features (envelope, envelope/rate peaks, mel spectrogram, phoneme/character/sentence boundaries, character frequency, GPT-2 surprisal/entropy/embeddings, HanLP syntax) under `stimuli/`. The events.tsv `trial_type` is the "Block index" (events.json).

**Participants.** There are 19 participants (11 M, 8 F), aged 18–47 years, 18 right-handed and 1 "L>R" (participants.tsv). They have 102–194 implanted contacts each, 2882 in total (participants.tsv; the README also says 2,882). Diagnosis is not given in the deposit. The atlas row says epilepsy, but the deposit does not state it.

**Recording system.** Institution: "The First Affiliated Hospital, Zhejiang University School of Medicine", Hangzhou. Manufacturer "Natus", model "Quantum SEEG", electrode manufacturer "Sinovation", power line 50 Hz, RecordingType continuous, SoftwareFilters n/a, SamplingFrequency 2048 Hz. sub-08's sidecar says 16385.05 Hz, see the note above. Recording durations are 81.7–120.7 min, 29.7 h in total (sub-XX_task-TSH_ieeg.json). The channels.tsv files list SEEG, MISC and ECG channels. The `status_description` gives the tissue type of each contact ("Gray Matter" …).

**Reference.** `iEEGReference` is "n/a" in the sidecars, so the reference is not documented.

**Electrode types.** Depth sEEG electrodes (Sinovation). The conversion script sets each electrode's `size` to π·0.8·2.0 mm² (code/preprocess/1_edf_to_bids.py, `ELEC_SURF_AREA`), i.e. 0.8 mm radius and 2 mm contact length as implied by the formula.

**Localisation.** Each subject has `coords/sub-XX.tsv` with Channel, x/y/z_MNI, x/y/z_SCS (subject-native), x/y/z_World, Atlas_ID, Lobe_Group, Region, Abbreviation, Hemisphere and Tissue Type. The conversion script writes these into BIDS `sub-XX_space-MNI152_electrodes.tsv` (coordsystem "MNI152Lin", mm) and `sub-XX_space-Other_electrodes.tsv` ("subject native space", IntendedFor T1w and CT). Each subject also has T1w and CT images under `sub-XX/anat/`. The label atlas and the normalisation software are not named in the deposit. The data descriptor paper is still "TBD".
