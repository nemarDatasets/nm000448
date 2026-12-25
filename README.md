# An sEEG dataset of natural Mandarin narrative comprehension

The original source files (sourcedata/) are not part of this NEMAR copy: they were removed on 2026-12-25. Statements below about sourcedata/ describe earlier versions.

> Large stereo-EEG (sEEG) recordings while 19 participants listened to an 80-minute Mandarin audiobook (*The Straw House*), with rich speech-material features and validation tutorials.

| | |
|---|---|
| **Source deposit** | Science Data Bank doi:10.57760/sciencedb.43127 (V1, 2026-07-20) — https://www.scidb.cn/en/detail?dataSetId=d2a1d98967bf4bd3a2c997d066f3e383 |
| **NEMAR** | nm000448 (redistribution, CC-BY-4.0 unchanged) |
| **Participants** | 19 (11 M, 8 F), age 18–47 y, 18 right-handed + 1 L>R |
| **Electrodes** | 2,882 contacts total (102–194 per participant), depth sEEG (Sinovation) |
| **Recordings** | 81.7–120.7 min each, 29.7 h total; Natus Quantum SEEG, 2048 Hz (sub-08: 16385.05 Hz in deposit header) |
| **Task** | Passive listening, task-TSH (“Listen to the story”) |
| **Anatomy** | T1w (defaced) per subject; post-implant CT **excluded** (face-reconstructable) |
| **License** | CC-BY-4.0 |
| **Code & tutorials** | `code/`, `Tutorial/` (01 preprocessing, 02 stimulus, 03 ERP, 04 TRF) |

We introduce a large stereo-electroencephalography (sEEG) dataset of 19 participants with 2,882 electrode contacts while listening to an 80-minute Mandarin Chinese audiobook, *The Straw House*. Alongside the recordings, we provide features of the speech materials, spanning acoustic metrics, segmentation boundaries, and lexical properties. We validate the recordings with event-related responses and multivariate temporal response function analyses, and provide detailed tutorials for raw-data preprocessing and the validation analyses. This large-scale dataset serves as a benchmark for studying natural Mandarin Chinese speech comprehension.

## What is inside

- `sub-XX/` — subject BIDS folders: raw sEEG (`eeg/`), anatomy (`anat/` T1w defaced), channels/electrodes/events.
- `coords/` — contact coordinates + anatomical labels (native/scanner/MNI spaces).
- `stimuli/` — speech-material derivatives (audio features, segmentations, lexical/syntactic annotations).
- `derivatives/sEEGprep/` — preprocessed broadband + high-gamma signals, ERP/TRF validation outputs, figures.
- `Tutorial/` — 4 notebooks: `01_Neural_Preprocessing.ipynb`, `02_Stimulus_Generation.ipynb`, `03_Getting_Started_With_ERP.ipynb`, `04_TRF_Fitting.ipynb`.
- `code/` — preprocessing, stimulus, validation scripts.
- `sourcedata/scidb_v1/` — original deposit files preserved (EDF unchanged, edited text files kept).

## Participants (from `participants.tsv`)

19 participants, 11 M / 8 F, ages: 18,18,22,23,24,24,24,24,26,27,27,28,30,31,32,38,38,41,47 (range 18–47).
Handedness: 18 R, 1 L>R (sub-09). Implanted contacts per subject: 102–194 (total 2,882 in coords tables).
Sampled regions (abbrev): ltc, stg, ifg, wm, insula, ofc, vtc, hippocampus, amygdala, mtl_ctx, precuneus, tpole, occ, parietal, motor, somato, cing, pfc (see `participants.tsv:regions_sampled` per subject).

## Recording system (from sidecars + deposit)

Institution: The First Affiliated Hospital, Zhejiang University School of Medicine, Hangzhou.
Manufacturer Natus, model Quantum SEEG, electrodes Sinovation depth, power line 50 Hz, RecordingType continuous, 2048 Hz (sub-08 header says 16385.05 Hz — kept as deposited). Reference (`iEEGReference`): n/a in deposit. EDF header patient/recording/date/time fields are blank in the deposit.

## Stimulus features

Three families: (1) acoustic — broadband envelope, envelope/rate peaks, mel spectrogram; (2) boundaries — phoneme/character/sentence onsets/offsets; (3) lexical — character frequency, GPT-2 surprisal/entropy/embeddings, plus HanLP syntax (phrase boundaries, POS, dependency + constituency trees). See `stimuli/` and Tutorial 02.

## How to start

```bash
conda env create -f base_environment.yml        # TSH-base: tutorials + preprocessing + ERP/TRF
conda env create -f mlab_vis_environment.yml    # TSH-mlab-vis: Mayavi 3D rendering (needs display)
conda run -n TSH-base jupyter lab Tutorial/01_Neural_Preprocessing.ipynb
```

Reproduce validation figures: see “Reproducing the figures” below (Fig1 coords, Fig3 ERP/high-gamma, Fig5 TRF).

## Data download (source)

Source files (512 files, 184.76 GB with MD5): ScienceDB record above. On NEMAR this copy is `nm000448` (S3 + GitHub metadata). Large raw/CT/audio in source `[TBD]` links in the original release — this redistribution includes the BIDS tree described here.

## Redistribution on NEMAR (what changed vs ScienceDB V1)

This copy redistributes Science Data Bank doi:10.57760/sciencedb.43127 (version V1, published 2026-07-20; record title "An sEEG dataset of natural Mandarin narrative comprehension"; licence CC BY 4.0, unchanged). All 512 files were downloaded and checked against the repository MD5 sums. Changes made for this copy:

- `sub-XX/anat/sub-XX_T1w.nii.gz` were defaced with FreeSurfer `mri_deface` (Bischoff-Grethe et al., 2007): voxels in the face region were set to 0; all other voxels and the header geometry are unchanged.
- `sub-XX/anat/sub-XX_CT.nii.gz` (post-implantation CT) are **not included**, because the face can be reconstructed from them. Contact coordinates in subject-native space (`space-Other`) and in MNI152Lin space are included.
- The EDF recordings are unchanged (byte-identical to the deposit). Their header patient, recording, start-date and start-time fields are blank in the deposit, so no recording date is available.
- `sub-08`: the sidecar `SamplingFrequency` (16385.05 Hz) is the value in the deposit; it comes from that EDF header (64 samples per record of 0.003906 s), whereas all other subjects are 2048 Hz. 0.003906 is 1/256 s cut to the 8-character EDF field, so the true rate is most likely 16384 Hz: with 16384 Hz the sub-08 block durations are 18 ppm below the median of the other subjects (others -39 to +395 ppm), with the header rate 82 ppm below. The sidecar, `channels.tsv` and `events.tsv` keep the header rate, which is the rate MNE reads from the EDF; for 16384 Hz timing, multiply their times by 1.000064 (0.32 s at the end of the recording).
- `sub-05` and `sub-09`: the recording ends during the last block, so `block_08` lasts 309.4 s and 378.4 s instead of about 380.0 s (the block-8 phoneme annotations end at 379.71 s); the last 187 and 5 of the 1080 characters in `stimuli/character_annotations/block_8.csv` end after the recording. Same in the deposit.
- `sub-XX_channels.tsv` renamed to `sub-XX_task-TSH_channels.tsv` (BIDS requires the task entity); content unchanged.
- `participants.tsv`: columns renamed to BIDS style (`Age`->`age`, `Sex`->`sex`, `Handedness`->`handedness`, `Implanted contacts`->`n_implanted_contacts`); two columns added (`n_contacts_in_coords_table`, `regions_sampled`).
- `sub-XX_space-Other_coordsystem.json`: the deposit key `intended_for_list` was written as BIDS `IntendedFor` (the T1w only, since the CT is not included).
- `sub-XX_space-MNI152_electrodes.tsv`: per-contact anatomical labels from the deposit `coords/sub-XX.tsv` were added as columns (`anat_label` ... `tissue_type`; the deposit column "Hemisphere" is `anat_hemisphere`), plus an AAL3-lookup column (`atlas_label_AAL3_coarse`) computed from the MNI coordinates for this redistribution (see `space-MNI152_electrodes.json`).
- The deposit's `.gitignore` and `__pycache__/*.pyc` files are not included in the tree (the `.gitignore` is kept as `sourcedata/scidb_v1/gitignore.txt`). The original EDF files and the edited text files are kept unchanged under `sourcedata/scidb_v1/`.
- Diagnosis, ethics approval and the recording reference are not stated in the deposit and are left as `n/a`.

## Citation

Source dataset:

- Jie Z, Zou J, Wu D, Chen D, Ma Y, Zhang X, Ding N, Wolpert M, Wang K (2026). An sEEG dataset of natural Mandarin narrative comprehension. Science Data Bank. doi:10.57760/sciencedb.43127
- Manuscript citation in deposit: `[TBD]` — please check the ScienceDB record / https://github.com/ZhenxiongJie/TSH-sEEG-Dataset for the paper when available.
- Corresponding (from ScienceDB record): fcwangk1@zju.edu.cn, jiajiezou@zju.edu.cn
- Funding: National Natural Science Foundation of China (No. 32595493; No. 32300856)

If you use this NEMAR copy, cite the source above + link `nm000448`.

## Data-use note

Human sEEG. The deposit does not state diagnosis, ethics approval, or recording reference — left as `n/a` here (no ethics statement added). Do not assume clinical labels. T1w defaced, CT excluded for privacy (see above).

## Environment

The `TSH-base` environment supports tutorials, preprocessing, stimulus-feature generation, ERP/TRF analyses, and most validation scripts. The `TSH-mlab-vis` environment supports Mayavi-based 3D brain-surface rendering.

```bash
conda env create -f base_environment.yml
conda env create -f mlab_vis_environment.yml
# Notice: Mayavi-based rendering in the `TSH-mlab-vis` environment requires a graphical display and may not work on a headless server or over a plain SSH session.
```

## Reproducing the figures

Figure 1:

```bash
conda run -n TSH-base python "code/technical validation/Fig1_coords_butterfly.py"
conda run -n TSH-mlab-vis python "code/technical validation/Fig1_coords_labels.py"
```

Figure 3:

```bash
conda run -n TSH-base python "code/technical validation/Fig3_plot_single_sentence_highgamma.py"
conda run -n TSH-base python "code/technical validation/Fig3_ERP.py"
conda run -n TSH-mlab-vis python "code/technical validation/Fig3_ERP_peak_coords.py"
```

Figure 5:

```bash
conda run -n TSH-base python "code/technical validation/Fig5_TRF.py"
conda run -n TSH-mlab-vis python "code/technical validation/Fig5_TRF_peak_coords.py"
```

## Channel types and EDF scaling (Oct 2026, external review)

- Polysomnography inputs: in sub-04, sub-08, sub-13, sub-16 and sub-18 the EDF holds a block of channels with
  polysomnography labels (10-20 scalp positions such as `F3`/`Cz`, `E1`/`E2`, `M1`/`M2`, `Chin1`-`Chin3`, `LLM`/`RLM`;
  sometimes written with a space, e.g. `F 4`). The deposit typed them SEEG because the authors' channel-typing rule
  (`code/preprocess/edf_channels.py`) treats every unrecognised label as an intracranial contact. None of them is in the
  authors' localization table (`status_description` 'no localization'), so they are not implanted contacts. The release
  does not state what each input records, so they are typed `MISC`, with the label convention in `description`.
  The channels labelled `ECG` in sub-05 and sub-06 are typed `ECG`. All other channels are unchanged.
- EDF physical range: for the sEEG and auxiliary channels the EDF headers give physical minimum > physical maximum
  (e.g. 8711 / -8711 uV for digital -32768 / 32767; 5151600 / -5151600 for the DC inputs). EDF maps digital to physical
  values linearly through these fields, so readers (MNE included) apply the header's sign. The EDF files are byte-identical
  to the deposit and are not changed; keep the polarity in mind when comparing with other datasets.

## Overlap with other NEMAR datasets (Oct 2026)

nm000605 (OSF jaq8e, preprocessed sEEG at 128 Hz for the Cortex 2025 speech-envelope article) holds the same
recordings of 18 of the 19 participants here, preprocessed (derivative). Matching by contact names and MNI coordinates
(identical to 0.01 mm): nm000605 sub-01..sub-05 = sub-01..sub-05 here; nm000605 sub-07 = sub-06 (92 of 102 shared
contacts at identical positions); sub-09 = sub-07, sub-10 = sub-08, sub-11 = sub-09, sub-13 = sub-10, sub-14 = sub-11,
sub-16 = sub-13, sub-17 = sub-14, sub-18 = sub-15, sub-19 = sub-16, sub-20 = sub-17, sub-21 = sub-18, sub-22 = sub-19.
sub-12 here has no counterpart in nm000605, and nm000605 sub-08 matches no participant here. Count these people once.

## Ethics

Approved by the Ethics Committee of the First Affiliated Hospital, School of Medicine, Zhejiang University (`Reference Number: 2017-326`); written informed consent was provided by all 19 participants. Quoted verbatim from Wang et al. (2025), *Cortex* 186:1–10 (https://doi.org/10.1016/j.cortex.2025.02.015, Section 2.1), which first presented this 19-patient *The Straw House* natural Mandarin narrative comprehension sEEG cohort: "All participants had been implanted with intracranial electrodes as a part of their clinical evaluations for epilepsy surgery in the First Affiliated Hospital, School of Medicine, Zhejiang University. ... The written informed consent was provided by all participants. The study was approved by the Ethics Committee of the First Affiliated Hospital, School of Medicine, Zhejiang University (Reference Number: 2017-326)."

## Citation and contact

Zhenxiong Jie, Jiajie Zou, Di Chen, Dengchang Wu, Xing Zhang, Yuehui Ma, Nai Ding, Max Wolpert, Kang Wang. "TSH sEEG Dataset — Natural Mandarin Narrative Comprehension". https://www.scidb.cn/en/detail?dataSetId=d2a1d98967bf4bd3a2c997d066f3e383. This deposit is a signal-identical BIDS conversion of that release.

## Licence and ethics status (2026-12-02)

- Licence recorded for this deposit: CC-BY-4.0. Where the source record states no licence, reuse only under the source record's terms until the authors confirm a licence (not yet confirmed for this deposit).
- Ethics approvals recorded in dataset_description.json: Ethics Committee of the First Affiliated Hospital, School of Medicine, Zhejiang University (Reference Number: 2017-326); written informed consent provided by all 19 participants. Quoted from the primary publication presenting this 19-patient 'The Straw House' sEEG cohort, Wang et al. (2025), Cortex 186:1-10, doi:10.1016/j.cortex.2025.02.015, Section 2.1: "All participants had been implanted with intracranial electrodes as a part of their clinical evaluations for epilepsy surgery in the First Affiliated Hospital, School of Medicine, Zhejiang University. ... The written informed consent was provided by all participants. The study was approved by the Ethics Committee of the First Affiliated Hospital, School of Medicine, Zhejiang University (Reference Number: 2017-326).".

## At a glance

- 19 participant(s); task(s): TSH (conversion is signal-identical; details in Conversion below).
