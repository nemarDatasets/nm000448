# An sEEG dataset of natural Mandarin narrative comprehension

This BIDS release contains raw stereo-EEG (sEEG) from 19 people listening to *The Straw House* in Mandarin. Each participant has one continuous EDF and one defaced T1-weighted MRI. The recordings total 29.74 hours, including time outside the approximately 80 minutes of story material.

## Source

Jie Z, Zou J, Wu D, Chen D, Ma Y, Zhang X, Ding N, Wolpert M, Wang K (2026). An sEEG dataset of natural Mandarin narrative comprehension. Science Data Bank, V1. https://doi.org/10.57760/sciencedb.43127

[ScienceDB record](https://www.scidb.cn/en/detail?dataSetId=d2a1d98967bf4bd3a2c997d066f3e383). The DOI now describes V2. This copy uses **V1**, published 20 July 2026. The [V1 checksum manifest](code/receipts/scidb_v1_md5_manifest.tsv) lists the 512 original paths, sizes, MD5 checksums and ScienceDB file identifiers. These describe the source before conversion, including files omitted here. The acquisition receipt records 512 successful MD5 checks.

The source and this redistribution are licensed under [CC BY 4.0](LICENSE). The license file reproduces the [SPDX v3.27.0 text for CC-BY-4.0](https://github.com/spdx/license-list-data/blob/v3.27.0/text/CC-BY-4.0.txt). Please credit the creators above and identify any changes you make.

## Scope and changes

All 19 V1 EDF recordings are retained. The 19 post-implant CT volumes were excluded because faces could be reconstructed. The 19 T1w scans were defaced. The release includes contact coordinates, speech features and linguistic annotations, preprocessing and validation code, tutorials and derived analyses. It excludes 25 compiled Python files and the source Git ignore file. There is no second copy of the original files under sourcedata.

Participant columns use BIDS names. The participant table adds coordinate row counts and regional summaries. Electrode tables include native and MNI coordinates, source anatomical labels and a coarse AAL3 lookup. The 2,882 implanted contacts reported by the authors and the 2,934 rows in the coordinate tables are different counts. Use the `n_implanted_contacts` column for the reported total.

18 of the 19 participants are also in NEMAR dataset nm000605, which holds the authors' processed version of recordings from this cohort at 128 Hz. This dataset holds the raw recordings and MRI. The participant labels differ between the two, so count these 18 people only once when you use both. No mapping between the labels is given.

## File layout

Outside `derivatives/`, the 39 recording and imaging files comprise 19 raw EDFs in `sub-*/ieeg/`, 19 T1w scans in `sub-*/anat/` and one example high-gamma FIF in `Tutorial/outputs/`. The example reuses study data. Only the EDFs contribute to the recording hours.

- `coords/` contains contact coordinates and anatomical labels. The participant folders also contain channel, event and electrode tables.
- `stimuli/` contains speech features and annotations. The analysis scripts are in `code/` and the notebooks are in `Tutorial/`.
- `derivatives/sEEGprep/` contains 40 FIF files for the broadband and high-gamma series, including two continuation files. `derivatives/Proc/` holds analysis outputs.
- `derivatives/Figures/` retains seven SVG plots. The 28 rendered PNG plots are omitted from this revision because the identifier screen cannot inspect them. Their original paths and checksums remain in the V1 manifest.

## Task and recording

`task-TSH` denotes passive listening to the audiobook. Event labels such as `block_02` identify the source story blocks. Event times are in seconds from the recording start. Block markers vary across files. Two recordings end during the final block, so some stimulus annotations extend beyond the data. See the [timing analysis](code/receipts/2026-10-22_sub-08-rate-block08.md).

The authors used a Natus Quantum system with Sinovation depth electrodes. The raw acquisition reference is unspecified in V1 and recorded as `n/a`. The separately distributed preprocessed data in `derivatives/sEEGprep/` use bipolar referencing. The paper reports acquisition at 16384 Hz for two participants and 2048 Hz for the other 17. V1 instead has 18 EDFs at 2048 Hz and one at about 16385.05 Hz (64 samples per 0.003906-second record). The sidecars retain the deposited rates. The short EDF duration field may explain the deviation from 16384 Hz. The discrepancy in the number of high-rate files remains unresolved.

Each EDF stores 276 channels, including auxiliary and unlocalized inputs. Across 19 channel tables, 4,762 rows are typed SEEG, 465 MISC and 17 ECG. These input counts include unused channels and do not measure implanted contacts. The conversion added the task label to channel filenames and reclassified unlocalized polysomnography inputs as MISC and ECG-labelled inputs as ECG. Some EDF physical minima exceed their maxima. Readers applying the header scaling will preserve that polarity.

## Privacy and quality control

In all 19 EDFs, the patient, recording, start date and start time fields are blank. The blank date fields contain no calendar dates. There is no EDF annotation channel. Event timing comes from separate TSV files. The [timing receipt](code/receipts/2026-10-22_sub-08-rate-block08.md) records comparisons with V1 checksums.

FreeSurfer `mri_deface` was used on all 19 T1w images. The conversion checks recorded 1,056,923 to 2,070,555 zeroed face voxels per volume, unchanged geometry and no changes outside the face mask. The NIfTI description, auxiliary file and database name fields were empty or whitespace in all 19 reports. Frontal renderings were reviewed in October 2026. All 19 current SHA-256 annex keys match the original reviewed upload (commit `df1206827eeebad653b43b97d98b3b264c6310b6`). The SHA-256 digests of the 19 compressed files also match those keys. The current NIfTI headers have no extensions or text in the description, auxiliary file, database name or intent name fields. The key comparison links the current scans to the earlier visual review.

[NeuralReport](derivatives/neuralreport/report.html) provides metadata and timeline quality checks for the 19 raw recordings.

## Ethics

Jie et al., [*Scientific Data*, Methods](https://doi.org/10.1038/s41597-026-08918-1) report the following for this dataset.

> This study was approved by the Ethics Committee of the First Affiliated Hospital, School of Medicine, Zhejiang University (Reference Number: 2017-326). Written informed consent was obtained from all participants to authorize data collection and the public release of anonymized data.
