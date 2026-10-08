# sourcedata

`scidb_v1/` holds files exactly as downloaded from Science Data Bank (doi:10.57760/sciencedb.43127, version V1, CC BY 4.0), MD5-verified against the repository (`scidb_v1_md5_manifest.tsv`, all 512 files matched):

- `sub-XX/ieeg/sub-XX_task-TSH_ieeg.edf`: the raw sEEG recordings. They are byte-identical to the files in the BIDS tree; their EDF header patient, recording, start-date and start-time fields are blank in the deposit.
- the deposit's `README.md`, `dataset_description.json`, `participants.tsv/.json` and `sub-XX_space-Other_coordsystem.json`, which were edited for this redistribution, in their original form.
- `gitignore.txt`: the deposit's `.gitignore` (renamed so it cannot hide data files in the git-annex upload).

Not redistributed: the original (non-defaced) `sub-XX_T1w.nii.gz` and the `sub-XX_CT.nii.gz` images, because they show the participants' faces.
