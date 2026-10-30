#!/usr/bin/env python3
"""jfb1030 fixes for nm000448 (external review by J. Gadonneix, Oct 2026). Applies on top of J. Gadonneix's PR #1
(sub-08 rate and block_08 truncation, README + CHANGES), which covers issue 1. Idempotent; run from the dataset root
(or pass it as argv[1]); prints what it changed. Text files only; the EDF files stay byte-identical to the deposit.

Issue 2a (PSG inputs typed SEEG): the deposit's channels.tsv were made by the authors' code/preprocess/edf_channels.py,
whose rule is name-based ('anything else is assumed to be an intracranial contact -> SEEG'). In sub-04, -08, -13, -16
and -18 a block of channels carries polysomnography labels (10-20 scalp positions, E1/E2, M1/M2, Chin1-3, LLM/RLM) and
none of them is in the authors' localization table (status_description 'no localization'; electrodes.tsv rows =
localized contacts only). They are not implanted contacts, so SEEG is wrong; the source
does not state what each input is, so they are typed MISC with the label meaning in the description (no name-based
EEG/EOG/EMG guess). The channels labelled 'ECG' (sub-05, sub-06) are typed ECG, as the authors' rule does for 'EKG'.
Issue 2b (EDF physical minimum > maximum): documented in the README (EDF header as deposited; EDF maps digital to
physical linearly, so readers apply the header's sign; files unchanged).
"""
import glob, os, re, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
os.chdir(ROOT)
PSG = re.compile(r"^(F ?[3478z]|C ?[34z]|P ?[34z]|O ?[12]|T ?[3456]|E ?[12]|M ?[12]|[Cc]hin ?\d|LLM\d|RLM\d)$")
MEANING = {"E": "EOG-position label", "M": "mastoid-position label", "C": "10-20 scalp-position label", "c": "chin EMG label",
           "L": "leg EMG label", "R": "leg EMG label"}
changed = []
summary = {}


def rd(p):
    return open(p, encoding="utf-8").read()


def wr(p, s):
    if os.path.exists(p) and rd(p) == s:
        return
    open(p, "w", encoding="utf-8", newline="").write(s)
    changed.append(p)


def meaning(n):
    m = n.replace(" ", "")
    if re.match(r"^[Cc]hin\d$", m):
        return "chin EMG"
    if re.match(r"^[LR]LM\d$", m):
        return "leg EMG (left/right leg movement)"
    if re.match(r"^E[12]$", m):
        return "EOG (E1/E2)"
    if re.match(r"^M[12]$", m):
        return "mastoid (M1/M2)"
    return "10-20 scalp EEG position"


for p in sorted(glob.glob("sub-*/ieeg/*_channels.tsv")):
    lines = rd(p).rstrip("\n").split("\n")
    h = lines[0].split("\t")
    rows = [l.split("\t") for l in lines[1:]]
    ti, si = h.index("type"), h.index("status_description")
    has_psg = any(re.match(r"^[Cc]hin", r[0]) for r in rows)
    if "description" not in h:
        h.append("description")
        for r in rows:
            r.append("n/a")
    di = h.index("description")
    n = []
    for r in rows:
        if r[si] != "no localization":
            continue
        if r[0] == "ECG" and r[ti] in ("SEEG", "ECG"):
            r[ti] = "ECG"
            r[di] = "electrocardiogram (label 'ECG'); typed SEEG in the deposit"
            n.append(r[0])
        elif has_psg and PSG.match(r[0]) and r[ti] in ("SEEG", "MISC"):
            r[ti] = "MISC"
            r[di] = ("polysomnography input, label '%s' (%s convention); not an implanted contact (no localization in the "
                     "authors' table); typed SEEG in the deposit; exact signal type not stated by the source" % (r[0], meaning(r[0])))
            n.append(r[0])
    if n:
        summary[p.split("/")[0]] = n
        wr(p, "\t".join(h) + "\n" + "".join("\t".join(r) + "\n" for r in rows))

r = rd("README.md")
EXTRA = """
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
"""
if "## Channel types and EDF scaling (Oct 2026" not in r:
    r = r.rstrip("\n") + "\n" + EXTRA
OVERLAP = """
## Overlap with other NEMAR datasets (Oct 2026)

nm000605 (OSF jaq8e, preprocessed sEEG at 128 Hz for the Cortex 2025 speech-envelope article) holds the same
recordings of 18 of the 19 participants here, preprocessed (derivative). Matching by contact names and MNI coordinates
(identical to 0.01 mm): nm000605 sub-01..sub-05 = sub-01..sub-05 here; nm000605 sub-07 = sub-06 (92 of 102 shared
contacts at identical positions); sub-09 = sub-07, sub-10 = sub-08, sub-11 = sub-09, sub-13 = sub-10, sub-14 = sub-11,
sub-16 = sub-13, sub-17 = sub-14, sub-18 = sub-15, sub-19 = sub-16, sub-20 = sub-17, sub-21 = sub-18, sub-22 = sub-19.
sub-12 here has no counterpart in nm000605, and nm000605 sub-08 matches no participant here. Count these people once.
"""
if "## Overlap with other NEMAR datasets" not in r:
    r = r.rstrip("\n") + "\n" + OVERLAP
wr("README.md", r)
c = rd("CHANGES")
B = ("  - (Oct 2026, external review by J. Gadonneix) channels.tsv: polysomnography inputs of sub-04/08/13/16/18 typed MISC "
     "(were SEEG; not in the authors' localization table), 'ECG' channels of sub-05/06 typed ECG; README: EDF physical "
     "min > max as deposited; README: overlap with nm000605 (18 shared participants).\n")
if B not in c:
    a, b = c.split("\n", 1)
    c = a + "\n" + B + b
wr("CHANGES", c)
print("nm000448 changed:", changed if changed else "nothing (already applied)")
print({k: len(v) for k, v in summary.items()})
