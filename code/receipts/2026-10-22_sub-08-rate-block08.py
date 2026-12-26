"""EDF header rates, block durations and block_08 truncation in the TSH dataset.

Usage: python 2026-10-22_sub-08-rate-block08.py <dataset root>
"""

import csv
import hashlib
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mne

MANIFEST = "code/receipts/scidb_v1_md5_manifest.tsv"
TRUE_RATE = 16384


def hashes(path: Path) -> tuple[str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def git(root: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else "n/a"


def edf_header(path: Path) -> dict:
    with path.open("rb") as f:
        fixed = f.read(256)
        ns = int(fixed[252:256])
        signals = f.read(256 * ns)
    nsamp = {int(signals[ns * 216 + 8 * i : ns * 216 + 8 * (i + 1)]) for i in range(ns)}
    assert len(nsamp) == 1, f"{path.name}: several samples-per-record values {nsamp}"
    return {
        "n_records": int(fixed[236:244]),
        "record_s": fixed[244:252].decode(),
        "n_signals": ns,
        "spr": nsamp.pop(),
    }


def read_tsv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main(root: Path) -> None:
    print(f"mne {mne.__version__}")
    print(f"git HEAD of root: {git(root, 'rev-parse', 'HEAD')}")
    manifest = {r["path"]: r["md5"] for r in read_tsv(root / MANIFEST)}
    subs = sorted(p.name for p in root.glob("sub-*") if p.is_dir())
    edfs = [root / s / "ieeg" / f"{s}_task-TSH_ieeg.edf" for s in subs]
    with ThreadPoolExecutor(4) as pool:
        digests = list(pool.map(hashes, edfs))

    print(
        "\n| subject | records | record duration field (s) | samples/record | "
        "header rate (Hz) | sidecar SamplingFrequency | MNE sfreq | duration (s) | "
        "md5 = ScienceDB manifest | sha256 = git-annex key |"
    )
    print("|---|---:|---|---:|---:|---:|---:|---:|---|---|")
    rec = {}
    for sub, edf, (md5, sha) in zip(subs, edfs, digests):
        rel = edf.relative_to(root).as_posix()
        h = edf_header(edf)
        rate = h["spr"] / float(h["record_s"])
        sidecar = json.loads(edf.with_suffix(".json").read_text())["SamplingFrequency"]
        raw = mne.io.read_raw_edf(edf, preload=False, verbose="error")
        key = git(root, "cat-file", "-p", f"HEAD:{rel}").rsplit("--", 1)[-1]
        rec[sub] = {"rate": rate, "end": h["n_records"] * float(h["record_s"])}
        print(
            f"| {sub} | {h['n_records']} | '{h['record_s']}' | {h['spr']} | {rate:.2f} | "
            f"{sidecar} | {raw.info['sfreq']:.2f} | {rec[sub]['end']:.3f} | "
            f"{md5 == manifest[rel]} | {key.startswith(sha)} |"
        )

    events = {s: read_tsv(root / s / "ieeg" / f"{s}_task-TSH_events.tsv") for s in subs}
    texts = [f"{s}/ieeg/{s}_task-TSH_events.tsv" for s in subs]
    texts += [f"stimuli/{d}_annotations/block_8.csv" for d in ("character", "phoneme")]
    same = sum(hashes(root / t)[0] == manifest[t] for t in texts)
    print(
        f"\nevents.tsv and block_8 annotation md5 = ScienceDB manifest: {same}/{len(texts)}"
    )

    durations, complete = {}, {}
    for sub, rows in events.items():
        durations[sub] = {r["trial_type"]: float(r["duration"]) for r in rows}
        # blocks stopped by the end of the recording are not complete
        complete[sub] = {
            r["trial_type"]
            for r in rows
            if rec[sub]["end"] - float(r["onset"]) - float(r["duration"]) > 1
        }
    ref_subs = [s for s in subs if rec[s]["rate"] == 2048]
    blocks = sorted({b for d in durations.values() for b in d})
    reference = {
        b: statistics.median(durations[s][b] for s in ref_subs if b in complete[s])
        for b in blocks
    }
    print(
        f"\nBlock durations (events.tsv) vs the per-block median of the {len(ref_subs)} "
        "subjects at 2048 Hz, complete blocks only; median over blocks, ppm:"
    )
    print("\n| subject | blocks | ppm at header rate | ppm at 16384 Hz |")
    print("|---|---:|---:|---:|")
    offsets = {}
    for sub in subs:
        ppm = [
            1e6 * (durations[sub][b] / reference[b] - 1) for b in sorted(complete[sub])
        ]
        offsets[sub] = statistics.median(ppm)
        at_true = "-"
        if rec[sub]["rate"] != 2048:
            at_true = f"{offsets[sub] + 1e6 * (rec[sub]['rate'] / TRUE_RATE - 1):.0f}"
        print(f"| {sub} | {len(ppm)} | {offsets[sub]:.0f} | {at_true} |")
    others = [offsets[s] for s in ref_subs]
    print(f"subjects at 2048 Hz: {min(others):.0f} to {max(others):+.0f} ppm")
    for sub in subs:
        if rec[sub]["rate"] != 2048:
            factor = rec[sub]["rate"] / TRUE_RATE
            print(
                f"{sub}: header rate / {TRUE_RATE} = {factor:.6f}, "
                f"{rec[sub]['end'] * (factor - 1):.2f} s at the end of the recording"
            )

    chars = read_tsv(root / "stimuli/character_annotations/block_8.csv")
    phonemes = read_tsv(root / "stimuli/phoneme_annotations/block_8.csv")
    full = [durations[s]["block_08"] for s in subs if "block_08" in complete[s]]
    print(
        f"\nblock_08 duration in the {len(full)} complete recordings: median "
        f"{statistics.median(full):.1f} s; block_8 phoneme annotations end at "
        f"{max(float(r['offset']) for r in phonemes):.2f} s"
    )
    print(
        "\n| subject | block_08 onset (s) | block_08 duration (s) | recording end - onset "
        f"(s) | characters ending after the recording (of {len(chars)}) |"
    )
    print("|---|---:|---:|---:|---:|")
    for sub in subs:
        if "block_08" in durations[sub] and "block_08" not in complete[sub]:
            onset = next(
                float(r["onset"]) for r in events[sub] if r["trial_type"] == "block_08"
            )
            left = rec[sub]["end"] - onset
            late = sum(float(r["offset"]) > left for r in chars)
            print(
                f"| {sub} | {onset:.3f} | {durations[sub]['block_08']:.1f} | {left:.1f} | {late} |"
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
