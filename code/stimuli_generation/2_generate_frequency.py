#!/usr/bin/env python3
'''
Generate character-frequency and negative log-frequency tables for each stimulus block.

Workflow:
1. Read the reference Chinese news corpus line by line and count occurrences of each character and total characters.
2. Read block_<n>.csv for each block, automatically supporting both TSV and CSV formats.
3. Take the first character of each stimulus label and look up its relative frequency count(ch) / N in the corpus.
4. Convert frequency to -log2(frequency + LOG_EPS), the character-frequency surprisal form used by later models.
5. Write one CSV per block with the original labels, frequencies, and negative log2 frequencies.

Input data:
- WORKSPACE_ROOT/SEEG/news_all_texts_output.txt
- /workspace/TSH sEEG dataset/stimuli/character_transcript/block_<n>.csv

Output data:
- stimuli/char_frequency_surprisal/block_<n>.csv
'''

from collections import Counter
import math
from pathlib import Path

import pandas as pd


# ========= Fixed configuration =========
# Derive the project root from the script location so the script can run from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
STIMULI_ROOT = PROJECT_ROOT / "stimuli"

INPUT_DIR = Path("/workspace/TSH sEEG dataset/stimuli/character_transcript")
OUTPUT_DIR = STIMULI_ROOT / "char_frequency_surprisal"
CORPUS_PATH = WORKSPACE_ROOT / "SEEG" / "news_all_texts_output.txt"

BLOCKS = list(range(1, 9))
INPUT_LABEL_COLUMN = "label"
LOG_EPS = 1e-12
# ============================================


def build_char_frequency(corpus_path):
    """
    Build a character-level unigram frequency model from the reference corpus.

    Args:
        corpus_path: Path to the Chinese news corpus text file.

    Returns:
        char_counter: Counter mapping each character to its corpus occurrence count.
        total_chars: Total corpus character count used as the relative-frequency denominator.
    """
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    char_counter = Counter()
    total_chars = 0

    print(f"Reading corpus: {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, 1):
            text = line.strip()
            if not text:
                continue
            char_counter.update(text)
            total_chars += len(text)

            if line_idx % 500000 == 0:
                print(f"Processed {line_idx} lines, total chars={total_chars}")

    if total_chars == 0:
        raise ValueError("Corpus is empty after stripping lines.")

    print(f"Corpus done. total chars={total_chars}, unique chars={len(char_counter)}")
    return char_counter, total_chars


def token_to_frequency(token, char_counter, total_chars):
    """
    Map one stimulus label to the corpus relative frequency of its first character.

    Args:
        token: Stimulus label, which may contain punctuation or full-width spaces.
        char_counter: Character counter returned by build_char_frequency.
        total_chars: Total corpus character count.

    Returns:
        Relative frequency of the first character; returns 0 for labels that are empty after cleanup.
    """
    # Full-width spaces act as layout/spacing symbols in stimuli, so remove them before first-character lookup.
    token = str(token).replace("\u3000", "")
    if token == "":
        return 0.0
    ch = token[0]
    return char_counter[ch] / total_chars


def main():
    """Build the corpus character-frequency model and write a frequency table for each block."""
    char_counter, total_chars = build_char_frequency(CORPUS_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for block in BLOCKS:
        in_path = INPUT_DIR / f"block_{block}.csv"
        if not in_path.exists():
            raise FileNotFoundError(f"Missing block file: {in_path}")

        df = pd.read_csv(in_path, sep="\t")
        if len(df.columns) == 1:
            df = pd.read_csv(in_path)

        if INPUT_LABEL_COLUMN not in df.columns:
            raise ValueError(f"Column '{INPUT_LABEL_COLUMN}' not found in {in_path}")

        characters = df[INPUT_LABEL_COLUMN].astype(str).tolist()
        frequencies = [token_to_frequency(x, char_counter, total_chars) for x in characters]
        # LOG_EPS gives out-of-corpus characters a finite probability floor so log2 results stay finite.
        neg_log2_frequencies = [-math.log2(freq + LOG_EPS) for freq in frequencies]

        out_df = pd.DataFrame(
            {
                "character": characters,
                "frequency": frequencies,
                "neg_log2_frequency": neg_log2_frequencies,
            }
        )
        out_path = OUTPUT_DIR / f"block_{block}.csv"
        out_df.to_csv(out_path, index=False)
        print(f"Saved {out_path} ({len(out_df)} rows)")


if __name__ == "__main__":
    main()
