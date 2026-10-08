'''
Generate complete raw structured results with HanLP.

Workflow:
1. Read stimuli/character_transcript/block_<n>.csv files one by one.
2. Concatenate text from the label column and split sentences by the s_onsets column.
3. Feed the sentence list into the HanLP multitask model and keep the complete raw HanLP result.
4. Write one JSONL file per block under stimuli/hanlp/, with one sentence per line.

'''

from pathlib import Path
import json

import hanlp
import pandas as pd


# ========= Fixed configuration =========
PROJECT_ROOT = Path(__file__).resolve().parents[2]
STIMULI_ROOT = PROJECT_ROOT / "stimuli"
INPUT_DIR = STIMULI_ROOT / "character_transcript"
OUTPUT_DIR = STIMULI_ROOT / "hanlp"

BLOCKS = list(range(1, 9))
LABEL_COLUMN = "label"
SENTENCE_ONSET_COLUMN = "s_onsets"
HANLP_MODEL = hanlp.pretrained.mtl.CLOSE_TOK_POS_NER_SRL_DEP_SDP_CON_ELECTRA_SMALL_ZH
# ============================================


def read_block(path):
    """Read one block's character table, supporting both TSV and CSV."""
    df = pd.read_csv(path, sep="\t")
    if len(df.columns) == 1:
        df = pd.read_csv(path)
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Column '{LABEL_COLUMN}' not found in {path}")
    if df[LABEL_COLUMN].isna().any():
        missing_rows = df.index[df[LABEL_COLUMN].isna()].tolist()
        raise ValueError(f"Missing labels in {path}: rows {missing_rows[:10]}")
    return df


def split_sentences(df):
    """Split sentences by the s_onsets column; if absent, treat the whole block as one text."""
    labels = df[LABEL_COLUMN].astype(str).tolist()
    if SENTENCE_ONSET_COLUMN not in df.columns:
        return [{"sent_id": 0, "row_start": 0, "row_end": len(labels), "text": "".join(labels)}]

    values = pd.to_numeric(df[SENTENCE_ONSET_COLUMN], errors="coerce").fillna(0)
    starts = [idx for idx, value in enumerate(values) if value > 0]
    if not starts or starts[0] != 0:
        starts.insert(0, 0)

    sentences = []
    for sent_id, (start, end) in enumerate(zip(starts, starts[1:] + [len(labels)])):
        if end > start:
            sentences.append(
                {
                    "sent_id": sent_id,
                    "row_start": start,
                    "row_end": end,
                    "text": "".join(labels[start:end]),
                }
            )
    return sentences


def sentence_hanlp_result(hanlp_result, sentence_index):
    """Extract the result for one sentence from HanLP batch output."""
    return {key: value[sentence_index] for key, value in hanlp_result.items()}


def main():
    """Load the HanLP model and write complete raw JSONL output for all blocks."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = hanlp.load(HANLP_MODEL)

    for block in BLOCKS:
        input_path = INPUT_DIR / f"block_{block}.csv"
        df = read_block(input_path)
        sentences = split_sentences(df)
        texts = [sentence["text"] for sentence in sentences]
        hanlp_result = model(texts).to_dict()

        output_path = OUTPUT_DIR / f"block_{block}.jsonl"
        with output_path.open("w", encoding="utf-8") as f:
            for idx, sentence in enumerate(sentences):
                row = {
                    "block": block,
                    "source_file": str(input_path.relative_to(PROJECT_ROOT)),
                    "model": str(HANLP_MODEL),
                    "contains_original_text": True,
                    **sentence,
                    "hanlp": sentence_hanlp_result(hanlp_result, idx),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Saved {output_path} ({len(sentences)} sentences)")


if __name__ == "__main__":
    main()
