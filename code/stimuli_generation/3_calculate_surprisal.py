#!/usr/bin/env python3
'''
Compute per-character surprisal, entropy, and contextual embeddings from each layer with Chinese GPT-2 (gpt2-chinese-cluecorpussmall, https://huggingface.co/uer/gpt2-chinese-cluecorpussmall).

Workflow:
1. Read stimulus character tables in block order and concatenate them into one cross-block character stream to preserve language context.
2. Encode character rows with the local GPT-2 tokenizer into one continuous token stream and record each row's token span.
3. For each token, use the preceding CONTEXT_LENGTH tokens as context and read the model probability distribution for the current token.
4. From the same model forward pass, save the embedding-layer output and the hidden state at the last context position for each transformer layer.
5. Compute token surprisal and predictive-distribution entropy in bits.
6. Aggregate token-level results back to original character rows: sum surprisal over tokens, and use the first valid entropy and embedding per row.
7. Split results back into the original 8 blocks, write surprisal and entropy into the existing character-frequency CSVs, and save embeddings.

Input data:
- /workspace/TSH sEEG dataset/stimuli/character_transcript/block_<n>.csv
- /data/Models/pretrain/gpt2-chinese-cluecorpussmall

Output data:
- stimuli/char_frequency_surprisal/block_<n>.csv, adding or overwriting surprisal and entropy columns.
- stimuli/gpt2_context_embeddings/block_<n>.pt, storing embeddings with shape rows x layers x hidden_dim; layers include the embedding-layer output.
'''

import math
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ========= Fixed configuration =========
# Derive the project root from the script location so the script can run from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
STIMULI_ROOT = PROJECT_ROOT / "stimuli"
INPUT_DIR = Path("/workspace/TSH sEEG dataset/stimuli/character_transcript")
OUTPUT_DIR = STIMULI_ROOT / "char_frequency_surprisal"
EMBEDDING_OUTPUT_DIR = STIMULI_ROOT / "gpt2_context_embeddings"
MODEL_NAME = "/data/Models/pretrain/gpt2-chinese-cluecorpussmall"
CONTEXT_LENGTH = 1024
BLOCKS = list(range(1, 9))
DEVICE = "auto"  # Supports auto/cpu/cuda/cuda:0; auto prefers an available GPU.
EPS = 1e-9
# ============================================


def get_text_column(df):
    """Find the column that stores stimulus text in a block CSV."""
    for name in ["char", "character", "label", "phoneme", "text"]:
        if name in df.columns:
            return name
    raise ValueError(f"Cannot find text column in {df.columns.tolist()}")


def load_block_chars(input_dir, blocks):
    """
    Read all block character CSVs and return per-block character lists plus a cross-block flat list.

    Args:
        input_dir: Directory containing character CSV files.
        blocks: Sequence of block numbers.

    Returns:
        chars_by_block: One character list per block.
        all_chars: All characters concatenated in experimental order.
    """
    chars_by_block = []
    all_chars = []

    for block in blocks:
        path = input_dir / f"block_{block}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

        df = pd.read_csv(path, sep="\t")
        if len(df.columns) == 1:
            df = pd.read_csv(path)

        col = get_text_column(df)
        chars = df[col].astype(str).tolist()
        chars_by_block.append(chars)
        all_chars.extend(chars)

    return chars_by_block, all_chars


def tokenize_chars(tokenizer, chars):
    """
    Encode the flat character list into a continuous token stream and record each row's token span.

    Args:
        tokenizer: GPT-2 tokenizer.
        chars: Character/label list in experimental order.

    Returns:
        all_token_ids: Continuous token-id stream.
        spans: Half-open [start, end) token interval for each input row.
    """
    all_token_ids = []
    spans = []
    cursor = 0

    for ch in chars:
        # Disable special tokens so context remains continuous across rows and blocks.
        ids = tokenizer.encode(ch, add_special_tokens=False)
        start = cursor
        end = start + len(ids)
        spans.append((start, end))
        all_token_ids.extend(ids)
        cursor = end

    return all_token_ids, spans


# Disable gradient tracking during inference to reduce memory and runtime for many forward passes.
@torch.inference_mode()
def compute_token_metrics(model, token_ids, context_length, device, eps):
    """
    Compute per-token surprisal and entropy with a sliding left context.

    Args:
        model: Causal language model.
        token_ids: Continuous token-id sequence.
        context_length: Maximum number of left-context tokens per prediction.
        device: torch device.
        eps: Probability floor used in log2 calculations.

    Returns:
        token_surprisal and token_entropy in bits.
        Each valid token_embeddings item has shape layers x hidden_dim, where layer 0 is the embedding-layer output.
    """
    n = len(token_ids)
    token_surprisal = [math.nan] * n
    token_entropy = [math.nan] * n
    token_embeddings = [None] * n
    eps_tensor = torch.tensor(eps, device=device)

    for i in range(1, n):
        left = max(0, i - context_length)
        context = token_ids[left:i]
        x = torch.tensor([context], dtype=torch.long, device=device)

        # Logits and hidden states at the last position come from the same left-context forward pass.
        output = model(x, output_hidden_states=True)
        logits = output.logits[0, -1]
        token_embeddings[i] = torch.stack(
            [hidden_state[0, -1] for hidden_state in output.hidden_states]
        ).detach().cpu()
        probs = torch.softmax(logits, dim=-1)
        p = probs[token_ids[i]]

        token_surprisal[i] = (-torch.log2(p + eps_tensor)).item()
        token_entropy[i] = (-(probs * torch.log2(probs + eps_tensor)).sum()).item()

        if i % 1000 == 0:
            print(f"Processed tokens: {i}/{n}")

    return token_surprisal, token_entropy, token_embeddings


def aggregate_to_rows(spans, token_surprisal, token_entropy):
    """
    Aggregate per-token metrics back to input rows using token spans.

    Aggregation rules:
        Surprisal is information content, so multiple tokens within a row are summed.
        Entropy describes the model distribution before prediction, so use the first valid token's entropy in the row.
    """
    row_surprisal = []
    row_entropy = []

    for start, end in spans:
        if end <= start:
            row_surprisal.append(math.nan)
            row_entropy.append(math.nan)
            continue

        sur_values = [v for v in token_surprisal[start:end] if not math.isnan(v)]
        row_surprisal.append(sum(sur_values) if sur_values else math.nan)

        row_entropy.append(
            first_valid_in_span(token_entropy, start, end, lambda value: not math.isnan(value), math.nan)
        )

    return row_surprisal, row_entropy


def first_valid_in_span(values, start, end, is_valid, default):
    """Return the first value in half-open interval [start, end) that satisfies the predicate."""
    for i in range(start, end):
        value = values[i]
        if is_valid(value):
            return value
    return default


def aggregate_embeddings_to_rows(spans, token_embeddings):
    """
    Aggregate layer embeddings back to input rows using token spans.

    Like entropy, embeddings represent the model state before predicting the current token.
    """
    template = next((embedding for embedding in token_embeddings if embedding is not None), None)

    row_embeddings = []
    nan_embedding = torch.full_like(template, math.nan)

    for start, end in spans:
        embedding = first_valid_in_span(
            token_embeddings,
            start,
            end,
            lambda value: value is not None,
            nan_embedding,
        )
        row_embeddings.append(embedding)

    return torch.stack(row_embeddings)


def main():
    """Compute cross-block surprisal/entropy and write them back to per-block CSV files."""
    device = DEVICE if DEVICE != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    context_length = CONTEXT_LENGTH

    blocks = list(BLOCKS)
    chars_by_block, all_chars = load_block_chars(INPUT_DIR, blocks)
    print(f"Loaded rows: {sum(len(x) for x in chars_by_block)}")

    token_ids, spans = tokenize_chars(tokenizer, all_chars)
    print(f"Total tokens: {len(token_ids)}")

    token_surprisal, token_entropy, token_embeddings = compute_token_metrics(
        model=model,
        token_ids=token_ids,
        context_length=context_length,
        device=device,
        eps=EPS,
    )
    row_surprisal, row_entropy = aggregate_to_rows(spans, token_surprisal, token_entropy)
    row_embeddings = aggregate_embeddings_to_rows(spans, token_embeddings)
    del token_embeddings

    EMBEDDING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cursor = 0
    for block, chars in zip(blocks, chars_by_block):
        n = len(chars)
        out_path = OUTPUT_DIR / f"block_{block}.csv"

        out = pd.read_csv(out_path)
        if len(out) != n:
            raise ValueError(f"Row mismatch in {out_path}: existing={len(out)}, expected={n}")

        text_col = get_text_column(out)
        existing_chars = out[text_col].astype(str).tolist()
        # Confirm character order before writing so cross-block flat results align row by row.
        if existing_chars != chars:
            raise ValueError(f"Character order mismatch in {out_path}")

        out["surprisal"] = row_surprisal[cursor : cursor + n]
        out["entropy"] = row_entropy[cursor : cursor + n]
        out.to_csv(out_path, index=False)
        print(f"Saved {out_path} ({n} rows)")

        embedding_path = EMBEDDING_OUTPUT_DIR / f"block_{block}.pt"
        torch.save(row_embeddings[cursor : cursor + n].clone(), embedding_path)
        print(f"Saved {embedding_path} ({n} rows)")
        cursor += n


if __name__ == "__main__":
    main()
