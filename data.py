"""Data preparation: load, tokenize, compute losses, filter tokens."""

import torch
import numpy as np
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import Config


def tokenize_dataset(cfg: Config, tokenizer):
    """Load and tokenize the dataset. Returns list of token ID tensors."""
    ds = load_dataset(cfg.dataset, split=cfg.dataset_split, streaming=True)

    sequences = []
    total_tokens = 0
    for example in ds:
        text = example["text"]
        tokens = tokenizer(
            text,
            return_tensors="pt",
            max_length=cfg.max_seq_len,
            truncation=True,
        )
        input_ids = tokens["input_ids"].squeeze(0)
        if input_ids.shape[0] < 2:
            continue
        sequences.append(input_ids)
        total_tokens += input_ids.shape[0] - 1  # prediction positions
        if total_tokens >= cfg.max_tokens * 10:  # overshoot to have enough after filtering
            break

    return sequences


def compute_losses(cfg: Config, model, sequences, device):
    """Compute per-token cross-entropy losses for all sequences.

    Returns:
        all_losses: np.array of per-token losses (float32)
        token_map: list of (seq_idx, token_pos) for each loss entry
    """
    model.eval()
    all_losses = []
    all_seq_idxs = []
    all_token_positions = []

    with torch.no_grad():
        for seq_idx, input_ids in enumerate(sequences):
            input_ids = input_ids.unsqueeze(0).to(device)
            outputs = model(input_ids)
            logits = outputs.logits  # (1, seq_len, vocab_size)

            shift_logits = logits[:, :-1, :].squeeze(0)  # (seq_len-1, vocab)
            shift_labels = input_ids[:, 1:].squeeze(0)    # (seq_len-1,)
            losses = torch.nn.functional.cross_entropy(
                shift_logits, shift_labels, reduction="none"
            )

            n = losses.shape[0]
            all_losses.append(losses.float().cpu().numpy())
            all_seq_idxs.append(np.full(n, seq_idx, dtype=np.int32))
            all_token_positions.append(np.arange(1, n + 1, dtype=np.int32))

    all_losses = np.concatenate(all_losses).astype(np.float32)
    token_map = np.stack([np.concatenate(all_seq_idxs),
                          np.concatenate(all_token_positions)], axis=1)  # (N, 2)

    return all_losses, token_map


def detect_induction_tokens(sequences):
    """Detect tokens predictable via trigram repetition (induction heads).

    A token at position t is flagged if the trigram (t-2, t-1, t) appeared
    earlier in the same sequence.

    Returns:
        induction_set: set of (seq_idx, token_pos) that are induction-predictable
    """
    induction_set = set()

    for seq_idx, input_ids in enumerate(sequences):
        ids = input_ids.tolist()
        if len(ids) < 4:
            continue

        # Track all trigrams seen so far
        seen_trigrams = set()
        for t in range(2, len(ids)):
            trigram = (ids[t - 2], ids[t - 1], ids[t])
            if trigram in seen_trigrams:
                induction_set.add((seq_idx, t))
            seen_trigrams.add(trigram)

    return induction_set


def filter_tokens(cfg: Config, all_losses, token_map, sequences):
    """Filter to tokens that are low-loss and not induction-predictable.

    Returns:
        filtered_indices: np.array of indices into all_losses/token_map
    """
    # Low-loss filter: keep tokens the model predicts confidently
    low_loss_mask = all_losses < cfg.loss_threshold

    # Induction filter
    if cfg.filter_induction:
        induction_set = detect_induction_tokens(sequences)
        induction_mask = np.array([
            (token_map[i, 0], token_map[i, 1]) not in induction_set
            for i in range(len(token_map))
        ])
    else:
        induction_mask = np.ones(len(token_map), dtype=bool)

    # Combine: low-loss AND not induction
    mask = low_loss_mask & induction_mask
    filtered_indices = np.where(mask)[0]

    # Subsample if we have more than max_tokens
    if len(filtered_indices) > cfg.max_tokens:
        rng = np.random.default_rng(42)
        filtered_indices = rng.choice(filtered_indices, cfg.max_tokens, replace=False)
        filtered_indices.sort()

    return filtered_indices


def prepare_data(cfg: Config, device="cuda"):
    """Full data preparation pipeline.

    Returns:
        sequences: list of token ID tensors
        filtered_indices: indices into the flat token list
        token_map: (seq_idx, token_pos) for each flat token
        all_losses: per-token losses
        tokenizer: the tokenizer
        model: the model
    """
    dtype = getattr(torch, cfg.dtype)

    print(f"Loading model: {cfg.model_name} ({cfg.dtype})")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, dtype=dtype
    ).to(device)

    print("Tokenizing dataset...")
    sequences = tokenize_dataset(cfg, tokenizer)
    print(f"  {len(sequences)} sequences")

    print("Computing per-token losses...")
    all_losses, token_map = compute_losses(cfg, model, sequences, device)
    print(f"  {len(all_losses)} total prediction tokens")

    print("Filtering tokens...")
    filtered_indices = filter_tokens(cfg, all_losses, token_map, sequences)
    print(f"  {len(filtered_indices)} tokens after filtering")
    print(f"  (low-loss < {cfg.loss_threshold} nats, induction filtered: {cfg.filter_induction})")

    # Free the single-GPU model — similarity.py loads its own replicas
    del model
    torch.cuda.empty_cache()

    return sequences, filtered_indices, token_map, all_losses, tokenizer
