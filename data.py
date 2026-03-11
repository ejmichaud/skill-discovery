"""Data preparation: stream documents, score tokens, and stop once enough valid tokens are found."""

import numpy as np
import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import Config


def compute_sequence_losses(model, input_ids, device):
    """Compute next-token cross-entropy losses for one tokenized sequence."""
    with torch.no_grad():
        input_ids = input_ids.unsqueeze(0).to(device)
        outputs = model(input_ids)
        logits = outputs.logits

        shift_logits = logits[:, :-1, :].squeeze(0)
        shift_labels = input_ids[:, 1:].squeeze(0)
        losses = torch.nn.functional.cross_entropy(
            shift_logits,
            shift_labels,
            reduction="none",
        )
    return losses.float().cpu().numpy()


def detect_induction_positions(input_ids):
    """Return token positions within one sequence that are predictable by trigram repetition."""
    ids = input_ids.tolist()
    induction_positions = set()
    if len(ids) < 4:
        return induction_positions

    seen_trigrams = set()
    for pos in range(2, len(ids)):
        trigram = (ids[pos - 2], ids[pos - 1], ids[pos])
        if trigram in seen_trigrams:
            induction_positions.add(pos)
        seen_trigrams.add(trigram)
    return induction_positions


def select_valid_token_positions(cfg: Config, input_ids, losses):
    """Return token positions that satisfy the filters, thinned by token_skip within a document."""
    low_loss_positions = np.where(losses < cfg.loss_threshold)[0] + 1
    if cfg.filter_induction:
        induction_positions = detect_induction_positions(input_ids)
        low_loss_positions = np.array(
            [pos for pos in low_loss_positions if int(pos) not in induction_positions],
            dtype=np.int32,
        )
    else:
        low_loss_positions = low_loss_positions.astype(np.int32, copy=False)

    if cfg.token_skip > 1:
        low_loss_positions = low_loss_positions[::cfg.token_skip]

    return low_loss_positions


def prepare_data(cfg: Config, device="cuda"):
    """Stream documents until exactly cfg.max_tokens valid token positions have been selected."""
    if cfg.token_skip < 1:
        raise ValueError(f"token_skip must be >= 1, got {cfg.token_skip}")

    dtype = getattr(torch, cfg.dtype)

    print(f"Loading model: {cfg.model_name} ({cfg.dtype})")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name,
        revision=cfg.model_revision,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        revision=cfg.model_revision,
        dtype=dtype,
    ).to(device)
    model.eval()

    ds = load_dataset(cfg.dataset, split=cfg.dataset_split, streaming=True)

    print("Streaming dataset and selecting tokens...")
    sequences = []
    all_losses = []
    token_map = []
    filtered_indices = []
    total_prediction_tokens = 0
    total_documents = 0

    pbar = tqdm(total=cfg.max_tokens, desc="Selected tokens")
    try:
        for example in ds:
            if len(filtered_indices) >= cfg.max_tokens:
                break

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

            seq_idx = len(sequences)
            sequences.append(input_ids)
            total_documents += 1

            losses = compute_sequence_losses(model, input_ids, device)
            positions = select_valid_token_positions(cfg, input_ids, losses)

            seq_len_minus_one = losses.shape[0]
            base_idx = total_prediction_tokens
            total_prediction_tokens += seq_len_minus_one

            all_losses.append(losses.astype(np.float32, copy=False))
            token_map.append(
                np.stack(
                    [
                        np.full(seq_len_minus_one, seq_idx, dtype=np.int32),
                        np.arange(1, seq_len_minus_one + 1, dtype=np.int32),
                    ],
                    axis=1,
                )
            )

            if positions.size == 0:
                continue

            seq_filtered = (positions - 1 + base_idx).astype(np.int64)
            remaining = cfg.max_tokens - len(filtered_indices)
            if seq_filtered.shape[0] > remaining:
                seq_filtered = seq_filtered[:remaining]
            filtered_indices.extend(seq_filtered.tolist())
            pbar.update(len(seq_filtered))
    finally:
        pbar.close()

    # Free the single-GPU model — similarity.py loads its own replicas.
    del model
    torch.cuda.empty_cache()

    if len(filtered_indices) < cfg.max_tokens:
        raise RuntimeError(
            f"Only found {len(filtered_indices)} valid tokens after scanning {total_documents} "
            f"documents; requested {cfg.max_tokens}. Relax the filters or lower max_tokens."
        )

    all_losses = np.concatenate(all_losses).astype(np.float32)
    token_map = np.concatenate(token_map, axis=0)
    filtered_indices = np.asarray(filtered_indices, dtype=np.int64)

    print(f"  {total_documents} sequences")
    print(f"  {len(all_losses)} total prediction tokens")
    print(f"  {len(filtered_indices)} tokens after filtering")
    print(
        f"  (low-loss < {cfg.loss_threshold} nats, induction filtered: {cfg.filter_induction}, "
        f"token skip: {cfg.token_skip})"
    )

    return sequences, filtered_indices, token_map, all_losses, tokenizer
