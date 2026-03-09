"""Online gradient similarity computation.

For each block pair (i, j), computes both blocks' gradients,
accumulates cosine similarity via per-tensor dot products,
and discards gradients.
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from tqdm import tqdm
from transformers import AutoModelForCausalLM
from config import Config


def get_gradient_params(model, cfg: Config):
    """Return list of (name, param) for parameters we compute gradients over."""
    params = []
    for name, param in model.named_parameters():
        if cfg.exclude_embedding and ("embed" in name.lower() or "lm_head" in name.lower()):
            continue
        if cfg.exclude_layernorm and ("layernorm" in name.lower() or "ln" in name.lower()
                                       or "norm" in name.lower()):
            continue
        params.append((name, param))
    return params


class GradientBuffers:
    """Preallocated buffers for fast gradient computation and transfer.

    Pinned CPU memory + double-buffered GPU scratch enables async
    GPU->CPU copies that overlap with the next token's computation.
    """

    def __init__(self, grad_params, block_size, device):
        self.params = [p for _, p in grad_params]
        self.param_sizes = [p.numel() for _, p in grad_params]
        self.total_numel = sum(self.param_sizes)
        self.grad_params = grad_params
        self.device = device
        model_dtype = self.params[0].dtype

        # Pinned CPU destination
        self.cpu_buf = torch.empty(block_size, self.total_numel, dtype=model_dtype, pin_memory=True)
        self.norms_cpu = torch.empty(block_size, len(grad_params), dtype=torch.float32, pin_memory=True)

        # Double-buffered GPU scratch
        self.gpu_rows = [torch.empty(self.total_numel, dtype=model_dtype, device=device) for _ in range(2)]
        self.norms_rows = [torch.empty(len(grad_params), dtype=torch.float32, device=device) for _ in range(2)]
        self.copy_events = [torch.cuda.Event() for _ in range(2)]
        self.copy_stream = torch.cuda.Stream(device=device)

    def get_per_tensor_views(self, B):
        """Split pinned buffer into per-tensor views (zero-copy)."""
        views = {}
        offset = 0
        for (name, _), size in zip(self.grad_params, self.param_sizes):
            views[name] = self.cpu_buf[:B, offset:offset + size]
            offset += size
        return views


def compute_block_gradients(model, bufs, sequences, token_map, indices):
    """Compute gradients for a block of tokens using preallocated buffers.

    Returns:
        per_tensor_grads: dict of name -> (B, tensor_numel) pinned CPU views
        per_tensor_norms: (B, n_tensors) numpy array
    """
    B = len(indices)
    device = bufs.device

    for pos in range(B):
        buf_idx = pos % 2
        gpu_row = bufs.gpu_rows[buf_idx]
        norms_row = bufs.norms_rows[buf_idx]

        if pos >= 2:
            bufs.copy_events[buf_idx].synchronize()

        seq_idx, token_pos = int(token_map[indices[pos], 0]), int(token_map[indices[pos], 1])
        input_ids = sequences[seq_idx].unsqueeze(0).to(device)

        outputs = model(input_ids)
        loss = F.cross_entropy(
            outputs.logits[0, token_pos - 1].unsqueeze(0),
            input_ids[0, token_pos].unsqueeze(0),
        )

        grads = torch.autograd.grad(loss, bufs.params)

        flat_grads = [g.detach().reshape(-1) for g in grads]
        offset = 0
        for t, g in enumerate(flat_grads):
            norms_row[t] = g.norm()
            gpu_row[offset:offset + g.shape[0]] = g
            offset += g.shape[0]

        bufs.copy_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(bufs.copy_stream):
            bufs.cpu_buf[pos].copy_(gpu_row, non_blocking=True)
            bufs.norms_cpu[pos].copy_(norms_row, non_blocking=True)
            bufs.copy_events[buf_idx].record(bufs.copy_stream)

    bufs.copy_stream.synchronize()
    per_tensor_norms = bufs.norms_cpu[:B].numpy().copy()
    per_tensor_grads = bufs.get_per_tensor_views(B)

    return per_tensor_grads, per_tensor_norms


def compute_block_similarity(grads_a, grads_b, norms_a, norms_b, device="cuda:0"):
    """Cosine similarity between two blocks via per-tensor dot product accumulation."""
    Ba = next(iter(grads_a.values())).shape[0]
    Bb = next(iter(grads_b.values())).shape[0]
    raw_dots = torch.zeros(Ba, Bb, dtype=torch.float32)

    for name in grads_a:
        ga = grads_a[name].to(device).float()
        gb = grads_b[name].to(device).float()
        raw_dots += (ga @ gb.T).cpu()
        del ga, gb

    full_norms_a = np.sqrt((norms_a ** 2).sum(axis=1))
    full_norms_b = np.sqrt((norms_b ** 2).sum(axis=1))
    cos_sim = raw_dots.numpy() / (full_norms_a[:, None] * full_norms_b[None, :] + 1e-10)

    return cos_sim


def compute_similarity_matrix(cfg: Config, sequences, filtered_indices, token_map):
    """Compute the N x N cosine similarity matrix.

    Uses two sets of preallocated pinned buffers: one for the outer block
    (persists across inner iterations) and one for inner blocks.

    Returns:
        sim_matrix: N x N numpy array (angular-transformed cosine similarity)
        tensor_norms: N x T numpy array of per-tensor gradient norms
        param_names: list of parameter tensor names
    """
    device = "cuda:0"
    dtype = getattr(torch, cfg.dtype)

    print(f"Loading model ({cfg.dtype})...")
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype).to(device)
    model.eval()

    grad_params = get_gradient_params(model, cfg)
    param_names = [name for name, _ in grad_params]
    N = len(filtered_indices)
    B = cfg.block_size
    n_blocks = (N + B - 1) // B
    n_pairs = n_blocks * (n_blocks + 1) // 2

    print(f"Similarity: {N} tokens, block size {B}, {n_blocks} blocks, {n_pairs} pairs")
    print(f"  {len(param_names)} parameter tensors")

    # Two buffer sets: outer block persists, inner block is reused
    bufs_i = GradientBuffers(grad_params, B, device)
    bufs_j = GradientBuffers(grad_params, B, device)

    sim_matrix = np.zeros((N, N), dtype=np.float32)
    tensor_norms = np.zeros((N, len(param_names)), dtype=np.float32) if cfg.save_tensor_norms else None

    pbar = tqdm(total=n_pairs, desc="Block pairs")

    for i in range(n_blocks):
        i_start = i * B
        i_end = min(i_start + B, N)
        i_indices = filtered_indices[i_start:i_end]

        grads_i, norms_i = compute_block_gradients(
            model, bufs_i, sequences, token_map, i_indices,
        )

        if cfg.save_tensor_norms:
            tensor_norms[i_start:i_end] = norms_i

        # Self-similarity
        sim_matrix[i_start:i_end, i_start:i_end] = compute_block_similarity(
            grads_i, grads_i, norms_i, norms_i, device,
        )
        pbar.update(1)

        for j in range(i + 1, n_blocks):
            j_start = j * B
            j_end = min(j_start + B, N)
            j_indices = filtered_indices[j_start:j_end]

            grads_j, norms_j = compute_block_gradients(
                model, bufs_j, sequences, token_map, j_indices,
            )

            cross_sim = compute_block_similarity(grads_i, grads_j, norms_i, norms_j, device)
            sim_matrix[i_start:i_end, j_start:j_end] = cross_sim
            sim_matrix[j_start:j_end, i_start:i_end] = cross_sim.T

            pbar.update(1)

        del grads_i

    pbar.close()

    # Angular transformation
    sim_matrix = np.clip(sim_matrix, -1.0, 1.0)
    sim_matrix = 1.0 - np.arccos(sim_matrix) / np.pi

    del model, bufs_i, bufs_j
    torch.cuda.empty_cache()

    return sim_matrix, tensor_norms, param_names


def save_similarity(cfg: Config, sim_matrix, tensor_norms, param_names):
    """Save similarity matrix and tensor norms to disk."""
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "similarity_matrix.npy", sim_matrix)
    print(f"  Saved similarity matrix: {sim_matrix.shape}")

    if tensor_norms is not None:
        np.save(output_dir / "tensor_norms.npy", tensor_norms)
        np.save(output_dir / "param_names.npy", np.array(param_names))
        print(f"  Saved tensor norms: {tensor_norms.shape}")
