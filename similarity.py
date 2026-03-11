"""Exact blockwise gradient similarity computation with configurable multi-GPU execution."""

from __future__ import annotations

import math
import queue
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from accelerate import init_empty_weights
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM

from config import Config


@dataclass(frozen=True)
class ParamInfo:
    name: str
    numel: int
    chunk_idx: int
    chunk_offset: int


@dataclass(frozen=True)
class ChunkSpec:
    numel: int


def get_gradient_params(model, cfg: Config):
    """Return list of (name, param) for parameters we compute gradients over."""
    params = []
    for name, param in model.named_parameters():
        if cfg.exclude_embedding and ("embed" in name.lower() or "lm_head" in name.lower()):
            continue
        if cfg.exclude_layernorm and (
            "layernorm" in name.lower() or "ln" in name.lower() or "norm" in name.lower()
        ):
            continue
        params.append((name, param))
    return params


def resolve_gpu_ids(cfg: Config) -> List[int]:
    """Resolve and validate the CUDA device ids to use."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for similarity computation")

    visible_count = torch.cuda.device_count()
    gpu_ids = cfg.gpu_ids if cfg.gpu_ids else [0]
    if not gpu_ids:
        raise ValueError("gpu_ids cannot be empty")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"gpu_ids must be unique, got {gpu_ids}")

    for gpu_id in gpu_ids:
        if gpu_id < 0 or gpu_id >= visible_count:
            raise ValueError(f"GPU id {gpu_id} is invalid for {visible_count} visible devices")

    return gpu_ids


def load_param_layout(cfg: Config):
    """Build filtered parameter metadata without loading model weights."""
    model_config = AutoConfig.from_pretrained(
        cfg.model_name,
        revision=cfg.model_revision,
    )
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(model_config)

    grad_params = get_gradient_params(model, cfg)
    param_names = [name for name, _ in grad_params]
    param_sizes = [param.numel() for _, param in grad_params]
    storage_dtype = grad_params[0][1].dtype
    del model

    chunk_bytes = max(1, cfg.param_chunk_size_mb) * 1024 * 1024
    elem_size = torch.tensor([], dtype=storage_dtype).element_size()
    max_chunk_numel = max(1, chunk_bytes // elem_size)

    chunk_specs: List[ChunkSpec] = []
    param_infos: List[ParamInfo] = []

    current_chunk_numel = 0
    current_chunk_idx = -1
    for name, numel in zip(param_names, param_sizes):
        if current_chunk_idx == -1 or (
            current_chunk_numel > 0 and current_chunk_numel + numel > max_chunk_numel
        ):
            chunk_specs.append(ChunkSpec(numel=0))
            current_chunk_idx += 1
            current_chunk_numel = 0

        param_infos.append(
            ParamInfo(
                name=name,
                numel=numel,
                chunk_idx=current_chunk_idx,
                chunk_offset=current_chunk_numel,
            )
        )
        current_chunk_numel += numel
        chunk_specs[current_chunk_idx] = ChunkSpec(numel=current_chunk_numel)

    total_numel = sum(param_sizes)
    return param_infos, chunk_specs, param_names, storage_dtype, total_numel


def compute_block_gradients(
    model,
    grad_params,
    param_infos: Sequence[ParamInfo],
    chunk_specs: Sequence[ChunkSpec],
    sequences,
    token_map,
    indices,
    device,
    save_tensor_norms: bool,
    need_full_norms: bool,
):
    """Compute one exact gradient block and store it in chunked contiguous GPU buffers."""
    block_size = len(indices)
    params = [param for _, param in grad_params]
    storage_dtype = grad_params[0][1].dtype

    chunk_buffers = [
        torch.empty((block_size, chunk.numel), dtype=storage_dtype, device=device)
        for chunk in chunk_specs
    ]
    tensor_norms = (
        np.zeros((block_size, len(param_infos)), dtype=np.float32) if save_tensor_norms else None
    )
    full_norms = np.zeros(block_size, dtype=np.float32) if need_full_norms else None

    for row, flat_index in enumerate(indices):
        seq_idx = int(token_map[flat_index, 0])
        token_pos = int(token_map[flat_index, 1])
        input_ids = sequences[seq_idx].unsqueeze(0).to(device)

        outputs = model(input_ids)
        loss = F.cross_entropy(
            outputs.logits[0, token_pos - 1].unsqueeze(0),
            input_ids[0, token_pos].unsqueeze(0),
        )
        grads = torch.autograd.grad(loss, params)

        full_sq_norm = 0.0
        for param_idx, grad in enumerate(grads):
            info = param_infos[param_idx]
            flat = grad.detach().reshape(-1)
            start = info.chunk_offset
            end = start + info.numel
            chunk_buffers[info.chunk_idx][row, start:end].copy_(flat)

            if tensor_norms is not None or full_norms is not None:
                grad_norm = flat.float().norm().item()
                if tensor_norms is not None:
                    tensor_norms[row, param_idx] = grad_norm
                full_sq_norm += grad_norm * grad_norm

        if full_norms is not None:
            full_norms[row] = math.sqrt(full_sq_norm)

        del outputs, loss, grads

    return chunk_buffers, tensor_norms, full_norms


def compute_block_dot_products(chunks_a, chunks_b):
    """Compute exact blockwise dot products by accumulating chunk-level GEMMs."""
    dots = torch.zeros(
        (chunks_a[0].shape[0], chunks_b[0].shape[0]),
        dtype=torch.float32,
        device=chunks_a[0].device,
    )
    for chunk_a, chunk_b in zip(chunks_a, chunks_b):
        dots += chunk_a.float() @ chunk_b.float().T
    return dots.cpu().numpy()


def apply_similarity_metric(raw_dots, norms_a, norms_b, metric: str):
    """Convert raw dot products into the requested similarity representation."""
    if metric == "dot":
        return raw_dots

    cosine = raw_dots / (norms_a[:, None] * norms_b[None, :] + 1e-10)
    cosine = np.clip(cosine, -1.0, 1.0)
    if metric == "cosine":
        return cosine
    if metric == "angular":
        return 1.0 - np.arccos(cosine) / np.pi
    raise ValueError(f"Unknown similarity metric: {metric}")


def _worker_loop(
    worker_id: int,
    gpu_id: int,
    cfg: Config,
    sequences,
    filtered_indices,
    token_map,
    task_queue,
    progress_queue,
    error_queue,
    sim_path: str,
    tensor_norms_path: Optional[str],
    sim_shape,
    tensor_norms_shape,
    param_infos,
    chunk_specs,
):
    """Process outer blocks on one GPU and write finished tiles into shared memmaps."""
    try:
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        dtype = getattr(torch, cfg.dtype)

        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            revision=cfg.model_revision,
            dtype=dtype,
        ).to(device)
        model.eval()
        grad_params = get_gradient_params(model, cfg)

        sim_matrix = np.memmap(sim_path, dtype=np.float32, mode="r+", shape=sim_shape)
        tensor_norms = None
        if tensor_norms_path is not None and tensor_norms_shape is not None:
            tensor_norms = np.memmap(
                tensor_norms_path,
                dtype=np.float32,
                mode="r+",
                shape=tensor_norms_shape,
            )

        n_blocks = (len(filtered_indices) + cfg.block_size - 1) // cfg.block_size
        need_full_norms = cfg.similarity_metric != "dot"

        while True:
            block_i = task_queue.get()
            if block_i is None:
                break

            i_start = block_i * cfg.block_size
            i_end = min(i_start + cfg.block_size, len(filtered_indices))
            i_indices = filtered_indices[i_start:i_end]

            grads_i, norms_i, full_norms_i = compute_block_gradients(
                model=model,
                grad_params=grad_params,
                param_infos=param_infos,
                chunk_specs=chunk_specs,
                sequences=sequences,
                token_map=token_map,
                indices=i_indices,
                device=device,
                save_tensor_norms=cfg.save_tensor_norms,
                need_full_norms=need_full_norms,
            )

            if tensor_norms is not None and norms_i is not None:
                tensor_norms[i_start:i_end] = norms_i

            for block_j in range(block_i, n_blocks):
                j_start = block_j * cfg.block_size
                j_end = min(j_start + cfg.block_size, len(filtered_indices))
                j_indices = filtered_indices[j_start:j_end]

                if block_j == block_i:
                    grads_j = grads_i
                    full_norms_j = full_norms_i
                else:
                    grads_j, _, full_norms_j = compute_block_gradients(
                        model=model,
                        grad_params=grad_params,
                        param_infos=param_infos,
                        chunk_specs=chunk_specs,
                        sequences=sequences,
                        token_map=token_map,
                        indices=j_indices,
                        device=device,
                        save_tensor_norms=False,
                        need_full_norms=need_full_norms,
                    )

                raw_dots = compute_block_dot_products(grads_i, grads_j)
                tile = apply_similarity_metric(
                    raw_dots,
                    norms_a=full_norms_i,
                    norms_b=full_norms_j,
                    metric=cfg.similarity_metric,
                )
                sim_matrix[i_start:i_end, j_start:j_end] = tile
                if block_i != block_j:
                    sim_matrix[j_start:j_end, i_start:i_end] = tile.T

                if block_j != block_i:
                    del grads_j

                progress_queue.put(1)

            del grads_i
            torch.cuda.empty_cache()

        sim_matrix.flush()
        if tensor_norms is not None:
            tensor_norms.flush()
        del model
        torch.cuda.empty_cache()
    except Exception as exc:  # pragma: no cover - exercised in real GPU runs
        error_queue.put((worker_id, repr(exc)))


def _run_single_gpu_similarity(
    cfg: Config,
    gpu_id: int,
    sequences,
    filtered_indices,
    token_map,
    sim_path: str,
    tensor_norms_path: Optional[str],
    sim_shape,
    tensor_norms_shape,
    param_infos,
    chunk_specs,
):
    """Single-process exact similarity path used for profiling and one-GPU runs."""
    device = torch.device(f"cuda:{gpu_id}")
    dtype = getattr(torch, cfg.dtype)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        revision=cfg.model_revision,
        dtype=dtype,
    ).to(device)
    model.eval()
    grad_params = get_gradient_params(model, cfg)

    sim_matrix = np.memmap(sim_path, dtype=np.float32, mode="r+", shape=sim_shape)
    tensor_norms = None
    if tensor_norms_path is not None and tensor_norms_shape is not None:
        tensor_norms = np.memmap(
            tensor_norms_path,
            dtype=np.float32,
            mode="r+",
            shape=tensor_norms_shape,
        )

    n_blocks = (len(filtered_indices) + cfg.block_size - 1) // cfg.block_size
    need_full_norms = cfg.similarity_metric != "dot"
    pbar = tqdm(total=n_blocks * (n_blocks + 1) // 2, desc="Block pairs")

    try:
        for block_i in range(n_blocks):
            i_start = block_i * cfg.block_size
            i_end = min(i_start + cfg.block_size, len(filtered_indices))
            i_indices = filtered_indices[i_start:i_end]

            grads_i, norms_i, full_norms_i = compute_block_gradients(
                model=model,
                grad_params=grad_params,
                param_infos=param_infos,
                chunk_specs=chunk_specs,
                sequences=sequences,
                token_map=token_map,
                indices=i_indices,
                device=device,
                save_tensor_norms=cfg.save_tensor_norms,
                need_full_norms=need_full_norms,
            )

            if tensor_norms is not None and norms_i is not None:
                tensor_norms[i_start:i_end] = norms_i

            for block_j in range(block_i, n_blocks):
                j_start = block_j * cfg.block_size
                j_end = min(j_start + cfg.block_size, len(filtered_indices))
                j_indices = filtered_indices[j_start:j_end]

                if block_j == block_i:
                    grads_j = grads_i
                    full_norms_j = full_norms_i
                else:
                    grads_j, _, full_norms_j = compute_block_gradients(
                        model=model,
                        grad_params=grad_params,
                        param_infos=param_infos,
                        chunk_specs=chunk_specs,
                        sequences=sequences,
                        token_map=token_map,
                        indices=j_indices,
                        device=device,
                        save_tensor_norms=False,
                        need_full_norms=need_full_norms,
                    )

                raw_dots = compute_block_dot_products(grads_i, grads_j)
                tile = apply_similarity_metric(
                    raw_dots,
                    norms_a=full_norms_i,
                    norms_b=full_norms_j,
                    metric=cfg.similarity_metric,
                )
                sim_matrix[i_start:i_end, j_start:j_end] = tile
                if block_i != block_j:
                    sim_matrix[j_start:j_end, i_start:i_end] = tile.T

                if block_j != block_i:
                    del grads_j

                pbar.update(1)

            del grads_i
            torch.cuda.empty_cache()
    finally:
        pbar.close()
        sim_matrix.flush()
        if tensor_norms is not None:
            tensor_norms.flush()
        del model
        torch.cuda.empty_cache()


def compute_similarity_matrix(cfg: Config, sequences, filtered_indices, token_map):
    """Compute the N x N similarity matrix with exact blockwise gradients."""
    if len(filtered_indices) == 0:
        empty = np.zeros((0, 0), dtype=np.float32)
        tensor_norms = np.zeros((0, 0), dtype=np.float32) if cfg.save_tensor_norms else None
        return empty, tensor_norms, []

    gpu_ids = resolve_gpu_ids(cfg)
    param_infos, chunk_specs, param_names, storage_dtype, total_numel = load_param_layout(cfg)

    n_tokens = len(filtered_indices)
    block_size = cfg.block_size
    n_blocks = (n_tokens + block_size - 1) // block_size
    n_pairs = n_blocks * (n_blocks + 1) // 2
    bytes_per_grad = total_numel * torch.tensor([], dtype=storage_dtype).element_size()
    block_gb = block_size * bytes_per_grad / (1024 ** 3)

    print(
        f"Similarity: {n_tokens} tokens, block size {block_size}, "
        f"{n_blocks} blocks, {n_pairs} pairs"
    )
    print(
        f"  {len(param_names)} parameter tensors, {total_numel:,} filtered params, "
        f"{len(chunk_specs)} chunks"
    )
    print(
        f"  Using GPUs {gpu_ids} with metric '{cfg.similarity_metric}' "
        f"(~{block_gb:.2f} GiB per gradient block in {cfg.dtype})"
    )

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="similarity_", dir=output_dir))
    sim_path = tmp_dir / "similarity_matrix.dat"
    tensor_norms_path = tmp_dir / "tensor_norms.dat"

    sim_matrix = np.memmap(sim_path, dtype=np.float32, mode="w+", shape=(n_tokens, n_tokens))
    sim_matrix[:] = 0
    sim_matrix.flush()

    tensor_norms = None
    if cfg.save_tensor_norms:
        tensor_norms = np.memmap(
            tensor_norms_path,
            dtype=np.float32,
            mode="w+",
            shape=(n_tokens, len(param_names)),
        )
        tensor_norms[:] = 0
        tensor_norms.flush()

    tensor_norms_shape = (n_tokens, len(param_names)) if cfg.save_tensor_norms else None
    try:
        if len(gpu_ids) == 1:
            _run_single_gpu_similarity(
                cfg=cfg,
                gpu_id=gpu_ids[0],
                sequences=sequences,
                filtered_indices=filtered_indices,
                token_map=token_map,
                sim_path=str(sim_path),
                tensor_norms_path=str(tensor_norms_path) if cfg.save_tensor_norms else None,
                sim_shape=(n_tokens, n_tokens),
                tensor_norms_shape=tensor_norms_shape,
                param_infos=param_infos,
                chunk_specs=chunk_specs,
            )
        else:
            ctx = mp.get_context("spawn")
            task_queue = ctx.Queue()
            progress_queue = ctx.Queue()
            error_queue = ctx.Queue()

            for block_i in range(n_blocks):
                task_queue.put(block_i)
            for _ in gpu_ids:
                task_queue.put(None)

            workers = []
            for worker_id, gpu_id in enumerate(gpu_ids):
                proc = ctx.Process(
                    target=_worker_loop,
                    args=(
                        worker_id,
                        gpu_id,
                        cfg,
                        sequences,
                        filtered_indices,
                        token_map,
                        task_queue,
                        progress_queue,
                        error_queue,
                        str(sim_path),
                        str(tensor_norms_path) if cfg.save_tensor_norms else None,
                        (n_tokens, n_tokens),
                        tensor_norms_shape,
                        param_infos,
                        chunk_specs,
                    ),
                )
                proc.start()
                workers.append(proc)

            completed_pairs = 0
            pbar = tqdm(total=n_pairs, desc="Block pairs")
            try:
                while completed_pairs < n_pairs:
                    try:
                        worker_id, worker_exc = error_queue.get_nowait()
                        raise RuntimeError(f"Similarity worker {worker_id} failed: {worker_exc}")
                    except queue.Empty:
                        pass

                    try:
                        increment = progress_queue.get(timeout=1.0)
                    except queue.Empty:
                        if any(proc.exitcode not in (None, 0) for proc in workers):
                            for proc in workers:
                                proc.join(timeout=0.1)
                            try:
                                worker_id, worker_exc = error_queue.get_nowait()
                            except queue.Empty as exc:
                                raise RuntimeError("A similarity worker exited unexpectedly") from exc
                            raise RuntimeError(f"Similarity worker {worker_id} failed: {worker_exc}")
                        continue

                    completed_pairs += increment
                    pbar.update(increment)
            finally:
                pbar.close()
                for proc in workers:
                    if proc.is_alive():
                        proc.join(timeout=0.1)
                    if proc.is_alive():
                        proc.terminate()
                        proc.join()

        sim_result = np.array(
            np.memmap(sim_path, dtype=np.float32, mode="r", shape=(n_tokens, n_tokens))
        )
        tensor_norms_result = None
        if cfg.save_tensor_norms:
            tensor_norms_result = np.array(
                np.memmap(
                    tensor_norms_path,
                    dtype=np.float32,
                    mode="r",
                    shape=(n_tokens, len(param_names)),
                )
            )
        return sim_result, tensor_norms_result, param_names
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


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
