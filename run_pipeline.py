"""End-to-end QDG pipeline."""

import argparse
import json
import torch
import numpy as np
from pathlib import Path
from config import Config
from data import prepare_data
from similarity import compute_similarity_matrix, save_similarity
from clustering import run_clustering
from analysis import run_analysis


def main():
    parser = argparse.ArgumentParser(description="Skill Discovery via QDG")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--clustering", type=str, default=None,
                        choices=["spectral", "hdbscan", "hierarchical"])
    parser.add_argument("--n-clusters", type=int, nargs="+", default=None)
    parser.add_argument("--no-eigengap", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    if args.model:
        cfg.model_name = args.model
    if args.max_tokens:
        cfg.max_tokens = args.max_tokens
    if args.block_size:
        cfg.block_size = args.block_size
    if args.clustering:
        cfg.clustering_method = args.clustering
    if args.n_clusters:
        cfg.n_clusters_list = sorted(args.n_clusters)
        cfg.eigengap = False
    if args.no_eigengap:
        cfg.eigengap = False
    if args.output_dir:
        cfg.output_dir = args.output_dir

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(output_dir / "config.json", "w") as f:
        json.dump(cfg.__dict__, f, indent=2, default=str)

    # Stage 1: Data preparation (single GPU)
    print("\n=== Stage 1: Data Preparation ===")
    sequences, filtered_indices, token_map, all_losses, tokenizer = prepare_data(
        cfg, device="cuda:0"
    )

    # Stage 2: Similarity matrix
    print("\n=== Stage 2: Similarity Matrix ===")
    sim_path = output_dir / "similarity_matrix.npy"
    if sim_path.exists():
        print(f"  Loading cached similarity matrix from {sim_path}")
        sim_matrix = np.load(sim_path)
        tensor_norms = None
        param_names = None
        norms_path = output_dir / "tensor_norms.npy"
        if norms_path.exists():
            tensor_norms = np.load(norms_path)
            param_names = np.load(output_dir / "param_names.npy", allow_pickle=True).tolist()
    else:
        sim_matrix, tensor_norms, param_names = compute_similarity_matrix(
            cfg, sequences, filtered_indices, token_map
        )
        save_similarity(cfg, sim_matrix, tensor_norms, param_names)

    # Stage 3: Clustering
    print("\n=== Stage 3: Clustering ===")
    result = run_clustering(cfg, sim_matrix)

    # Stage 4: Analysis
    print("\n=== Stage 4: Analysis ===")
    analysis_results = run_analysis(
        cfg, result, sim_matrix,
        filtered_indices, token_map, sequences, tokenizer,
        tensor_norms=tensor_norms, param_names=param_names,
    )

    print("\n=== Done ===")
    print(f"Results saved to {cfg.output_dir}")


if __name__ == "__main__":
    main()
