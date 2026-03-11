"""Profile the similarity computation with cProfile."""

import cProfile
import pstats
import torch
from config import Config
from data import prepare_data
from similarity import compute_similarity_matrix


def main():
    cfg = Config()
    cfg.max_tokens = 1000
    cfg.block_size = 250
    cfg.output_dir = "./results_profile"

    print("=== Data Preparation ===")
    sequences, filtered_indices, token_map, all_losses, tokenizer = prepare_data(
        cfg, device="cuda:0"
    )
    N = len(filtered_indices)
    print(f"Using {N} filtered tokens")

    # Free the data-stage model
    torch.cuda.empty_cache()

    print("\n=== Profiling Similarity ===")
    profiler = cProfile.Profile()
    profiler.enable()
    sim_matrix, tensor_norms, param_names = compute_similarity_matrix(
        cfg, sequences, filtered_indices, token_map
    )
    profiler.disable()

    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    print("\n=== Top 40 by cumulative time ===")
    stats.print_stats(40)

    stats.sort_stats('tottime')
    print("\n=== Top 40 by total time ===")
    stats.print_stats(40)


if __name__ == "__main__":
    main()
