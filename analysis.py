"""Analysis: cluster inspection, frequency distributions, visualizations."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from collections import Counter
from scipy.optimize import curve_fit
from clustering import ClusterResult
from config import Config


def cluster_frequencies(result: ClusterResult):
    """Compute rank-ordered cluster frequencies (excluding noise label -1)."""
    counts = Counter(result.labels)
    counts.pop(-1, None)  # remove noise if present
    freqs = sorted(counts.values(), reverse=True)
    return np.array(freqs)


def fit_power_law(frequencies):
    """Fit power law f(rank) = C * rank^(-alpha) via log-log linear regression.

    Returns:
        alpha: power law exponent
        C: coefficient
        r_squared: goodness of fit
    """
    ranks = np.arange(1, len(frequencies) + 1, dtype=np.float64)
    log_ranks = np.log(ranks)
    log_freqs = np.log(frequencies.astype(np.float64))

    # Linear regression in log-log space
    coeffs = np.polyfit(log_ranks, log_freqs, 1)
    alpha = -coeffs[0]
    C = np.exp(coeffs[1])

    # R-squared
    predicted = coeffs[0] * log_ranks + coeffs[1]
    ss_res = np.sum((log_freqs - predicted) ** 2)
    ss_tot = np.sum((log_freqs - np.mean(log_freqs)) ** 2)
    r_squared = 1 - ss_res / ss_tot

    return alpha, C, r_squared


def inspect_clusters(result: ClusterResult, filtered_indices, token_map,
                     sequences, tokenizer, n_samples=10):
    """Print sample tokens from each cluster for manual inspection."""
    labels = result.labels
    unique_labels = sorted(set(labels) - {-1})

    cluster_info = []
    for label in unique_labels:
        member_indices = np.where(labels == label)[0]
        n_members = len(member_indices)

        # Sample tokens
        sample_indices = member_indices[:n_samples]
        samples = []
        for idx in sample_indices:
            flat_idx = filtered_indices[idx]
            seq_idx, token_pos = int(token_map[flat_idx, 0]), int(token_map[flat_idx, 1])
            input_ids = sequences[seq_idx]

            # Show context window around the predicted token
            ctx_start = max(0, token_pos - 10)
            ctx_end = min(len(input_ids), token_pos + 5)
            context_ids = input_ids[ctx_start:ctx_end]
            context_text = tokenizer.decode(context_ids)

            predicted_token = tokenizer.decode(input_ids[token_pos:token_pos+1])
            samples.append({
                "context": context_text,
                "predicted_token": predicted_token,
                "token_pos": token_pos,
            })

        cluster_info.append({
            "label": label,
            "n_members": n_members,
            "samples": samples,
        })

    return cluster_info


def analyze_tensor_norms(result: ClusterResult, tensor_norms, param_names):
    """Analyze per-tensor gradient norms within each cluster.

    Returns dict mapping cluster label -> mean norm profile across tensors.
    """
    if tensor_norms is None:
        return {}

    labels = result.labels
    unique_labels = sorted(set(labels) - {-1})

    profiles = {}
    for label in unique_labels:
        member_mask = labels == label
        mean_norms = tensor_norms[member_mask].mean(axis=0)
        profiles[label] = mean_norms

    return profiles


def plot_rank_frequency(frequencies, alpha, C, r_squared, output_path):
    """Plot rank-frequency distribution with power-law fit."""
    ranks = np.arange(1, len(frequencies) + 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(ranks, frequencies, s=10, alpha=0.7, label="Cluster frequencies")
    ax.plot(ranks, C * ranks ** (-alpha), "r-",
            label=f"Power law fit: α={alpha:.2f}, R²={r_squared:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Rank")
    ax.set_ylabel("Frequency (# tokens)")
    ax.set_title("Cluster Rank-Frequency Distribution")
    ax.legend()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def similarity_color_norm():
    """Nonlinear color normalization that expands the 0.5-0.6 angular-similarity band."""
    x = np.array([0.0, 0.35, 0.5, 0.6, 0.75, 1.0], dtype=np.float64)
    y = np.array([0.0, 0.15, 0.42, 0.68, 0.86, 1.0], dtype=np.float64)

    def forward(values):
        values = np.asarray(values, dtype=np.float64)
        return np.interp(values, x, y)

    def inverse(values):
        values = np.asarray(values, dtype=np.float64)
        return np.interp(values, y, x)

    return mcolors.FuncNorm((forward, inverse), vmin=0.0, vmax=1.0)


def sort_order_and_boundaries(labels):
    """Return cluster-sorted order and boundary indices for plotting block structure."""
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    boundary_positions = np.where(np.diff(sorted_labels) != 0)[0] + 1
    return order, boundary_positions


def plot_similarity_heatmap(sim_matrix, labels, output_path):
    """Plot similarity matrix sorted by cluster assignment."""
    order, boundary_positions = sort_order_and_boundaries(labels)
    sorted_sim = sim_matrix[np.ix_(order, order)]

    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(
        sorted_sim,
        cmap="magma",
        norm=similarity_color_norm(),
        aspect="equal",
        interpolation="nearest",
    )
    ax.set_title("Similarity Matrix (sorted by cluster)")
    ax.set_xticks([])
    ax.set_yticks([])
    for boundary in boundary_positions:
        ax.axhline(boundary - 0.5, color="white", linewidth=0.35, alpha=0.5)
        ax.axvline(boundary - 0.5, color="white", linewidth=0.35, alpha=0.5)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_tensor_norm_profiles(profiles, param_names, output_path, top_k_clusters=10):
    """Plot per-tensor norm profiles for top clusters."""
    fig, ax = plt.subplots(figsize=(14, 6))

    sorted_labels = sorted(profiles.keys(),
                          key=lambda l: -len(np.where(np.array(list(profiles.keys())) == l)[0]))
    for label in list(sorted_labels)[:top_k_clusters]:
        ax.plot(profiles[label], label=f"Cluster {label}", alpha=0.7)

    ax.set_xlabel("Parameter tensor index")
    ax.set_ylabel("Mean gradient norm")
    ax.set_title("Per-tensor Gradient Norm Profiles by Cluster")
    ax.legend(fontsize=8)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_analysis(cfg: Config, result: ClusterResult, sim_matrix,
                 filtered_indices, token_map, sequences, tokenizer,
                 tensor_norms=None, param_names=None):
    """Full analysis pipeline."""
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Frequency analysis
    freqs = cluster_frequencies(result)
    alpha, C, r_squared = fit_power_law(freqs)
    print(f"\nPower law fit: α={alpha:.3f}, C={C:.1f}, R²={r_squared:.3f}")
    print(f"Number of clusters: {result.n_clusters}")
    print(f"Cluster sizes: min={freqs.min()}, max={freqs.max()}, median={np.median(freqs):.0f}")

    # Plots
    plot_rank_frequency(freqs, alpha, C, r_squared, output_dir / "rank_frequency.png")
    print(f"Saved rank-frequency plot")

    plot_similarity_heatmap(sim_matrix, result.labels, output_dir / "similarity_heatmap.png")
    print(f"Saved similarity heatmap")

    if result.method == "spectral_sweep":
        sweep_dir = output_dir / "spectral_sweep"
        heatmap_dir = sweep_dir / "heatmaps"
        labels_dir = sweep_dir / "labels"
        heatmap_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        for k in result.metadata["k_values"]:
            k_int = int(k)
            labels = result.metadata["all_labels"][k_int]
            np.save(labels_dir / f"cluster_labels_k{k_int}.npy", labels)
            plot_similarity_heatmap(
                sim_matrix,
                labels,
                heatmap_dir / f"similarity_heatmap_k{k_int}.png",
            )
        print(f"Saved spectral-sweep heatmaps and labels")

    # Tensor norm analysis
    if tensor_norms is not None and param_names is not None:
        profiles = analyze_tensor_norms(result, tensor_norms, param_names)
        plot_tensor_norm_profiles(profiles, param_names, output_dir / "tensor_norm_profiles.png")
        print(f"Saved tensor norm profiles")

    # Cluster inspection
    cluster_info = inspect_clusters(
        result, filtered_indices, token_map, sequences, tokenizer, n_samples=5
    )

    # Print top clusters
    sorted_info = sorted(cluster_info, key=lambda x: -x["n_members"])
    print(f"\nTop 10 clusters:")
    for info in sorted_info[:10]:
        print(f"\n  Cluster {info['label']} ({info['n_members']} tokens):")
        for s in info["samples"][:3]:
            ctx = s["context"].replace("\n", "\\n")[:80]
            print(f"    ...{ctx}... → [{s['predicted_token']}]")

    # Save results
    np.save(output_dir / "cluster_labels.npy", result.labels)
    np.save(output_dir / "cluster_frequencies.npy", freqs)
    print(f"\nSaved cluster labels and frequencies to {output_dir}")

    return {
        "alpha": alpha,
        "r_squared": r_squared,
        "frequencies": freqs,
        "cluster_info": cluster_info,
    }
