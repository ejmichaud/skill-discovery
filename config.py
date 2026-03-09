from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Config:
    # Model
    model_name: str = "Qwen/Qwen3-0.6B"
    dtype: str = "bfloat16"

    # Data
    dataset: str = "monology/pile-uncopyrighted"
    dataset_split: str = "train"
    max_tokens: int = 50_000
    max_seq_len: int = 1024

    # Filtering
    loss_threshold: float = 0.1
    filter_induction: bool = True

    # Similarity (gradient computation folded in)
    exclude_embedding: bool = True
    exclude_layernorm: bool = True
    save_tensor_norms: bool = True
    block_size: int = 250

    # Clustering
    clustering_method: str = "spectral"  # spectral | hdbscan | hierarchical
    n_clusters_range: Tuple[int, int] = (10, 500)
    n_clusters_list: Optional[List[int]] = None  # explicit list overrides range/eigengap
    eigengap: bool = True

    # Output
    output_dir: str = "./results"
