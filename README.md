# Skill Discovery

Gradient-similarity pipeline for discovering token-level behavioral clusters in language models.

## Current Defaults

- Model: `EleutherAI/pythia-70m`
- Revision: `step58000`
- Similarity metric: `angular`
- Token selection: stream documents until exactly `max_tokens` valid tokens are found
- Token thinning: `token_skip=200`
- Exclusions: embeddings / unembedding and layer norms

## Main Pipeline

Run:

```bash
uv run python run_pipeline.py --gpu-ids 4,5,6,7 --output-dir ./results_run
```

Important CLI flags:

- `--model`
- `--model-revision`
- `--max-tokens`
- `--token-skip`
- `--block-size`
- `--gpu-ids`
- `--n-clusters ...`
- `--no-eigengap`

## Recent Changes

- `data.py` now streams documents and stops only after collecting exactly `max_tokens` valid tokens.
- `token_skip` keeps every `N`th valid token within each document.
- `similarity.py` supports configurable GPU subsets, exact tiled multi-GPU similarity, and explicit `dot` / `cosine` / `angular` outputs.
- Model `revision` is threaded through tokenizer/model loading.
- `analysis.py` now saves reordered similarity heatmaps for each spectral-sweep `k` under `spectral_sweep/heatmaps/`.

## Heatmaps

The main heatmap and spectral-sweep heatmaps:

- sort rows/columns by cluster labels
- draw cluster boundary lines
- use a nonlinear color normalization so differences around angular similarity `0.5-0.6` are easier to see

## Current Status

Successful run:

- `results_pythia70m_step58000_2k`

This completed on GPUs `4,5,6,7` with:

```bash
uv run python run_pipeline.py \
  --max-tokens 2000 \
  --gpu-ids 4,5,6,7 \
  --output-dir ./results_pythia70m_step58000_2k
```

Attempted run:

- `results_pythia70m_step58000_10k`

This failed in stage 2 with a CUDA OOM because GPUs `5-7` already had other jobs reserving substantial memory. The logged command was:

```bash
uv run python run_pipeline.py \
  --max-tokens 10000 \
  --gpu-ids 4,5,6,7 \
  --output-dir ./results_pythia70m_step58000_10k \
  --n-clusters 300 400 500 800 1000
```

The traceback is in:

- `results_pythia70m_step58000_10k/run.log`

The failure point was an OOM in `similarity.py` with `block_size=250`.

## Recommended Next Step

Retry the 10k run with a smaller block size on cleaner GPUs, for example:

```bash
uv run python run_pipeline.py \
  --max-tokens 10000 \
  --block-size 125 \
  --gpu-ids 4,5,6,7 \
  --output-dir ./results_pythia70m_step58000_10k_b125 \
  --n-clusters 300 400 500 800 1000
```
