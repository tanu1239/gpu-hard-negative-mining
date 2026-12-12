
# GPU-Accelerated Hard-Negative Mining for Contrastive Learning

Carnegie Mellon University — 15-418/618 Parallel Computer Architecture and Programming, Fall 2026

**Authors:** William Li (wl4) and Tanush Paradeshi (tparades)

[Project Website](https://tanu1239.github.io/gpu-hard-negative-mining/) | [Final Report](docs/final_report.pdf) | [Project Proposal](docs/proposal.md) | [Milestone Report](docs/milestone.md)

## Project Overview

Hard-negative mining is an operation used in contrastive learning and metric learning to identify challenging negative samples. Given a batch of query embeddings and a collection of candidate embeddings, the objective is to retrieve the top-k most similar candidates with different class labels for each query.

Our project accelerates this operation on GPUs through shared-memory tiling, register tiling, kernel fusion, parallel top-k selection, inverted file indexing, and INT8 Tensor Core-based pruning.

## Implementations

Our project consists of four primary implementations, along with several intermediate implementations developed while exploring different optimization strategies.

### 1. PyTorch Baseline

- [`baseline.py`](baseline.py) — Reference implementation using PyTorch matrix multiplication, label masking, and `torch.topk`. Used for performance comparisons.

### 2. Tiled Fused (Exact)

- [`tiled_fused.cu`](tiled_fused.cu) — Final optimized exact CUDA implementation. Combines shared-memory tiling, register tiling, candidate reuse, kernel fusion, and warp-level top-k selection to avoid materializing the full similarity matrix.

  **Optimization progression:**

  - Initial CUDA baseline:
    - [`naive.cu`](naive.cu) — Separate, unoptimized similarity computation and top-k selection kernels.

  - Similarity computation optimizations:
    - [`unshared_tiled.cu`](unshared_tiled.cu) — Initial tiled similarity computation without shared-memory reuse.
    - [`shared_tiled.cu`](shared_tiled.cu) — Shared-memory tiling to reduce redundant global-memory accesses.
    - [`registered_tiled.cu`](registered_tiled.cu) — Register tiling to increase data reuse and instruction-level parallelism.

  - Kernel fusion and parallel top-k selection:
    - [`naive_fused.cu`](naive_fused.cu) — Fused similarity computation and serial local top-k selection.
    - [`bitonic_fused.cu`](bitonic_fused.cu) — Fused implementation using bitonic top-k selection.
    - [`warp_fused.cu`](warp_fused.cu) — Fused implementation using warp-shuffle reductions for top-k selection.
    - [`tiled_bitonic_warp.cu`](tiled_bitonic_warp.cu) — Tiled similarity computation with warp-level bitonic selection and hierarchical merging.
    - [`tiled_warp_bitonic.cu`](tiled_warp_bitonic.cu) — Alternative tiled implementation exploring different combinations of warp-level and bitonic selection strategies.

### 3. Inverted File Index (Approximate)

- [`ivf.cu`](ivf.cu) — Final IVF implementation. Uses K-means clustering to partition candidate embeddings and restricts each query's search to its most promising clusters. Groups queries by cluster to improve candidate reuse.

  - [`ivf_tanush_naive.cu`](ivf_tanush_naive.cu) — Intermediate IVF implementation developed while exploring approximate hard-negative mining.

### 4. Quantized Pruning (Exact)

- [`ivf_quantized.cu`](ivf_quantized.cu) — Final quantized pruning implementation. Uses IVF to establish an initial similarity threshold, INT8 Tensor Core operations to eliminate candidates using conservative error bounds, and FP32 verification to retrieve the exact top-k candidates.

## Supporting Headers

- [`topk.cuh`](topk.cuh) — CUDA utilities for parallel top-k selection and merging partial results.
- [`quantized_topk.cuh`](quantized_topk.cuh) — Supporting CUDA routines for quantized pruning and top-k retrieval.
- [`args.h`](args.h) — Command-line argument handling and experiment configuration.
- [`dataset.h`](dataset.h) — Dataset loading and supporting data utilities.

## Preprocessing and Benchmarking

- [`prep.py`](prep.py) — Dataset preparation and preprocessing.
- [`bench.sh`](bench.sh) — Benchmarking script for evaluating implementations.

## Results and Documentation

- [`results/`](results/) — Experimental benchmark results.
- [`figures/`](figures/) — Figures generated from experimental results.
- [`docs/`](docs/) — Project website and project reports.
- [`report.tex`](report.tex) — LaTeX source for the project report.

For detailed explanations of the algorithms, optimization strategies, performance comparisons, scalability experiments, memory usage, and preprocessing costs, see our [Final Report](docs/final_report.pdf).

## References

1. Robinson et al. [Contrastive Learning with Hard Negative Samples](https://arxiv.org/abs/2010.04592). ICLR, 2021.
2. Shanbhag et al. [Efficient Top-K Query Processing on Massively Parallel Hardware](https://doi.org/10.1145/3183713.3183735). SIGMOD, 2018.
3. Johnson et al. [Billion-Scale Similarity Search with GPUs](https://arxiv.org/abs/1702.08734). IEEE Transactions on Big Data, 2021.
