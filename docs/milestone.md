

---
layout: default
title: Milestone Report
permalink: /milestone.html
---

<div class="eyebrow">Project Checkpoint · November 2026</div>

# Milestone Report

**GPU-Accelerated Hard-Negative Mining for Contrastive Learning**

William Li (wl4) · Tanush Paradeshi (tparades)

[← Back to Project Overview]({{ '/' | relative_url }})

## Work Completed

We are slightly ahead of our original schedule. Our baselines and tiled similarity kernels are complete, along with the fused similarity and top-k kernels originally planned for week three.

### Implementation Timeline

- **November 16–18:** Built the PyTorch reference pipeline and a naive CUDA implementation with separate similarity and top-k kernels.
- **November 19–20:** Implemented three versions of the similarity kernel, improving total runtime from 28.7 ms to 18.7 ms. Built fused kernels using serial scan, bitonic sorting, and warp-shuffle reduction, followed by a global merge.
- **November 21:** Implemented an updated fused kernel where eight queries per block share each candidate tile through shared memory, with coalesced loads.
- **November 22:** Parallelized the merge kernel using a block-wide warp-shuffle reduction, bringing total runtime to approximately 1.16 ms.
- **November 23:** Implemented warp-level bitonic top-k selection and hierarchical bitonic merging, reducing synchronization overhead and addressing the original merge kernel's shared-memory scaling limitation. Preliminary benchmarks showed that bitonic selection can outperform warp-based selection for larger k.

## Completed Implementations

| Implementation | Description |
|---|---|
| PyTorch | Reference implementation using matrix multiplication, label masking, and torch.topk. |
| Naive | Separate CUDA similarity and top-k kernels, storing the full similarity matrix in global memory. |
| Unshared Tiled | Partitions similarity computation into candidate tiles without shared-memory query reuse. |
| Shared Tiled | Loads query embeddings into shared memory to reduce redundant global memory accesses. |
| Register Tiled | Computes multiple similarities per thread using register accumulators and data reuse. |
| Naive Fused | Fuses similarity computation and serial local top-k selection, followed by a global merge. |
| Bitonic Fused | Uses bitonic sorting and merging for local top-k selection. |
| Warp Fused | Uses warp-shuffle reductions for local top-k selection, followed by a global merge. |
| Tiled Fused | Processes multiple queries per block, reuses candidate embeddings through shared memory, and parallelizes the global merge. |
| Tiled Bitonic Warp | Combines tiled similarity computation with warp-level bitonic selection and hierarchical bitonic merging. |

## Preliminary Results

Measurements were collected on an NVIDIA GeForce RTX 2080 with B = 32, N = 100,000, D = 128, and k = 10. Results represent the best of three runs, each averaging 100 iterations.

| Implementation | Runtime (ms) |
|---|---:|
| Naive | 28.87 |
| Unshared Tiled | 28.71 |
| Shared Tiled | 22.86 |
| Register Tiled | 18.66 |
| Naive Fused | 14.06 |
| Bitonic Fused | 14.22 |
| Warp Fused | 14.38 |
| Tiled Fused | 1.15 |
| PyTorch | 0.67 |

### Warp-Level Bitonic Selection and Hierarchical Merge

| N | k | Tiled Fused (ms) | Tiled Bitonic Warp (ms) |
|---:|---:|---:|---:|
| 10,000 | 8 | 0.1443 | 0.1657 |
| 10,000 | 32 | 0.1800 | 0.1787 |
| 48,000 | 32 | 0.6846 | 0.6511 |

At the checkpoint, our best kernel was approximately 25× faster than naive CUDA. Tiled Fused also stored approximately 1 MB of partial results instead of the full 12.8 MB similarity matrix.

The bitonic implementation showed promising results for larger k, although it was slower for smaller k.

## Revised Plan of Work

| Dates | Planned Work |
|---|---|
| November 23–25 | Make B, N, D, and k configurable in all implementations (William). Combine different selection methods with the faster similarity computation (Tanush). |
| November 26–29 | Implement a multi-stage merge to address shared-memory scaling limitations (Tanush). |
| November 30–December 2 | Increase candidate reuse through more queries per block and register tiling (William). Compare work partitioning strategies (Tanush). |
| December 3–6 | Continue optimizing the fused kernel (William). Match or outperform PyTorch and measure peak GPU memory usage (both). |
| December 7–9 | Run parameter sweeps over B, N, D, and k, including profiling analysis (both). |
| December 10–13 | Complete the final report and presentation poster (both). |

### Additional Goals

- Implement a shared pruning threshold, where each query maintains a running kth-best score updated atomically by thread blocks.
- Investigate selection methods that support larger values of k.
- Benchmark on embeddings from pretrained models.

### Work Distribution

- **William:** Continue optimizing the fused kernel and investigate the pruning threshold.
- **Tanush:** Investigate selection methods, work partitioning, and pretrained embeddings.
- **Both:** Final profiling, report, and poster.

## Planned Poster Session Deliverables

- Graphs comparing CUDA and PyTorch runtime, speedup, and peak GPU memory usage across different workload configurations.
- Comparisons of top-k selection and merging strategies, including execution-time breakdowns.
- Stretch goal: a live demonstration of contrastive learning with a neural network using our optimized CUDA implementation.

## Progress Toward Goals

We still expect to complete our main deliverables. The baselines, tiled kernels, and a working fused kernel are complete.

Our remaining objectives are to:

- Support larger problem sizes and k values through multi-stage merging.
- Match or outperform PyTorch on selected workloads.
- Measure runtime and peak memory across B, N, D, and k.
- Compare selection methods and profile individual pipeline stages.

## Remaining Challenges

### Matching PyTorch Performance

Our main challenge is identifying workloads where our CUDA implementation can match or outperform PyTorch. We plan to benchmark across different B, N, D, and k values, particularly larger k and N, where top-k selection and intermediate memory usage become more significant relative to matrix multiplication.

We will also experiment with processing more queries per block and register tiling to increase candidate reuse and reduce global memory traffic.

### Scaling Exact Top-k Selection

Our original merge kernel stores all per-tile top-k candidates in shared memory, limiting the problem sizes it can handle.

We have implemented a hierarchical bitonic merge that avoids this limitation for larger N, but it requires multiple kernel launches and currently supports only k ≤ 32.

We plan to investigate multi-warp bitonic selection, cross-warp communication through shared memory, and combining multiple merge stages within a single kernel launch.

### Reducing Computational Work

We are considering two approaches:

- Maintaining a shared top-k pruning threshold for each query, updated atomically as better candidates are found, allowing tiles to skip candidates that cannot enter the current top-k.
- Exploring approximate hard-negative mining using an inverted file index (IVF), clustering candidate embeddings and searching only the most relevant clusters. We would evaluate both runtime and recall of the true top-k negatives.

### Comparing Selection and Merge Strategies

Our preliminary results show that bitonic selection with hierarchical merging is faster at N = 48,000 and k = 32, but slower at N = 10,000 and k = 8.

We plan to benchmark warp-based and bitonic selection with the same final merge kernel, separately profile the merge stages, and identify the conditions under which each approach performs best.

---

[← Back to Project Overview]({{ '/' | relative_url }})
