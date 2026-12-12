

---
layout: default
title: Final Report
permalink: /final.html
---

<div class="eyebrow">Final Project Report · December 2026</div>

# Final Report

**GPU-Accelerated Hard-Negative Mining for Contrastive Learning**

William Li (wl4) · Tanush Paradeshi (tparades)

<a class="button" href="{{ '/final_report.pdf' | relative_url }}">View Full Report (PDF) ↗</a>
<a class="button" href="https://github.com/tanu1239/gpu-hard-negative-mining">Source Code ↗</a>

## Abstract

Hard-negative mining is an important operation in contrastive and metric learning that identifies the most similar candidates belonging to a different class from each query. Conventional implementations compute all query-candidate similarities and materialize the entire similarity matrix before performing top-k selection, resulting in substantial computational and memory costs.

We developed a series of optimized CUDA implementations that exploit shared-memory tiling, register reuse, kernel fusion, parallel top-k selection, approximate search, and INT8 Tensor Core operations.

Our final implementations demonstrate that both memory-efficient exact search and quantization-based pruning can substantially outperform a conventional PyTorch mining pipeline.

## Final Implementations

### Tiled Fused

Our optimized exact implementation partitions similarity computation into tiles of 32 queries and 256 candidates.

Shared-memory and register tiling increase embedding reuse, while kernel fusion avoids writing the full similarity matrix to global memory. Warp-level reductions select the top-k candidates within each tile, and a hierarchical parallel merge produces the exact global top-k.

### Inverted File Index (IVF)

We cluster candidate embeddings using K-means during preprocessing and restrict each query's search to its nearest clusters.

Queries probing the same cluster are grouped together to improve candidate reuse. This reduces computational work, with a trade-off between retrieval accuracy and mining latency.

### Quantized Pruning

Our final approach uses IVF to establish a lower bound on the true kth-best similarity for each query.

We quantize query and candidate embeddings from FP32 to INT8 and use Tensor Cores to rapidly compute approximate similarities. Quantization-error bounds allow us to eliminate candidates that cannot enter the true top-k.

Surviving candidates are compacted into sparse buffers, verified in FP32, and passed to a final parallel top-k kernel. Queries that exceed the survivor buffer capacity fall back to exhaustive FP32 search.

## Experimental Setup

All experiments were conducted on NVIDIA GeForce RTX 2080 GPUs using CMU's GHC machines.

| Dataset | Candidate Count | Embedding Dimension |
|---|---:|---:|
| Random | 100,000 | 128 |
| GloVe | 1,183,514 | 100 |
| SIFT | 1,000,000 | 128 |

Our standard benchmark configuration uses 32 queries per batch and retrieves 10 hard negatives per query. We perform 20 warm-up iterations and 100 timed iterations using CUDA events.

We evaluate mining latency, speedup, throughput, retrieval accuracy, memory usage, scalability, and preprocessing amortization.

## Key Results

| Implementation | Random Speedup | GloVe Speedup | SIFT Speedup |
|---|---:|---:|---:|
| Tiled Fused | 1.39× | 1.61× | 1.29× |
| Quantized Pruning | 3.27× | 10.89× | 10.88× |

Speedups are measured relative to PyTorch and exclude one-time preprocessing costs.

Quantized Pruning achieved measured Recall@k of 1.0 across all three datasets under the standard benchmark configuration.

## Preprocessing and Amortization

Tiled Fused requires no expensive index construction, making it attractive for smaller workloads and frequently changing candidate embeddings.

IVF and Quantized Pruning introduce preprocessing costs through clustering, candidate reordering, and, in the quantized implementation, candidate quantization.

These costs can be amortized when many queries are processed against a fixed candidate dataset.

## Limitations and Future Work

- IVF performance depends on the underlying embedding distribution and cluster configuration.
- Quantized Pruning can experience survivor buffer overflow when the initial pruning threshold is insufficient.
- Large clusters and embedding dimensions introduce shared-memory and kernel configuration constraints.
- Index construction costs limit the benefits of indexed methods for frequently changing candidate embeddings.
- Future work includes adaptive cluster selection, improved sparse buffer management, faster index construction, and multi-GPU support.

## Conclusion

Our results demonstrate that optimizing both similarity computation and top-k selection can substantially improve GPU hard-negative mining performance.

Tiled Fused provides an immediately beneficial exact implementation without expensive preprocessing. IVF reduces search work through approximation, while Quantized Pruning combines efficient INT8 screening with FP32 verification to achieve significantly larger mining speedups while maintaining retrieval accuracy in our evaluated workloads.

The full report contains our complete implementation details, optimization progression, parameter sweeps, profiling breakdowns, scalability experiments, and amortization analysis.

<a class="button" href="{{ '/final_report.pdf' | relative_url }}">Read the Complete Final Report (PDF) ↗</a>


## References

1. Robinson, J., Chuang, C.-Y., Sra, S., & Jegelka, S. (2021). [Contrastive Learning with Hard Negative Samples](https://arxiv.org/abs/2010.04592). International Conference on Learning Representations (ICLR).

2. Shanbhag, A., Pirk, H., & Madden, S. (2018). [Efficient Top-K Query Processing on Massively Parallel Hardware](https://doi.org/10.1145/3183713.3183735). ACM SIGMOD International Conference on Management of Data.

3. Johnson, J., Douze, M., & Jégou, H. (2021). [Billion-Scale Similarity Search with GPUs](https://arxiv.org/abs/1702.08734). IEEE Transactions on Big Data.


---

[← Back to Project Overview]({{ '/' | relative_url }})


