

---
layout: default
title: Home
permalink: /
---

<div class="hero">
    <div class="eyebrow">Carnegie Mellon University · Fall 2026</div>
    <h1>GPU-Accelerated Hard-Negative Mining for Contrastive Learning</h1>
    <p class="subtitle">15-418/618: Parallel Computer Architecture and Programming</p>
    <p><strong>William Li (wl4) · Tanush Paradeshi (tparades)</strong></p>
    <a class="button" href="{{ '/final.html' | relative_url }}">Final Report</a>
    <a class="button" href="https://github.com/tanu1239/gpu-hard-negative-mining">Source Code</a>
</div>

<div class="stats">
    <div class="stat">
        <strong>10.89×</strong>
        <span>Maximum mining speedup over PyTorch</span>
    </div>
    <div class="stat">
        <strong>100%</strong>
        <span>Measured recall with quantized pruning</span>
    </div>
    <div class="stat">
        <strong>1.18M</strong>
        <span>Candidate embeddings in our largest dataset</span>
    </div>
</div>

## Project Overview

Hard-negative mining is an important operation in contrastive and metric learning. Given a batch of query embeddings and a collection of candidate embeddings, the objective is to identify the most similar candidates belonging to a different class from each query.

Conventional implementations compute and materialize the entire query-candidate similarity matrix before performing label masking and top-k selection. This introduces substantial computational cost and global memory traffic as the candidate set grows.

Our project explores GPU acceleration of hard-negative mining through CUDA kernel optimization, memory tiling, kernel fusion, approximate search, and quantized candidate pruning.

## Our Approach

### Tiled Fused

An exact CUDA implementation combining shared-memory tiling, register tiling, fused similarity computation, warp-level top-k selection, and hierarchical merging. This avoids materializing the full similarity matrix while achieving up to 1.61× speedup over PyTorch.

### Inverted File Index (IVF)

An approximate search implementation that clusters candidate embeddings using K-means and restricts each query's search to its nearest clusters. This reduces computational work at the expense of potential retrieval accuracy loss.

### Quantized Pruning

A search approach that combines IVF-based threshold generation with INT8 Tensor Core screening. Candidates that cannot enter the true top-k are eliminated using quantization-error bounds, while surviving candidates are verified in FP32.

Our implementation achieves up to 10.89× mining speedup over PyTorch with measured recall of 1.0 across all three evaluated datasets.

## Project Documentation

<div class="cards">
    <a class="project-card" href="{{ '/proposal.html' | relative_url }}">
        <strong>Project Proposal →</strong>
        <p>Initial motivation, technical approach, goals, and project schedule.</p>
    </a>
    <a class="project-card" href="{{ '/milestone.html' | relative_url }}">
        <strong>Milestone Report →</strong>
        <p>Implementation progress, preliminary benchmarks, and revised plans.</p>
    </a>
    <a class="project-card" href="{{ '/final.html' | relative_url }}">
        <strong>Final Report →</strong>
        <p>Final implementations, experimental evaluation, and conclusions.</p>
    </a>
</div>
