#include <cuda_runtime.h>
#include "args.h"
#include "dataset.h"
#include "topk.cuh" // tiled_fused_kernel, merge_topk_kernel and their host helpers
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <utility>

// host side: setup, execute, benchmark, and verify
int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv, true); // true: accepts -f <prep.py dataset>

    printf("Tiled Fused CUDA Hard-Negative Mining\n");

    // random data by default, or the dataset given with -f (see dataset.h)
    const Dataset data = load_dataset(args);
    const int B = data.B;
    const int N = data.N;
    const int D = data.D;
    const int k = args.k;

    const int iterations = args.iterations;
    const int num_tiles = (N + TILE - 1) / TILE;

    // configurations this version can't handle
    require(D <= MAX_DIM, "D must be <= MAX_DIM (128)");
    require(k <= TILE, "k must be <= TILE (256)");
    require(num_tiles <= 65535, "N must be <= ~16.7M (tiles are on grid dimension y)");

    // host inputs
    const std::vector<float>& h_queries = data.queries;
    const std::vector<float>& h_candidates = data.candidates;
    const std::vector<int>& h_query_labels = data.query_labels;
    const std::vector<int>& h_candidate_labels = data.candidate_labels;

    // GPU pointers
    float *d_queries, *d_candidates, *d_topk_scores;
    int *d_query_labels, *d_candidate_labels;
    int *d_topk_indices;

    // allocate GPU memory
    CUDA_CHECK(cudaMalloc((void**)&d_queries, B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_candidates, N * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_topk_scores, B * k * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_query_labels, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_candidate_labels, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_topk_indices, B * k * sizeof(int)));

    // per-tile partial lists and merge buffers (see topk.cuh)
    FusedTopk work = alloc_fused_topk(B, N, D, k);

    // copy inputs from CPU to GPU
    CUDA_CHECK(cudaMemcpy(d_queries, h_queries.data(),
                          B * D * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_candidates, h_candidates.data(),
                          N * D * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_query_labels, h_query_labels.data(),
                          B * sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_candidate_labels, h_candidate_labels.data(),
                          N * sizeof(int), cudaMemcpyHostToDevice));

    // Execute both kernels: per-tile top-k, then merge stages (see topk.cuh)
    auto run = [&]() {
        run_fused_topk(work, d_queries, d_candidates, d_query_labels, d_candidate_labels,
                       d_topk_scores, d_topk_indices);
    };

    // Warm-up
    for (int i = 0; i < 20; i++) {
        run();
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark with CUDA events
    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; i++) {
        run();
    }

    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, end));

    printf("B=%d N=%d D=%d k=%d\n", B, N, D, k);
    printf("Average latency: %.4f ms\n", total_ms / iterations);

    // Copy outputs to CPU
    std::vector<float> h_scores(B * k);
    std::vector<int> h_indices(B * k);

    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_topk_scores,
                          B * k * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(h_indices.data(), d_topk_indices,
                          B * k * sizeof(int), cudaMemcpyDeviceToHost));

    // Print first query results
    printf("First query indices: ");
    for (int i = 0; i < k; i++) {
        printf("%d ", h_indices[i]);
    }
    printf("\n");

    printf("First query scores: ");
    for (int i = 0; i < k; i++) {
        printf("%.6f ", h_scores[i]);
    }
    printf("\n");

    // Basic correctness checks
    bool valid = true;

    for (int q = 0; q < B; q++) {
        for (int i = 0; i < k; i++) {
            int idx = h_indices[q * k + i];
            float score = h_scores[q * k + i];

            if (idx < 0 || idx >= N ||
                h_query_labels[q] == h_candidate_labels[idx]) {
                valid = false;
                break;
            }

            if (i > 0 && score > h_scores[q * k + i - 1]) {
                valid = false;
                break;
            }
        }
    }

    if (valid) {
        printf("Basic correctness checks: PASSED\n");
    } else {
        printf("Basic correctness checks: FAILED\n");
    }

    // CPU reference: compute all similarities and find exact top-k (checking to make sure it's correct)
    bool exact = true;

    for (int q = 0; q < B; q++) {
        std::vector<std::pair<float, int>> all_scores;

        for (int c = 0; c < N; c++) {
            if (h_query_labels[q] == h_candidate_labels[c])
                continue;

            float score = 0.0f;

            for (int d = 0; d < D; d++) {
                score += h_queries[q * D + d] *
                        h_candidates[c * D + d];
            }

            all_scores.push_back({score, c});
        }

        std::partial_sort(
            all_scores.begin(),
            all_scores.begin() + k,
            all_scores.end(),
            [](const auto& a, const auto& b) {
                return a.first > b.first;
            }
        );

        // Ties (e.g. duplicate vectors in real datasets) can come back in either order,
        // so a different index at the same rank is fine as long as it's a distinct,
        // valid negative whose true score matches the CPU's score at that rank.
        for (int j = 0; j < k; j++) {
            int gpu_idx = h_indices[q * k + j];
            float gpu_score = h_scores[q * k + j];

            float cpu_score = all_scores[j].first;
            int cpu_idx = all_scores[j].second;

            bool ok = std::fabs(gpu_score - cpu_score) <= 1e-4f;
            if (ok && gpu_idx != cpu_idx) {
                ok = gpu_idx >= 0 && gpu_idx < N &&
                     h_query_labels[q] != h_candidate_labels[gpu_idx];
                for (int m = 0; ok && m < j; m++)
                    ok = h_indices[q * k + m] != gpu_idx; // not returned twice
                if (ok) {
                    float true_score = 0.0f;
                    for (int d = 0; d < D; d++)
                        true_score += h_queries[q * D + d] * h_candidates[(size_t)gpu_idx * D + d];
                    ok = std::fabs(true_score - cpu_score) <= 1e-4f;
                }
            }

            if (!ok) {

                printf("Mismatch q=%d rank=%d: GPU (%d, %.6f), CPU (%d, %.6f)\n",
                    q, j, gpu_idx, gpu_score, cpu_idx, cpu_score);

                exact = false;
                break;
            }
        }
    }

    printf("Exact top-k correctness: %s\n", exact ? "PASSED" : "FAILED");

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));

    CUDA_CHECK(cudaFree(d_queries));
    CUDA_CHECK(cudaFree(d_candidates));
    CUDA_CHECK(cudaFree(d_topk_scores));
    CUDA_CHECK(cudaFree(d_query_labels));
    CUDA_CHECK(cudaFree(d_candidate_labels));
    CUDA_CHECK(cudaFree(d_topk_indices));
    free_fused_topk(work);

    if (valid) {
        return 0;
    }
    else return 1;
}