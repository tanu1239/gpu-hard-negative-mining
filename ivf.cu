#include <cuda_runtime.h>
#include "args.h"
#include "dataset.h"
#include "topk.cuh" // tiled_fused_kernel, merge_topk_kernel and their host helpers
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

#define SCAN_THREADS 256
#define SCAN_WARPS (SCAN_THREADS / WARP_SIZE) // 8 warps
#define CANDS_PER_WARP 4 // candidates each warp scores per loop iteration (loads in flight together)

// One block per (chosen cluster j, query q): grid (nprobe, B). Remember nprobe = number of clusters IVF searchers through.
// Scores every member of the cluster against the query, then keeps the top k.
// Output list (q * nprobe + j) holds k (score, candidate row) pairs, best first
__global__ void ivf_scan_kernel(
    const float* queries,
    const float* candidates, // sorted by cluster from preprocessing
    const int* query_labels,
    const int* candidate_labels,
    const int* offsets, // cluster c owns rows [offsets[c], offsets[c+1])
    const int* probe_ids, // B x nprobe chosen clusters (from step 1)
    float* partial_scores, // B x nprobe lists of k
    int* partial_indices,
    int D, int nprobe, int k, int max_cluster
) {
    extern __shared__ __align__(16) unsigned char smem[]; // 16-byte aligned for float4 reads of s_query
    float* s_query = (float*)smem; // the query vector (128 numbers)
    float* s_scores = s_query + D; // one score per cluster member
    int* s_indices = (int*)(s_scores + max_cluster);  // each member's row number

    __shared__ float warp_best[SCAN_WARPS];
    __shared__ int warp_pos[SCAN_WARPS];

    int j = blockIdx.x; // which of this query's chosen clusters
    int q = blockIdx.y; // which query
    int tid = threadIdx.x;
    int warp = tid / WARP_SIZE; // Each warp does 4 candidates at a time (but covers the entire query)
    int lane = tid % WARP_SIZE; //32 lanes (one thread handles 4 query dimensions, but new 4 candidate numbers every time); multiples to 128 dimensions = 1 query vector per warp
    // Note that each lane works on the same dimensions per candidate
    int cluster = probe_ids[q * nprobe + j];
    int start = offsets[cluster];
    int size = offsets[cluster + 1] - start;
    int qlabel = query_labels[q];

    for (int d = tid; d < D; d += blockDim.x){
        s_query[d] = queries[(size_t)q * D + d]; //copying query into shared memory
    }
    __syncthreads();

    // Score every member. Each warp scores CANDS_PER_WARP candidates per iteration:
    // warp 0 first takes candidates 0-3, then 32-35 ... Each lane covers 4 dimensions with one float4 load, 
    // so a warp reads a whole 128 dim row in one coalesced instruction (all addresses sit next to each other). 
    // All CANDS_PER_WARP loads are issued before any math, so they're in flight together instead of one at a time.

    // each lane keeps its 4 query numbers (dimensions) in registers for the whole loop
    const float4 q4 = (lane * 4 < D) ? reinterpret_cast<const float4*>(s_query)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);

    for (int base = warp * CANDS_PER_WARP; base < size; base += SCAN_WARPS * CANDS_PER_WARP) {
        // base = first of this warp's 4 candidates

        // loads, for each warp's 4 candidates, this lane's four numbers
        float4 c4[CANDS_PER_WARP];
        #pragma unroll
        for (int u = 0; u < CANDS_PER_WARP; u++) {
            int i = base + u;
            c4[u] = (i < size && lane * 4 < D) ? reinterpret_cast<const float4*>(candidates + (size_t)(start + i) * D)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        }

        // this lane's piece of each dot product
        float partial[CANDS_PER_WARP];
        #pragma unroll
        for (int u = 0; u < CANDS_PER_WARP; u++) {
            partial[u] = q4.x * c4[u].x + q4.y * c4[u].y + q4.z * c4[u].z + q4.w * c4[u].w;
        }

        // add up the 32 lanes' pieces, for all the candidates at once
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            #pragma unroll
            for (int u = 0; u < CANDS_PER_WARP; u++) {
                partial[u] += __shfl_xor_sync(FULL_MASK, partial[u], offset);
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int u = 0; u < CANDS_PER_WARP; u++) {
                int i = base + u;
                if (i < size) {
                    int row = start + i;
                    // same-label candidates are not negatives
                    s_scores[i] = (candidate_labels[row] != qlabel) ? partial[u] : -INFINITY;
                    s_indices[i] = row;
                }
            }
        }
    }
    __syncthreads();

    // We keep the top k highest of all the scores left in shared memory (writes them as this clusters top 10)
    for (int r = 0; r < k; r++) {
        // each thread's best over its positions
        float best = -INFINITY;
        int best_pos = -1;
        for (int i = tid; i < size; i += blockDim.x) {
            if (s_scores[i] > best) {
                best = s_scores[i];
                best_pos = i;
            }
        }
        // best within each warp
        for (int offset = 16; offset > 0; offset /= 2) {
            float other_score = __shfl_down_sync(FULL_MASK, best, offset);
            int other_pos = __shfl_down_sync(FULL_MASK, best_pos, offset);
            if (other_score > best) {
                best = other_score;
                best_pos = other_pos;
            }
        }
        if (lane == 0) {
            warp_best[warp] = best;
            warp_pos[warp] = best_pos;
        }
        __syncthreads();

        // warp 0 picks the best of the warp winners, records it, and removes it
        if (warp == 0) {
            best = (lane < SCAN_WARPS) ? warp_best[lane] : -INFINITY;
            best_pos = (lane < SCAN_WARPS) ? warp_pos[lane] : -1;
            for (int offset = 16; offset > 0; offset /= 2) {
                float other_score = __shfl_down_sync(FULL_MASK, best, offset);
                int other_pos = __shfl_down_sync(FULL_MASK, best_pos, offset);
                if (other_score > best) {
                    best = other_score;
                    best_pos = other_pos;
                }
            }
            if (lane == 0) {
                bool found = (best_pos >= 0 && best != -INFINITY);
                int out = (q * nprobe + j) * k + r;
                partial_scores[out] = best;
                partial_indices[out] = found ? s_indices[best_pos] : -1;
                if (found) s_scores[best_pos] = -INFINITY;
            }
        }
        __syncthreads(); // everyone sees the removal
    }
}

// Average time of fn() over `iterations` runs, in ms.
template <typename F>
static float time_ms(F fn, int iterations) {
    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; i++) fn();
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total, start, end));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
    return total / iterations;
}

// host side: setup, execute, benchmark, and verify
int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv, true); // true: accepts -f <prep.py dataset>

    printf("IVF CUDA Hard-Negative Mining\n");

    const Dataset data = load_dataset(args);
    const int B = data.B;
    const int N = data.N;
    const int D = data.D;
    const int C = data.C;
    const int k = args.k;
    const int nprobe = args.nprobe;
    const int iterations = args.iterations;

    // configurations this version can't handle
    require(C > 0, "ivf needs a clustered dataset (-f <directory written by prep.py>)");
    require(D <= MAX_DIM, "D must be <= MAX_DIM (128)");
    require(D % 4 == 0, "D must be a multiple of 4 (the scan reads float4s)");
    require(k <= TILE, "k must be <= TILE (256)");
    require(nprobe <= C, "nprobe must be <= the number of clusters");
    require(nprobe <= TILE, "nprobe must be <= 256 (clusters are chosen with tiled_fused's top-k)");

    // shared memory for the scan kernel is sized by the largest cluster
    int max_cluster = 0;
    for (int c = 0; c < C; c++)
        max_cluster = std::max(max_cluster, data.offsets[c + 1] - data.offsets[c]);
    const size_t scan_smem = (size_t)D * sizeof(float) + (size_t)max_cluster * (sizeof(float) + sizeof(int));
    require(scan_smem <= 47 * 1024, "largest cluster doesn't fit in shared memory (use more clusters)");

    // centroids get label -1, which never equals a query's label, so no centroid is masked
    std::vector<int> h_centroid_labels(C, -1);

    // GPU pointers
    float *d_queries, *d_candidates, *d_centroids;
    int *d_query_labels, *d_candidate_labels, *d_centroid_labels, *d_offsets;
    float *d_probe_scores, *d_scan_scores, *d_topk_scores;
    int *d_probe_ids, *d_scan_indices, *d_topk_indices;

    // allocate GPU memory
    CUDA_CHECK(cudaMalloc((void**)&d_queries, (size_t)B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_candidates, (size_t)N * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_centroids, (size_t)C * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_query_labels, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_candidate_labels, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_centroid_labels, C * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_offsets, (C + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_probe_scores, (size_t)B * nprobe * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_probe_ids, (size_t)B * nprobe * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_scan_scores, (size_t)B * nprobe * k * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_scan_indices, (size_t)B * nprobe * k * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_topk_scores, (size_t)B * k * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_topk_indices, (size_t)B * k * sizeof(int)));

    // step 1 workspace: top-nprobe centroids per query, via the brute-force pipeline
    FusedTopk probe_work = alloc_fused_topk(B, C, D, nprobe);
    // step 3 workspace: merge nprobe lists per query
    MergeBuffers final_merge = alloc_merge_buffers(B, nprobe, k);

    // copy inputs from CPU to GPU
    CUDA_CHECK(cudaMemcpy(d_queries, data.queries.data(), (size_t)B * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_candidates, data.candidates.data(), (size_t)N * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroids, data.centroids.data(), (size_t)C * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_query_labels, data.query_labels.data(), B * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_candidate_labels, data.candidate_labels.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroid_labels, h_centroid_labels.data(), C * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offsets, data.offsets.data(), (C + 1) * sizeof(int), cudaMemcpyHostToDevice));

    // the three steps
    auto choose_clusters = [&]() {
        run_fused_topk(probe_work, d_queries, d_centroids, d_query_labels, d_centroid_labels,
                       d_probe_scores, d_probe_ids);
    };
    auto scan = [&]() {
        ivf_scan_kernel<<<dim3(nprobe, B), SCAN_THREADS, scan_smem>>>(
            d_queries, d_candidates, d_query_labels, d_candidate_labels,
            d_offsets, d_probe_ids, d_scan_scores, d_scan_indices,
            D, nprobe, k, max_cluster
        );
        CUDA_CHECK(cudaGetLastError());
    };
    auto merge = [&]() {
        merge_lists(d_scan_scores, d_scan_indices, B, nprobe, k, final_merge,
                    d_topk_scores, d_topk_indices);
    };
    auto run = [&]() {
        choose_clusters();
        scan();
        merge();
    };

    // Warm-up
    for (int i = 0; i < 20; i++) run();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark the whole pipeline, then each step on its own (each step reuses the
    // previous step's output still sitting in its buffer)
    float total_ms = time_ms(run, iterations);
    float choose_ms = time_ms(choose_clusters, iterations);
    float scan_ms = time_ms(scan, iterations);
    float merge_ms = time_ms(merge, iterations);

    printf("B=%d N=%d D=%d k=%d C=%d nprobe=%d (largest cluster %d)\n", B, N, D, k, C, nprobe, max_cluster);
    printf("Average latency: %.4f ms\n", total_ms);
    printf("  choose clusters %.4f ms | scan %.4f ms | merge %.4f ms\n", choose_ms, scan_ms, merge_ms);

    // Copy outputs to CPU
    std::vector<float> h_scores((size_t)B * k);
    std::vector<int> h_indices((size_t)B * k);
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_topk_scores, (size_t)B * k * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_indices.data(), d_topk_indices, (size_t)B * k * sizeof(int), cudaMemcpyDeviceToHost));

    printf("First query indices: ");
    for (int i = 0; i < k; i++) printf("%d ", h_indices[i]);
    printf("\n");
    printf("First query scores: ");
    for (int i = 0; i < k; i++) printf("%.6f ", h_scores[i]);
    printf("\n");

    const std::vector<float>& h_queries = data.queries;
    const std::vector<float>& h_candidates = data.candidates;
    const std::vector<int>& h_query_labels = data.query_labels;
    const std::vector<int>& h_candidate_labels = data.candidate_labels;

    auto dot = [&](int q, int c) {
        float s = 0.0f;
        for (int d = 0; d < D; d++) s += h_queries[(size_t)q * D + d] * h_candidates[(size_t)c * D + d];
        return s;
    };

    // Basic correctness: real negatives in descending order. A list may end early with -1
    // entries if the chosen clusters held fewer than k negatives.
    bool valid = true;
    for (int q = 0; q < B && valid; q++) {
        bool ended = false;
        for (int i = 0; i < k; i++) {
            int idx = h_indices[q * k + i];
            if (idx == -1) { ended = true; continue; }
            if (ended || idx < 0 || idx >= N || h_query_labels[q] == h_candidate_labels[idx] ||
                (i > 0 && h_scores[q * k + i] > h_scores[q * k + i - 1])) {
                printf("Invalid result q=%d rank=%d: index %d score %.6f\n", q, i, idx, h_scores[q * k + i]);
                valid = false;
                break;
            }
        }
    }
    printf("Basic correctness checks: %s\n", valid ? "PASSED" : "FAILED");

    // Recall@k against a CPU brute force. A returned candidate counts as a hit if its true
    // score reaches the true k-th best score (so ties between duplicates still count).
    // Also checks each returned score against the CPU's score for that candidate.
    bool scores_ok = true;
    double recall_sum = 0.0;
    double recall_min = 1.0;
    for (int q = 0; q < B; q++) {
        std::vector<float> all_scores;
        all_scores.reserve(N);
        for (int c = 0; c < N; c++)
            if (h_query_labels[q] != h_candidate_labels[c]) all_scores.push_back(dot(q, c));
        std::nth_element(all_scores.begin(), all_scores.begin() + (k - 1), all_scores.end(),
                         [](float a, float b) { return a > b; });
        float kth = all_scores[k - 1];

        int hits = 0;
        for (int i = 0; i < k; i++) {
            int idx = h_indices[q * k + i];
            if (idx < 0 || idx >= N) continue;
            float true_score = dot(q, idx);
            if (std::fabs(true_score - h_scores[q * k + i]) > 1e-4f) {
                if (scores_ok)
                    printf("Score mismatch q=%d rank=%d index %d: GPU %.6f, CPU %.6f\n",
                           q, i, idx, h_scores[q * k + i], true_score);
                scores_ok = false;
            }
            if (true_score >= kth - 1e-5f) hits++;
        }
        double recall = (double)hits / k;
        recall_sum += recall;
        recall_min = std::min(recall_min, recall);
    }
    printf("Score check: %s\n", scores_ok ? "PASSED" : "FAILED");
    printf("Recall@%d: %.4f (min over queries %.2f)\n", k, recall_sum / B, recall_min);

    // Cleanup
    CUDA_CHECK(cudaFree(d_queries));
    CUDA_CHECK(cudaFree(d_candidates));
    CUDA_CHECK(cudaFree(d_centroids));
    CUDA_CHECK(cudaFree(d_query_labels));
    CUDA_CHECK(cudaFree(d_candidate_labels));
    CUDA_CHECK(cudaFree(d_centroid_labels));
    CUDA_CHECK(cudaFree(d_offsets));
    CUDA_CHECK(cudaFree(d_probe_scores));
    CUDA_CHECK(cudaFree(d_probe_ids));
    CUDA_CHECK(cudaFree(d_scan_scores));
    CUDA_CHECK(cudaFree(d_scan_indices));
    CUDA_CHECK(cudaFree(d_topk_scores));
    CUDA_CHECK(cudaFree(d_topk_indices));
    free_fused_topk(probe_work);
    free_merge_buffers(final_merge);

    return (valid && scores_ok) ? 0 : 1;
}
