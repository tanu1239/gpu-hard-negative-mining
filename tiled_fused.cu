#include <cuda_runtime.h>
#include "args.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#define TILE 256
#include <algorithm>
#include <utility>
#define WARPS_PER_BLOCK 8
#define QUERIES_PER_WARP 4
#define QUERIES_PER_BLOCK (WARPS_PER_BLOCK * QUERIES_PER_WARP)
#define CANDS_PER_PASS 32 // candidates copied per pass
#define NUM_PASSES (TILE / CANDS_PER_PASS)
#define MAX_DIM 128 // max embedding size
#define WARP_SIZE 32
#define FULL_MASK 0xffffffff
#define MERGE_THREADS 256 //threads per merge block
#define MERGE_WARPS (MERGE_THREADS / WARP_SIZE) // 8 warps
#define BLOCK_THREADS (WARPS_PER_BLOCK * WARP_SIZE) // 256 (how many threads in a block)
#define LOADS_PER_THREAD (CANDS_PER_PASS * MAX_DIM / BLOCK_THREADS) //32*128/256 = 16 

// just for debugging purposes to catch errors and stuff
#define CUDA_CHECK(call) do {                                \
    cudaError_t err = (call);                                \
    if (err != cudaSuccess) {                                 \
        fprintf(stderr, "CUDA error: %s at line %d\n",       \
                cudaGetErrorString(err), __LINE__);           \
        exit(EXIT_FAILURE);                                  \
    }                                                        \
} while (0)


__global__ void __launch_bounds__(BLOCK_THREADS, 2) tiled_fused_kernel(
    const float* queries,
    const float* candidates,
    const int* query_labels,
    const int* candidate_labels,
    float* partial_scores,
    int* partial_indices,
    int B, int N, int D, int k, int num_tiles
) {
    __shared__ float Queries[QUERIES_PER_BLOCK][MAX_DIM]; // e.g. 8 queries x 128 dims

    //Holds the current pass's 32 candidates
    __shared__ float Candidates[CANDS_PER_PASS][MAX_DIM]; //no more padding


    int tid = threadIdx.x;
    int warp = tid / WARP_SIZE; //which warp this thread is in
    int lane = tid % WARP_SIZE; //position within group of 32 candidates
    // query group is the fast grid dimension, so the blocks that share a candidate
    // tile run back-to-back and all but the first read it from L2 instead of DRAM
    int tile = blockIdx.y; //which chunk
    int qBase = blockIdx.x * QUERIES_PER_BLOCK; //the first query

    int qWarp = qBase + warp * QUERIES_PER_WARP; // this warp's first query
    int qRow = warp * QUERIES_PER_WARP; // this warp's first row

    //Each query's label, loaded once instead of every pass
    int qlabel[QUERIES_PER_WARP];
    for (int j = 0; j < QUERIES_PER_WARP; j++)
        qlabel[j] = (qWarp + j < B) ? query_labels[qWarp + j] : -1;

        
    //Copies this block's queries into shared memory
    for (int i = tid; i < QUERIES_PER_BLOCK * D; i += blockDim.x) {
        int row = i / D;
        int d = i % D;
        int qi  = qBase + row;
        Queries[row][d] = (qi < B) ? queries[qi * D + d] : 0.0f;
    }

    float my_scores[QUERIES_PER_WARP][NUM_PASSES];
    float next[LOADS_PER_THREAD]; //A register buffer for the next pass's candidate

    //Load pass 1 into registers
    for (int j = 0; j < LOADS_PER_THREAD; j++) {
        int i   = tid + j * BLOCK_THREADS;
        int row = i / D;
        int d   = i % D;
        int c   = tile * TILE + row;
        next[j] = (i < CANDS_PER_PASS * D && c < N) ? candidates[c * D + d] : 0.0f;
    }

    //Scores this chunk
    // unrolls here and on every loop indexing my_scores to place elements in registers instead of the stack
    #pragma unroll
    for (int p = 0; p < NUM_PASSES; p++) {
        int cBase = tile * TILE + p * CANDS_PER_PASS; //first candidate
        __syncthreads();

        //Copy this passes's 32 candidate into shared memory (all 8 warps/queries reuses this)
        //Moves from register to shared memory
        for (int j = 0; j < LOADS_PER_THREAD; j++) {
            int i = tid + j * BLOCK_THREADS;
            if (i < CANDS_PER_PASS * D) {
                //Done to avoid bank conflicts
                Candidates[i / D][(i % D) ^ (i / D)] = next[j];
            }    
        }
        __syncthreads(); 

        //Continues to prefetch
        if (p + 1 < NUM_PASSES) {
            for (int j = 0; j < LOADS_PER_THREAD; j++) {
                int i   = tid + j * BLOCK_THREADS;
                int row = i / D;
                int d   = i % D;
                int c   = cBase + CANDS_PER_PASS + row;
                next[j] = (i < CANDS_PER_PASS * D && c < N) ? candidates[c * D + d] : 0.0f;
            }
        }

        //Computes score (while loads are in flight)
        int c = cBase + lane;
        int clabel = (c < N) ? candidate_labels[c] : -1;

        float acc[QUERIES_PER_WARP];
        for (int j = 0; j < QUERIES_PER_WARP; j++) acc[j] = 0.0f;

        for (int d = 0; d < D; d++) {
            //Note that each lane reads a different candidate at the same dimension d (bank conflict)
            float cv = Candidates[lane][d ^ lane]; // read the candidate once
            for (int j = 0; j < QUERIES_PER_WARP; j++)
            {
                acc[j] += Queries[qRow + j][d] * cv; //use the candidate for all 4 queries
            }
        }

        #pragma unroll
        for (int j = 0; j < QUERIES_PER_WARP; j++) {
            bool valid = (qWarp + j < B) && (c < N) && (qlabel[j] != clabel);
            my_scores[j][p] = valid ? acc[j] : -INFINITY;
        }
    }

    // Top k for each of this warp's queries, one query at a time.
    #pragma unroll
    for (int j = 0; j < QUERIES_PER_WARP; j++) {
        int q = qWarp + j; // this query's global index

        for (int r = 0; r < k; r++) {
            //Finds best own score
            float best = -INFINITY;
            int best_p = 0;
            #pragma unroll
            for (int p = 0; p < NUM_PASSES; p++) {
                if (my_scores[j][p] > best) {
                    best = my_scores[j][p];
                    best_p = p;
                }
            }
            int best_idx = tile * TILE + best_p * CANDS_PER_PASS + lane;

            // finds the best score/index across the warp
            for (int offset = 16; offset > 0; offset /= 2) {
                float other_score = __shfl_down_sync(FULL_MASK, best, offset);
                int other_idx = __shfl_down_sync(FULL_MASK, best_idx, offset);
                if (other_score > best) {
                    best = other_score;
                    best_idx = other_idx;
                }
            }
            best = __shfl_sync(FULL_MASK, best, 0); //broadcasts winner
            best_idx = __shfl_sync(FULL_MASK, best_idx, 0);

            // one thread per warp writes the winner
            if (lane == 0 && q < B) {
                int out = (q * num_tiles + tile) * k + r;
                partial_scores[out] = best;
                partial_indices[out] = (best == -INFINITY) ? -1 : best_idx;
            }

            // The owner removes from own scores
            #pragma unroll
            for (int p = 0; p < NUM_PASSES; p++) {
                if (tile * TILE + p * CANDS_PER_PASS + lane == best_idx)
                {
                    my_scores[j][p] = -INFINITY;
                }
            }
        }
    }
}

//One block per query. This kernel reads any input and writes any output (so any stage can reuse it)
__global__ void merge_topk_kernel(
    const float* in_scores,
    const int* in_indices,
    float* out_scores,
    int* out_indices,
    int num_lists, int lists_per_group, int k
) {
    int g = blockIdx.x; //which group of lists (initally the group of one tile's top 10)
    int q = blockIdx.y; //This block's query
    int num_groups = gridDim.x; //how many groups this round 
    int first = g * lists_per_group; //first list in this group
    int n_lists = min(lists_per_group, num_lists - first); //last group may be smaller

    extern __shared__ unsigned char smem[];
    int count = n_lists * k;

    float* s_scores  = (float*)smem; //The scores
    int* s_indices = (int*)(s_scores + count); //The indices

    __shared__ float warp_best[MERGE_WARPS];
    __shared__ int warp_pos[MERGE_WARPS];

    int tid = threadIdx.x;
    int warp = tid / WARP_SIZE;
    int lane = tid % WARP_SIZE;

    //Points at this group's slice
    const float* src_scores = in_scores + ((size_t)q * num_lists + first) * k; 
    const int* src_indices = in_indices + ((size_t)q * num_lists + first) * k;

    // Copy this query's finalists into the block's shared memory (every thread works together 
    // to copy the block's scores into shared memory)
    //Neighboring reads are coalesced 
    for (int i = tid; i < count; i += blockDim.x) {
        int idx = src_indices[i];
        s_scores[i] = (idx < 0) ? -INFINITY : src_scores[i];
        s_indices[i] = idx;
    }
    __syncthreads();

    for (int r = 0; r < k; r++) {
        //First each thread finds the best out of all of its (16) positions
        float best = -INFINITY;
        int best_pos = -1;
        for (int i = tid; i < count; i += blockDim.x) {
            if (s_scores[i] > best) {
                best = s_scores[i];
                best_pos = i;
            }
        }
        //Each warp finds the best out of its 32 threads via shuffling
        for (int offset = 16; offset > 0; offset /= 2) {
            float other_score = __shfl_down_sync(FULL_MASK, best, offset);
            int other_pos = __shfl_down_sync(FULL_MASK, best_pos, offset);
            if (other_score > best) {
                best = other_score;
                best_pos = other_pos;
            }
        }

    // One thread from each warp reports best
        if (lane == 0) {
            warp_best[warp] = best;
            warp_pos[warp]  = best_pos;
        }
        __syncthreads(); //Waits for all 8 warps

        // Warp 0 finds the best of the 8 warp winners
        if (warp == 0) {
            best = (lane < MERGE_WARPS) ? warp_best[lane] : -INFINITY;
            best_pos = (lane < MERGE_WARPS) ? warp_pos[lane] : -1;

            for (int offset = 16; offset > 0; offset /= 2) {
                float other_score = __shfl_down_sync(FULL_MASK, best, offset);
                int other_pos = __shfl_down_sync(FULL_MASK, best_pos, offset);
                if (other_score > best) {
                    best = other_score;
                    best_pos = other_pos;
                }
            }

            // One thread records the winner, and then removes that score
            if (lane == 0) {
                bool found = (best_pos >= 0 && best != -INFINITY);
                int out = (q * num_groups + g) * k + r;
                out_scores[out]  = best;
                out_indices[out] = found ? s_indices[best_pos] : -1;
                if (found) s_scores[best_pos] = -INFINITY;
            }
        }
        __syncthreads(); //Everyone sees removal
    }
}



// host side: setup, execute, benchmark, and verify
int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    const int B = args.B;
    const int N = args.N;
    const int D = args.D;
    const int k = args.k;

    const int iterations = args.iterations;
    const int num_tiles = (N + TILE - 1) / TILE;

    // configurations this version can't handle
    require(D <= MAX_DIM, "D must be <= MAX_DIM (128)");
    require(k <= TILE, "k must be <= TILE (256)");
    require(num_tiles <= 65535, "N must be <= ~16.7M (tiles are on grid dimension y)");

    const int lists_per_group = (47 * 1024) / (k * (int)(sizeof(float) + sizeof(int)));

    printf("Tiled Fused CUDA Hard-Negative Mining\n");


    // host inputs
    std::vector<float> h_queries(B * D);
    std::vector<float> h_candidates(N * D);
    std::vector<int> h_query_labels(B);
    std::vector<int> h_candidate_labels(N);

    std::mt19937 rng(42);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_int_distribution<int> label_dist(0, 99);

    // generate normalized query embeddings
    for (int q = 0; q < B; q++) {
        float norm_sq = 0.0f;

        for (int d = 0; d < D; d++) {
            float v = normal(rng);
            h_queries[q * D + d] = v;
            norm_sq += v * v;
        }

        float norm = std::sqrt(norm_sq);

        for (int d = 0; d < D; d++) {
            h_queries[q * D + d] /= norm;
        }

        h_query_labels[q] = label_dist(rng);
    }

    // generate normalized candidate embeddings
    for (int c = 0; c < N; c++) {
        float norm_sq = 0.0f;

        for (int d = 0; d < D; d++) {
            float v = normal(rng);
            h_candidates[c * D + d] = v;
            norm_sq += v * v;
        }

        float norm = std::sqrt(norm_sq);

        for (int d = 0; d < D; d++) {
            h_candidates[c * D + d] /= norm;
        }

        h_candidate_labels[c] = label_dist(rng);
    }

    // GPU pointers
    float *d_queries, *d_candidates, *d_partial_scores, *d_topk_scores;
    int *d_query_labels, *d_candidate_labels;
    int *d_partial_indices, *d_topk_indices;

    // allocate GPU memory
    CUDA_CHECK(cudaMalloc((void**)&d_queries, B * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_candidates, N * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_topk_scores, B * k * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_partial_scores, B * num_tiles * k * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_partial_indices, B * num_tiles * k * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_query_labels, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_candidate_labels, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_topk_indices, B * k * sizeof(int)));

    const int stage1_groups = (num_tiles + lists_per_group - 1) / lists_per_group;
    float* d_merge_scores[2];
    int* d_merge_indices[2];
    for (int b = 0; b < 2; b++) {
        CUDA_CHECK(cudaMalloc((void**)&d_merge_scores[b], (size_t)B * stage1_groups * k * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&d_merge_indices[b], (size_t)B * stage1_groups * k * sizeof(int)));
    }

    // copy inputs from CPU to GPU
    CUDA_CHECK(cudaMemcpy(d_queries, h_queries.data(),
                          B * D * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_candidates, h_candidates.data(),
                          N * D * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_query_labels, h_query_labels.data(),
                          B * sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_candidate_labels, h_candidate_labels.data(),
                          N * sizeof(int), cudaMemcpyHostToDevice));

    // Kernel launch configurations
    dim3 threads(BLOCK_THREADS); //256 threads (QUERIES_PER_BLOCK * WARP_SIZE would now be 1024)
    dim3 blocks((B + QUERIES_PER_BLOCK - 1) / QUERIES_PER_BLOCK, num_tiles); // (query groups, tiles)

    // Execute both kernels
    auto run = [&]() {
        tiled_fused_kernel<<<blocks, threads>>>(
            d_queries,
            d_candidates,
            d_query_labels,
            d_candidate_labels,
            d_partial_scores,
            d_partial_indices,
            B, N, D, k, num_tiles
        );
        CUDA_CHECK(cudaGetLastError());
    
        int lists = num_tiles;
        const float* src_scores = d_partial_scores;
        const int* src_indices = d_partial_indices;
        int buf = 0;
        //Runs stages until one list per query is left. The last stage writes to the actual final output
        while (true) {
            int groups = (lists + lists_per_group - 1) / lists_per_group;
            bool last = (groups == 1);
            float* dst_scores = last ? d_topk_scores : d_merge_scores[buf];
            int* dst_indices = last ? d_topk_indices : d_merge_indices[buf];
            
            //How much shared memory each block needs for its scores
            size_t smem = (size_t)std::min(lists, lists_per_group) * k * (sizeof(float) + sizeof(int));

            merge_topk_kernel<<<dim3(groups, B), MERGE_THREADS, smem>>>(
                src_scores, src_indices, dst_scores, dst_indices,
                lists, lists_per_group, k
            );
            CUDA_CHECK(cudaGetLastError());

            if (last) break;
            src_scores = dst_scores;   // this stage's output is the next stage's input
            src_indices = dst_indices;
            buf ^= 1;                  // switch to the other buffer
            lists = groups;
        }
        CUDA_CHECK(cudaGetLastError());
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

        for (int j = 0; j < k; j++) {
            int gpu_idx = h_indices[q * k + j];
            float gpu_score = h_scores[q * k + j];

            float cpu_score = all_scores[j].first;
            int cpu_idx = all_scores[j].second;

            if (gpu_idx != cpu_idx ||
                std::fabs(gpu_score - cpu_score) > 1e-4f) {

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
    CUDA_CHECK(cudaFree(d_partial_scores));
    CUDA_CHECK(cudaFree(d_partial_indices));
    CUDA_CHECK(cudaFree(d_topk_scores));
    CUDA_CHECK(cudaFree(d_query_labels));
    CUDA_CHECK(cudaFree(d_candidate_labels));
    CUDA_CHECK(cudaFree(d_topk_indices));
    for (int b = 0; b < 2; b++) {
        CUDA_CHECK(cudaFree(d_merge_scores[b]));
        CUDA_CHECK(cudaFree(d_merge_indices[b]));
    }

    if (valid) {
        return 0;
    }
    else return 1;
}