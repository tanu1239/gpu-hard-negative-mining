// Shared top-k building blocks, used by tiled_fused.cu and ivf.cu.
//
// tiled_fused_kernel  scores B queries against N candidates in tiles of 256 and keeps
// each tile's top k per query (with same-label candidates masked)
// merge_topk_kernel   merges many top-k lists per query into fewer
//
#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define TILE 256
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


// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

// How many k-wide lists one merge block holds in (47 KB of) shared memory.
static inline int merge_lists_per_group(int k) {
    return (47 * 1024) / (k * (int)(sizeof(float) + sizeof(int)));
}

// Two ping-pong buffers for the intermediate merge stages, sized for the first stage.
struct MergeBuffers {
    float* scores[2] = {nullptr, nullptr};
    int* indices[2] = {nullptr, nullptr};
};

static MergeBuffers alloc_merge_buffers(int B, int num_lists, int k) {
    int lists_per_group = merge_lists_per_group(k);
    int stage1_groups = (num_lists + lists_per_group - 1) / lists_per_group;
    MergeBuffers m;
    for (int b = 0; b < 2; b++) {
        CUDA_CHECK(cudaMalloc((void**)&m.scores[b], (size_t)B * stage1_groups * k * sizeof(float)));
        CUDA_CHECK(cudaMalloc((void**)&m.indices[b], (size_t)B * stage1_groups * k * sizeof(int)));
    }
    return m;
}

static void free_merge_buffers(MergeBuffers& m) {
    for (int b = 0; b < 2; b++) {
        CUDA_CHECK(cudaFree(m.scores[b]));
        CUDA_CHECK(cudaFree(m.indices[b]));
    }
}

// Merge num_lists top-k lists per query into one top-k list per query.
// List l of query q is at in_*[(q * num_lists + l) * k]; the result goes to out_*[q * k].
// Runs stages until one list per query is left; the last stage writes to out_*.
static void merge_lists(const float* in_scores, const int* in_indices,
                        int B, int num_lists, int k, MergeBuffers& m,
                        float* out_scores, int* out_indices) {
    const int lists_per_group = merge_lists_per_group(k);
    int lists = num_lists;
    const float* src_scores = in_scores;
    const int* src_indices = in_indices;
    int buf = 0;
    while (true) {
        int groups = (lists + lists_per_group - 1) / lists_per_group;
        bool last = (groups == 1);
        float* dst_scores = last ? out_scores : m.scores[buf];
        int* dst_indices = last ? out_indices : m.indices[buf];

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
}

// Brute-force top-k of B queries against N candidates (tiled_fused's whole pipeline).
// Callers should first check: D <= MAX_DIM, k <= TILE, and num_tiles <= 65535.
struct FusedTopk {
    int B = 0, N = 0, D = 0, k = 0, num_tiles = 0;
    float* partial_scores = nullptr; // B x num_tiles lists of k
    int* partial_indices = nullptr;
    MergeBuffers merge;
};

static FusedTopk alloc_fused_topk(int B, int N, int D, int k) {
    FusedTopk w;
    w.B = B; w.N = N; w.D = D; w.k = k;
    w.num_tiles = (N + TILE - 1) / TILE;
    CUDA_CHECK(cudaMalloc((void**)&w.partial_scores, (size_t)B * w.num_tiles * k * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&w.partial_indices, (size_t)B * w.num_tiles * k * sizeof(int)));
    w.merge = alloc_merge_buffers(B, w.num_tiles, k);
    return w;
}

static void free_fused_topk(FusedTopk& w) {
    CUDA_CHECK(cudaFree(w.partial_scores));
    CUDA_CHECK(cudaFree(w.partial_indices));
    free_merge_buffers(w.merge);
}

// out_* receive B x k results, best first. Indices are candidate rows (-1 if fewer than k valid).
static void run_fused_topk(FusedTopk& w, const float* queries, const float* candidates,
                           const int* query_labels, const int* candidate_labels,
                           float* out_scores, int* out_indices) {
    dim3 threads(BLOCK_THREADS); //256 threads 
    dim3 blocks((w.B + QUERIES_PER_BLOCK - 1) / QUERIES_PER_BLOCK, w.num_tiles); // (query groups, tiles)
    tiled_fused_kernel<<<blocks, threads>>>(
        queries, candidates, query_labels, candidate_labels,
        w.partial_scores, w.partial_indices,
        w.B, w.N, w.D, w.k, w.num_tiles
    );
    CUDA_CHECK(cudaGetLastError());
    merge_lists(w.partial_scores, w.partial_indices, w.B, w.num_tiles, w.k, w.merge,
                out_scores, out_indices);
}
