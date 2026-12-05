#pragma once

#include "topk.cuh"
#include <cstdint>

__global__ void quantize_vectors(
    const float* vectors,
    int8_t* quantized,
    float* scales,
    float* errors,
    int N,
    int D
) {
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;

    int row = blockIdx.x * (blockDim.x / 32) + warp;

    if (row >= N) return;

    const float* x = vectors + (size_t)row * D;

    float max_abs = 0.0f;

    for (int d = lane; d < D; d += 32) {
        max_abs = fmaxf(max_abs, fabsf(x[d]));
    }

    // Warp reduction to find maximum absolute value
    for (int offset = 16; offset > 0; offset /= 2) {
        max_abs = fmaxf(
            max_abs,
            __shfl_xor_sync(FULL_MASK, max_abs, offset)
        );
    }

    float scale = max_abs > 0.0f
        ? max_abs / 127.0f
        : 1.0f;

    float error_sq = 0.0f;

    for (int d = lane; d < D; d += 32) {
        float original = x[d];

        int value = __float2int_rn(original / scale);
        value = max(-127, min(127, value));

        quantized[(size_t)row * D + d] =
            static_cast<int8_t>(value);

        float reconstructed = value * scale;
        float diff = original - reconstructed;

        error_sq += diff * diff;
    }

    // Warp reduction to calculate reconstruction error
    for (int offset = 16; offset > 0; offset /= 2) {
        error_sq += __shfl_xor_sync(
            FULL_MASK, error_sq, offset
        );
    }

    if (lane == 0) {
        scales[row] = scale;
        errors[row] = sqrtf(error_sq) + 1e-6f;
    }
}

__global__ void extract_thresholds(
    const float* topk_scores,
    const int* topk_indices,
    float* thresholds,
    int B,
    int k
) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;

    if (q >= B) return;

    int pos = q * k + k - 1;

    thresholds[q] = topk_indices[pos] >= 0
        ? topk_scores[pos]
        : -INFINITY;
}

#define PACKED_DIM (MAX_DIM / 4)

__global__ void tiled_quantized_kernel(
    const float* queries,
    const float* candidates,
    const int8_t* quant_queries,
    const int8_t* quant_candidates,
    const float* query_scales,
    const float* candidate_scales,
    const float* query_errors,
    const float* candidate_errors,
    const float* thresholds,
    const int* query_labels,
    const int* candidate_labels,
    float* partial_scores,
    int* partial_indices,
    int B, int N, int D, int k, int num_tiles, unsigned long long* survivor_count = nullptr
) {
    __shared__ int Queries[QUERIES_PER_BLOCK][PACKED_DIM];

    __shared__ int Candidates[CANDS_PER_PASS][PACKED_DIM];

    __shared__ float CandidateScales[CANDS_PER_PASS];
    __shared__ float CandidateErrors[CANDS_PER_PASS];
    __shared__ int CandidateLabels[CANDS_PER_PASS];

    int tid = threadIdx.x;
    int warp = tid / WARP_SIZE;
    int lane = tid % WARP_SIZE;

    int tile = blockIdx.y;
    int qBase = blockIdx.x * QUERIES_PER_BLOCK;

    int qWarp = qBase + warp * QUERIES_PER_WARP;
    int qRow = warp * QUERIES_PER_WARP;

    int packedD = D / 4;
    unsigned int local_survivors = 0;

    const int* packed_queries =
        reinterpret_cast<const int*>(quant_queries);

    const int* packed_candidates =
        reinterpret_cast<const int*>(quant_candidates);

    // Cooperatively load all queries into shared memory
    for (int i = tid;
         i < QUERIES_PER_BLOCK * packedD;
         i += blockDim.x) {

        int row = i / packedD;
        int d = i % packedD;
        int q = qBase + row;

        Queries[row][d] = q < B
            ? packed_queries[(size_t)q * packedD + d]
            : 0;
    }

    // Store query metadata in registers
    float qscale[QUERIES_PER_WARP];
    float qerror[QUERIES_PER_WARP];
    float threshold[QUERIES_PER_WARP];
    int qlabel[QUERIES_PER_WARP];

    #pragma unroll
    for (int j = 0; j < QUERIES_PER_WARP; j++) {
        int q = qWarp + j;

        qscale[j] = q < B ? query_scales[q] : 0.0f;
        qerror[j] = q < B ? query_errors[q] : 0.0f;
        threshold[j] = q < B ? thresholds[q] : INFINITY;
        qlabel[j] = q < B ? query_labels[q] : -1;
    }

    float my_scores[QUERIES_PER_WARP][NUM_PASSES];

    __syncthreads();

    // Process 256 candidates in 8 passes
    for (int p = 0; p < NUM_PASSES; p++) {

        int cBase = tile * TILE + p * CANDS_PER_PASS;

        // Cooperatively load packed candidates
        for (int i = tid;
             i < CANDS_PER_PASS * packedD;
             i += blockDim.x) {

            int row = i / packedD;
            int d = i % packedD;
            int c = cBase + row;

            // XOR swizzle avoids shared memory bank conflicts
            Candidates[row][d ^ row] = c < N
                ? packed_candidates[(size_t)c * packedD + d]
                : 0;
        }

        // Load candidate metadata once per block
        if (tid < CANDS_PER_PASS) {
            int c = cBase + tid;

            CandidateScales[tid] =
                c < N ? candidate_scales[c] : 0.0f;

            CandidateErrors[tid] =
                c < N ? candidate_errors[c] : 0.0f;

            CandidateLabels[tid] =
                c < N ? candidate_labels[c] : -1;
        }

        __syncthreads();

        int accum[QUERIES_PER_WARP] = {0};

        // Reuse each packed candidate value across 4 queries
        for (int d = 0; d < packedD; d++) {

            int cv = Candidates[lane][d ^ lane];

            #pragma unroll
            for (int j = 0; j < QUERIES_PER_WARP; j++) {

                int qv = Queries[qRow + j][d];

                accum[j] = __dp4a(
                    qv,
                    cv,
                    accum[j]
                );
            }
        }

        int c = cBase + lane;

        float cscale = CandidateScales[lane];
        float cerror = CandidateErrors[lane];
        int clabel = CandidateLabels[lane];

        #pragma unroll
        for (int j = 0; j < QUERIES_PER_WARP; j++) {

            int q = qWarp + j;
            float score = -INFINITY;

            if (q < B && c < N && qlabel[j] != clabel) {

                float approx =
                    (float)accum[j] * qscale[j] * cscale;

                float upper_bound =
                    approx
                    + qerror[j]
                    + cerror
                    + qerror[j] * cerror
                    + 1e-5f;

                // Only verify candidates that might enter top-k
                if (upper_bound >= threshold[j]) {
                    if (survivor_count != nullptr) {
                        local_survivors++;
                    }
                    score = 0.0f;

                    const float* qptr =
                        queries + (size_t)q * D;

                    const float* cptr =
                        candidates + (size_t)c * D;

                    for (int d = 0; d < D; d++) {
                        score = fmaf(qptr[d], cptr[d], score);
                    }

                    // Discard verified scores below threshold
                    if (score < threshold[j] - 1e-5f) {
                        score = -INFINITY;
                    }
                }
            }

            my_scores[j][p] = score;
        }

        __syncthreads();
    }

    if (survivor_count != nullptr) {

        for (int offset = 16; offset > 0; offset /= 2) {
            local_survivors += __shfl_down_sync(
                FULL_MASK, local_survivors, offset
            );
        }
    
        if (lane == 0 && local_survivors > 0) {
            atomicAdd(
                survivor_count,
                (unsigned long long)local_survivors
            );
        }
    }

    // Warp-level local top-k selection
    #pragma unroll
    for (int j = 0; j < QUERIES_PER_WARP; j++) {

        int q = qWarp + j;

        if (q >= B) continue;

        size_t out_base =
            ((size_t)q * num_tiles + tile) * k;

        for (int r = 0; r < k; r++) {

            float best = -INFINITY;
            int best_pos = -1;

            #pragma unroll
            for (int p = 0; p < NUM_PASSES; p++) {

                float s = my_scores[j][p];
                int pos = p * WARP_SIZE + lane;

                if (s > best ||
                    (s == best && pos < best_pos)) {

                    best = s;
                    best_pos = pos;
                }
            }

            // Find the best remaining score across the warp
            for (int offset = 16;
                 offset > 0;
                 offset /= 2) {

                float other = __shfl_xor_sync(
                    FULL_MASK, best, offset
                );

                int other_pos = __shfl_xor_sync(
                    FULL_MASK, best_pos, offset
                );

                if (other > best ||
                    (other == best &&
                     other_pos < best_pos)) {

                    best = other;
                    best_pos = other_pos;
                }
            }

            // If no candidates remain, fill remaining slots
            if (best_pos < 0) {

                if (lane == 0) {
                    for (int t = r; t < k; t++) {
                        partial_scores[out_base + t] = -INFINITY;
                        partial_indices[out_base + t] = -1;
                    }
                }

                break;
            }

            if (lane == 0) {
                partial_scores[out_base + r] = best;

                partial_indices[out_base + r] =
                    tile * TILE + best_pos;
            }

            // Remove selected candidate
            if (lane == best_pos % WARP_SIZE) {
                my_scores[j][best_pos / WARP_SIZE] =
                    -INFINITY;
            }
        }
    }
}