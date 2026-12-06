#pragma once

#include "topk.cuh"
#include <cstdint>
#include <climits>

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

#define TC_PASS_CANDS 64
#define TC_PASSES (TILE / TC_PASS_CANDS)
#define TC_PACKED_STRIDE 36
#define SPARSE_CAPACITY 8192
#define VERIFY_THREADS 256
#define VERIFY_WARPS (VERIFY_THREADS / 32)

__device__ __forceinline__
void mma_int8(
    int a,
    int b,
    int& acc0,
    int& acc1
) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(acc0), "+r"(acc1)
        : "r"(a), "r"(b)
    );
}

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
    int B, int N, int D, int k, int num_tiles,
    unsigned long long* survivor_count = nullptr
) {

    __shared__ __align__(32)
        int Q[QUERIES_PER_BLOCK][TC_PACKED_STRIDE];

    __shared__ __align__(32)
        int C[TC_PASS_CANDS][TC_PACKED_STRIDE];

    __shared__ float Verified[QUERIES_PER_BLOCK][TC_PASS_CANDS];

    __shared__ float QScale[QUERIES_PER_BLOCK];
    __shared__ float QError[QUERIES_PER_BLOCK];
    __shared__ float Threshold[QUERIES_PER_BLOCK];
    __shared__ int QLabel[QUERIES_PER_BLOCK];

    __shared__ float CScale[TC_PASS_CANDS];
    __shared__ float CError[TC_PASS_CANDS];
    __shared__ int CLabel[TC_PASS_CANDS];

    int tid = threadIdx.x;
    int warp = tid / WARP_SIZE;
    int lane = tid % WARP_SIZE;

    int tile = blockIdx.y;
    int qBase = blockIdx.x * QUERIES_PER_BLOCK;

    int packedD = D / 4;
    int paddedD = ((D + 15) / 16) * 16;

    unsigned int local_survivors = 0;

    const int* packed_queries =
        reinterpret_cast<const int*>(quant_queries);

    const int* packed_candidates =
        reinterpret_cast<const int*>(quant_candidates);

    // Load all queries into shared memory.
    // Dimensions beyond D are padded with zeros.
    for (int i = tid;
        i < QUERIES_PER_BLOCK * TC_PACKED_STRIDE;
        i += blockDim.x) {

    int row = i / TC_PACKED_STRIDE;
    int d = i % TC_PACKED_STRIDE;
    int q = qBase + row;

    Q[row][d] = (q < B && d < packedD)
        ? packed_queries[(size_t)q * packedD + d]
        : 0;
    }
    
    // Original top-k ownership.
    int qWarp = qBase + warp * QUERIES_PER_WARP;
    int qRow = warp * QUERIES_PER_WARP;

    // Cooperatively load query metadata.
    if (tid < QUERIES_PER_BLOCK) {
        int q = qBase + tid;

        QScale[tid] =
            q < B ? query_scales[q] : 0.0f;

        QError[tid] =
            q < B ? query_errors[q] : 0.0f;

        Threshold[tid] =
            q < B ? thresholds[q] : INFINITY;

        QLabel[tid] =
            q < B ? query_labels[q] : -1;
    }

    float my_scores[QUERIES_PER_WARP][NUM_PASSES];

    __syncthreads();

    // Each warp computes a 16x16 output tile,
    // using four 8x8 MMA operations.
    int mma_q = (warp / 4) * 16;
    int mma_c = (warp % 4) * 16;

    // Documented MMA lane partitioning.
    int group = lane / 4;
    int thread_in_group = lane % 4;

    for (int pass = 0; pass < TC_PASSES; pass++) {

        int cBase =
            tile * TILE + pass * TC_PASS_CANDS;

        // Cooperatively load candidate vectors.
        for (int i = tid;
            i < TC_PASS_CANDS * TC_PACKED_STRIDE;
            i += blockDim.x) {

            int row = i / TC_PACKED_STRIDE;
            int d = i % TC_PACKED_STRIDE;
            int c = cBase + row;

            C[row][d] =
                (c < N && d < packedD)
                ? packed_candidates[
                    (size_t)c * packedD + d
                ]
                : 0;
        }

        // Candidate metadata.
        if (tid < TC_PASS_CANDS) {

            int c = cBase + tid;

            CScale[tid] =
                c < N ? candidate_scales[c] : 0.0f;

            CError[tid] =
                c < N ? candidate_errors[c] : 0.0f;

            CLabel[tid] =
                c < N ? candidate_labels[c] : -1;
        }

        __syncthreads();

        // Four 8x8 accumulator tiles.
        int acc00[2] = {0, 0};
        int acc01[2] = {0, 0};
        int acc10[2] = {0, 0};
        int acc11[2] = {0, 0};

        // Each iteration processes 16 INT8 dimensions.
        for (int d = 0; d < paddedD / 4; d += 4) {

            int dim = d + thread_in_group;

            // Two query fragments.
            int a0 = Q[mma_q + group][dim];

            int a1 = Q[mma_q + 8 + group][dim];

            // Two candidate fragments.
            int b0 = C[mma_c + group][dim];

            int b1 = C[mma_c + 8 + group][dim];

            // Reuse each fragment in two MMA operations.
            mma_int8(
                a0, b0,
                acc00[0], acc00[1]
            );

            mma_int8(
                a0, b1,
                acc01[0], acc01[1]
            );

            mma_int8(
                a1, b0,
                acc10[0], acc10[1]
            );

            mma_int8(
                a1, b1,
                acc11[0], acc11[1]
            );
        }

        // Process the eight output scores owned by this lane.
        #pragma unroll
        for (int qr = 0; qr < 2; qr++) {

            int qLocal = mma_q + qr * 8 + group;
            int q = qBase + qLocal;

            float qs = QScale[qLocal];
            float qe = QError[qLocal];
            float tau = Threshold[qLocal];
            int ql = QLabel[qLocal];

            #pragma unroll
            for (int cr = 0; cr < 2; cr++) {

                #pragma unroll
                for (int e = 0; e < 2; e++) {

                    int cLocal =
                        mma_c
                        + cr * 8
                        + thread_in_group * 2
                        + e;

                    int c = cBase + cLocal;

                    int dot;

                    if (qr == 0 && cr == 0)
                        dot = acc00[e];
                    else if (qr == 0 && cr == 1)
                        dot = acc01[e];
                    else if (qr == 1 && cr == 0)
                        dot = acc10[e];
                    else
                        dot = acc11[e];

                    float score = -INFINITY;
                    bool keep = false;

                    if (q < B && c < N &&
                        ql != CLabel[cLocal]) {

                        float cs = CScale[cLocal];
                        float ce = CError[cLocal];

                        float approx =
                            (float)dot * qs * cs;

                        float upper_bound =
                            approx
                            + qe
                            + ce
                            + qe * ce
                            + 1e-5f;

                        keep = upper_bound >= tau;
                    }

                    if (survivor_count != nullptr && keep) {
                        local_survivors++;
                    }

                    unsigned int mask =
                        __ballot_sync(FULL_MASK, keep);

                    int count = __popc(mask);

                    // Sparse survivors: cooperative verification.
                    if (count > 0 && count <= 4) {

                        while (mask != 0) {

                            int src = __ffs(mask) - 1;

                            // The surviving lane owns both
                            // a query and a candidate.
                            int sq = __shfl_sync(
                                FULL_MASK, q, src
                            );

                            int sc = __shfl_sync(
                                FULL_MASK, c, src
                            );

                            const float* qptr =
                                queries + (size_t)sq * D;

                            const float* cptr =
                                candidates + (size_t)sc * D;

                            float sum = 0.0f;

                            for (int d = lane;
                                d < D;
                                d += WARP_SIZE) {

                                sum = fmaf(
                                    qptr[d],
                                    cptr[d],
                                    sum
                                );
                            }

                            for (int offset = 16;
                                offset > 0;
                                offset /= 2) {

                                sum += __shfl_xor_sync(
                                    FULL_MASK,
                                    sum,
                                    offset
                                );
                            }

                            if (lane == src) {
                                score = sum;
                            }

                            mask &= mask - 1;
                        }
                    }

                    // Dense survivors: independent verification.
                    else if (keep) {

                        const float* qptr =
                            queries + (size_t)q * D;

                        const float* cptr =
                            candidates + (size_t)c * D;

                        score = 0.0f;

                        for (int d = 0; d < D; d++) {

                            score = fmaf(
                                qptr[d],
                                cptr[d],
                                score
                            );
                        }
                    }

                    if (score < tau - 1e-5f) {
                        score = -INFINITY;
                    }

                    Verified[qLocal][cLocal] = score;
                }
            }
        }

        __syncthreads();

        // Redistribute verified scores to the original
        // top-k warp ownership.
        #pragma unroll
        for (int sub = 0;
            sub < TC_PASS_CANDS / WARP_SIZE;
            sub++) {

            int cLocal = sub * WARP_SIZE + lane;

            int score_pass =
                pass * (TC_PASS_CANDS / WARP_SIZE)
                + sub;

            #pragma unroll
            for (int j = 0;
                j < QUERIES_PER_WARP;
                j++) {

                my_scores[j][score_pass] =
                    Verified[qRow + j][cLocal];
            }
        }

        __syncthreads();
    }
    // Diagnostic survivor counting.
    if (survivor_count != nullptr) {

        for (int offset = 16;
             offset > 0;
             offset /= 2) {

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

    // Existing warp-level local top-k selection.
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

            if (best_pos < 0) {

                if (lane == 0) {

                    for (int t = r; t < k; t++) {

                        partial_scores[out_base + t] =
                            -INFINITY;

                        partial_indices[out_base + t] =
                            -1;
                    }
                }

                break;
            }

            if (lane == 0) {

                partial_scores[out_base + r] = best;

                partial_indices[out_base + r] =
                    tile * TILE + best_pos;
            }

            if (lane == best_pos % WARP_SIZE) {

                my_scores[j][best_pos / WARP_SIZE] =
                    -INFINITY;
            }
        }
    }
}

__global__ void sparse_screen_kernel(
    const int8_t* quant_queries,
    const int8_t* quant_candidates,
    const float* query_scales,
    const float* candidate_scales,
    const float* query_errors,
    const float* candidate_errors,
    const float* thresholds,
    const int* query_labels,
    const int* candidate_labels,
    int* survivor_indices,
    int* survivor_counts,
    int B, int N, int D
) {
    __shared__ __align__(16) int Q[
        QUERIES_PER_BLOCK
    ][TC_PACKED_STRIDE];
    
    __shared__ __align__(16) int C[
        TC_PASS_CANDS
    ][TC_PACKED_STRIDE];

    __shared__ float QScale[QUERIES_PER_BLOCK];
    __shared__ float QError[QUERIES_PER_BLOCK];
    __shared__ float Threshold[QUERIES_PER_BLOCK];
    __shared__ int QLabel[QUERIES_PER_BLOCK];

    __shared__ float CScale[TC_PASS_CANDS];
    __shared__ float CError[TC_PASS_CANDS];
    __shared__ int CLabel[TC_PASS_CANDS];

    int tid = threadIdx.x;
    int warp = tid / WARP_SIZE;
    int lane = tid % WARP_SIZE;

    int tile = blockIdx.y;
    int qBase = blockIdx.x * QUERIES_PER_BLOCK;

    int packedD = D / 4;
    int paddedD = ((D + 15) / 16) * 16;

    const int* packed_queries =
        reinterpret_cast<const int*>(quant_queries);

    const int* packed_candidates =
        reinterpret_cast<const int*>(quant_candidates);

    // Vectorized query loading.
    if (D % 16 == 0) {

        constexpr int VEC_STRIDE =
            TC_PACKED_STRIDE / 4;

        int vecD = D / 16;

        const int4* vec_queries =
            reinterpret_cast<const int4*>(
                quant_queries
            );

        int4* shared_queries =
            reinterpret_cast<int4*>(Q);

        for (int i = tid;
            i < QUERIES_PER_BLOCK * VEC_STRIDE;
            i += blockDim.x) {

            int row = i / VEC_STRIDE;
            int v = i % VEC_STRIDE;

            int q = qBase + row;

            int4 data = make_int4(0, 0, 0, 0);

            if (q < B && v < vecD) {

                data = vec_queries[
                    (size_t)q * vecD + v
                ];
            }

            shared_queries[i] = data;
        }
    }

    // Scalar fallback.
    else {

        for (int i = tid;
            i < QUERIES_PER_BLOCK * TC_PACKED_STRIDE;
            i += blockDim.x) {

            int row = i / TC_PACKED_STRIDE;
            int d = i % TC_PACKED_STRIDE;
            int q = qBase + row;

            Q[row][d] =
                (q < B && d < packedD)
                ? packed_queries[
                    (size_t)q * packedD + d
                ]
                : 0;
        }
    }

    if (tid < QUERIES_PER_BLOCK) {

        int q = qBase + tid;

        QScale[tid] =
            q < B ? query_scales[q] : 0.0f;

        QError[tid] =
            q < B ? query_errors[q] : 0.0f;

        Threshold[tid] =
            q < B ? thresholds[q] : INFINITY;

        QLabel[tid] =
            q < B ? query_labels[q] : -1;
    }

    __syncthreads();

    int mma_q = (warp / 4) * 16;
    int mma_c = (warp % 4) * 16;

    int group = lane / 4;
    int thread_in_group = lane % 4;

    constexpr int MMA_STEPS = MAX_DIM / 16;

    int query_frag0[MMA_STEPS];
    int query_frag1[MMA_STEPS];

    #pragma unroll
    for (int step = 0; step < MMA_STEPS; step++) {

        int dim = step * 4 + thread_in_group;

        query_frag0[step] =
            Q[mma_q + group][dim];

        query_frag1[step] =
            Q[mma_q + 8 + group][dim];
    }

    // Query metadata remains in registers.
    float qs[2];
    float qe[2];
    float tau[2];
    int ql[2];

    #pragma unroll
    for (int qr = 0; qr < 2; qr++) {

        int row = mma_q + qr * 8 + group;

        qs[qr] = QScale[row];
        qe[qr] = QError[row];
        tau[qr] = Threshold[row];
        ql[qr] = QLabel[row];
    }

    for (int pass = 0; pass < TC_PASSES; pass++) {

        int cBase =
            tile * TILE + pass * TC_PASS_CANDS;

        // Vectorized global-to-shared candidate loading.
        if (D % 16 == 0) {

            constexpr int VEC_STRIDE =
                TC_PACKED_STRIDE / 4;

            int vecD = D / 16;

            const int4* vec_candidates =
                reinterpret_cast<const int4*>(
                    quant_candidates
                );

            int4* shared_candidates =
                reinterpret_cast<int4*>(C);

            for (int i = tid;
                i < TC_PASS_CANDS * VEC_STRIDE;
                i += blockDim.x) {

                int row = i / VEC_STRIDE;
                int v = i % VEC_STRIDE;

                int c = cBase + row;

                int4 data = make_int4(0, 0, 0, 0);

                if (c < N && v < vecD) {

                    data = vec_candidates[
                        (size_t)c * vecD + v
                    ];
                }

                shared_candidates[i] = data;
            }
        }

        // Scalar fallback for unaligned dimensions.
        else {

            for (int i = tid;
                i < TC_PASS_CANDS * TC_PACKED_STRIDE;
                i += blockDim.x) {

                int row = i / TC_PACKED_STRIDE;
                int d = i % TC_PACKED_STRIDE;
                int c = cBase + row;

                C[row][d] =
                    (c < N && d < packedD)
                    ? packed_candidates[
                        (size_t)c * packedD + d
                    ]
                    : 0;
            }
        }

        if (tid < TC_PASS_CANDS) {

            int c = cBase + tid;

            CScale[tid] =
                c < N ? candidate_scales[c] : 0.0f;

            CError[tid] =
                c < N ? candidate_errors[c] : 0.0f;

            CLabel[tid] =
                c < N ? candidate_labels[c] : -1;
        }

        __syncthreads();

        int acc00[2] = {0, 0};
        int acc01[2] = {0, 0};
        int acc10[2] = {0, 0};
        int acc11[2] = {0, 0};

        // Prefetch the first candidate fragments.
        int b0 = C[mma_c + group][thread_in_group];
        int b1 = C[mma_c + 8 + group][thread_in_group];

        #pragma unroll
        for (int step = 0; step < MMA_STEPS; step++) {

            if (step * 16 < paddedD) {

                int next_b0 = 0;
                int next_b1 = 0;

                // Prefetch the next iteration's fragments.
                if (step + 1 < MMA_STEPS &&
                    (step + 1) * 16 < paddedD) {

                    int next_dim =
                        (step + 1) * 4 + thread_in_group;

                    next_b0 =
                        C[mma_c + group][next_dim];

                    next_b1 =
                        C[mma_c + 8 + group][next_dim];
                }

                int a0 = query_frag0[step];
                int a1 = query_frag1[step];

                // Compute using the current fragments while
                // the next fragments are being loaded.
                mma_int8(
                    a0, b0,
                    acc00[0], acc00[1]
                );

                mma_int8(
                    a0, b1,
                    acc01[0], acc01[1]
                );

                mma_int8(
                    a1, b0,
                    acc10[0], acc10[1]
                );

                mma_int8(
                    a1, b1,
                    acc11[0], acc11[1]
                );

                // Advance the register pipeline.
                b0 = next_b0;
                b1 = next_b1;
            }
        }

        float cs_reg[4];
        float ce_reg[4];
        int cl_reg[4];
        #pragma unroll
        for (int cr = 0; cr < 2; cr++) {

            #pragma unroll
            for (int e = 0; e < 2; e++) {

                int slot = cr * 2 + e;

                int cLocal =
                    mma_c
                    + cr * 8
                    + thread_in_group * 2
                    + e;

                cs_reg[slot] = CScale[cLocal];
                ce_reg[slot] = CError[cLocal];
                cl_reg[slot] = CLabel[cLocal];
            }
        }
        // Apply pruning and aggregate survivors.
        #pragma unroll
        for (int qr = 0; qr < 2; qr++) {

            int qLocal = mma_q + qr * 8 + group;
            int q = qBase + qLocal;

            unsigned int keep_bits = 0;

            // First calculate all four pruning decisions
            // for this lane and query.
            #pragma unroll
            for (int cr = 0; cr < 2; cr++) {

                #pragma unroll
                for (int e = 0; e < 2; e++) {

                    int cLocal =
                        mma_c
                        + cr * 8
                        + thread_in_group * 2
                        + e;

                    int c = cBase + cLocal;

                    int dot;

                    if (qr == 0 && cr == 0)
                        dot = acc00[e];
                    else if (qr == 0 && cr == 1)
                        dot = acc01[e];
                    else if (qr == 1 && cr == 0)
                        dot = acc10[e];
                    else
                        dot = acc11[e];
                    
                    int slot = cr * 2 + e;
                    bool keep = false;

                    if (q < B && c < N &&
                        ql[qr] != cl_reg[slot]) {

                        float cs = cs_reg[slot];
                        float ce = ce_reg[slot];

                        float approx =
                            (float)dot * qs[qr] * cs;

                        float upper_bound =
                            approx
                            + qe[qr]
                            + ce
                            + qe[qr] * ce
                            + 1e-5f;

                        keep = upper_bound >= tau[qr];
                    }

                    if (keep) {
                        keep_bits |= 1u << (cr * 2 + e);
                    }
                }
            }

            // Only one ballot per query fragment.
            unsigned int active =
                __ballot_sync(FULL_MASK, keep_bits != 0);

            unsigned int group_mask =
                0xFu << (group * 4);

            if ((active & group_mask) != 0) {

                int local_count = __popc(keep_bits);

                // Inclusive prefix sum across four lanes.
                int prefix = local_count;

                int other = __shfl_up_sync(
                    group_mask, prefix, 1, 4
                );

                if (thread_in_group >= 1) {
                    prefix += other;
                }

                other = __shfl_up_sync(
                    group_mask, prefix, 2, 4
                );

                if (thread_in_group >= 2) {
                    prefix += other;
                }

                // Lane 3 contains the total survivor count.
                int total = __shfl_sync(
                    group_mask, prefix, 3, 4
                );

                int base = 0;

                // One atomic allocation for all survivors
                // belonging to this query fragment.
                if (thread_in_group == 0) {

                    base = atomicAdd(
                        &survivor_counts[q],
                        total
                    );
                }

                base = __shfl_sync(
                    group_mask, base, 0, 4
                );

                // Convert inclusive to exclusive prefix.
                int pos = base + prefix - local_count;

                // Write only surviving candidates.
                while (keep_bits != 0) {

                    int bit = __ffs(keep_bits) - 1;

                    int cr = bit / 2;
                    int e = bit % 2;

                    int cLocal =
                        mma_c
                        + cr * 8
                        + thread_in_group * 2
                        + e;

                    if (pos < SPARSE_CAPACITY) {

                        survivor_indices[
                            (size_t)q *
                            SPARSE_CAPACITY + pos
                        ] = cBase + cLocal;
                    }

                    pos++;

                    keep_bits &= keep_bits - 1;
                }
            }
        }

        __syncthreads();
    }
}

__global__ void sparse_verify_kernel(
    const float* queries,
    const float* candidates,
    const int* survivor_indices,
    const int* survivor_counts,
    float* survivor_scores,
    int B, int D
) {
    int q = blockIdx.y;

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;

    int count = survivor_counts[q];

    // Overflow queries will use the fallback.
    if (count > SPARSE_CAPACITY) return;

    const float* qptr =
        queries + (size_t)q * D;

    size_t base =
        (size_t)q * SPARSE_CAPACITY;

    int first =
        blockIdx.x * VERIFY_WARPS + warp;

    int stride =
        gridDim.x * VERIFY_WARPS;

    // Each warp verifies one surviving pair at a time.
    for (int i = first; i < count; i += stride) {

        int c = 0;

        if (lane == 0) {
            c = survivor_indices[base + i];
        }

        c = __shfl_sync(FULL_MASK, c, 0);

        const float* cptr =
            candidates + (size_t)c * D;

        float score = 0.0f;

        for (int d = lane; d < D; d += 32) {

            score = fmaf(
                qptr[d],
                cptr[d],
                score
            );
        }

        // Warp-level dot-product reduction.
        for (int offset = 16;
             offset > 0;
             offset /= 2) {

            score += __shfl_xor_sync(
                FULL_MASK,
                score,
                offset
            );
        }

        if (lane == 0) {
            survivor_scores[base + i] = score;
        }
    }
}

__global__ void sparse_topk_kernel(
    float* survivor_scores,
    const int* survivor_indices,
    const int* survivor_counts,
    float* out_scores,
    int* out_indices,
    int k
) {
    __shared__ float WarpBest[8];
    __shared__ int WarpPos[8];
    __shared__ int WarpIndex[8];

    __shared__ int WinnerPos;

    int q = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid / 32;
    int lane = tid % 32;

    int count = survivor_counts[q];

    if (count > SPARSE_CAPACITY) return;

    size_t base =
        (size_t)q * SPARSE_CAPACITY;

    size_t out_base = (size_t)q * k;

    for (int r = 0; r < k; r++) {

        float best = -INFINITY;
        int best_pos = -1;
        int best_index = INT_MAX;

        // Search only the compact survivor list.
        for (int i = tid; i < count; i += blockDim.x) {

            float s = survivor_scores[base + i];
            int index = survivor_indices[base + i];

            if (s > best ||
                (s == best &&
                 s != -INFINITY &&
                 index < best_index)) {

                best = s;
                best_pos = i;
                best_index = index;
            }
        }

        // Warp-level reduction.
        for (int offset = 16;
             offset > 0;
             offset /= 2) {

            float other = __shfl_xor_sync(
                FULL_MASK, best, offset
            );

            int other_pos = __shfl_xor_sync(
                FULL_MASK, best_pos, offset
            );

            int other_index = __shfl_xor_sync(
                FULL_MASK, best_index, offset
            );

            if (other > best ||
                (other == best &&
                 other_index < best_index)) {

                best = other;
                best_pos = other_pos;
                best_index = other_index;
            }
        }

        if (lane == 0) {

            WarpBest[warp] = best;
            WarpPos[warp] = best_pos;
            WarpIndex[warp] = best_index;
        }

        __syncthreads();

        // First warp reduces the eight warp winners.
        if (warp == 0) {

            best =
                lane < 8
                ? WarpBest[lane]
                : -INFINITY;

            best_pos =
                lane < 8
                ? WarpPos[lane]
                : -1;

            best_index =
                lane < 8
                ? WarpIndex[lane]
                : INT_MAX;

            for (int offset = 16;
                 offset > 0;
                 offset /= 2) {

                float other = __shfl_xor_sync(
                    FULL_MASK, best, offset
                );

                int other_pos = __shfl_xor_sync(
                    FULL_MASK, best_pos, offset
                );

                int other_index = __shfl_xor_sync(
                    FULL_MASK, best_index, offset
                );

                if (other > best ||
                    (other == best &&
                     other_index < best_index)) {

                    best = other;
                    best_pos = other_pos;
                    best_index = other_index;
                }
            }

            if (lane == 0) {

                WinnerPos = best_pos;

                out_scores[out_base + r] = best;

                out_indices[out_base + r] =
                    best_pos >= 0 ? best_index : -1;

                if (best_pos >= 0) {

                    survivor_scores[base + best_pos] =
                        -INFINITY;
                }
            }
        }

        __syncthreads();

        // No remaining valid candidates.
        if (WinnerPos < 0) {

            if (tid == 0) {

                for (int t = r + 1; t < k; t++) {

                    out_scores[out_base + t] =
                        -INFINITY;

                    out_indices[out_base + t] = -1;
                }
            }

            break;
        }
    }
}

__global__ void overflow_fallback_kernel(
    const float* queries,
    const float* candidates,
    const int* query_labels,
    const int* candidate_labels,
    const int* survivor_counts,
    float* out_scores,
    int* out_indices,
    int N, int D, int k
) {
    int q = blockIdx.x;

    // Normal queries require no fallback work.
    if (survivor_counts[q] <= SPARSE_CAPACITY)
        return;

    __shared__ float Q[MAX_DIM];

    __shared__ float BestScores[TILE];
    __shared__ int BestIndices[TILE];

    __shared__ float BatchScores[BLOCK_THREADS];

    int tid = threadIdx.x;

    const float* qptr =
        queries + (size_t)q * D;

    int qlabel = query_labels[q];

    // Cache the query.
    for (int d = tid; d < D; d += blockDim.x) {
        Q[d] = qptr[d];
    }

    // Initialize running top-k.
    if (tid < k) {
        BestScores[tid] = -INFINITY;
        BestIndices[tid] = -1;
    }

    __syncthreads();

    // Process candidates in batches.
    for (int base = 0; base < N;
         base += blockDim.x) {

        int c = base + tid;

        float score = -INFINITY;

        if (c < N &&
            candidate_labels[c] != qlabel) {

            const float* cptr =
                candidates + (size_t)c * D;

            score = 0.0f;

            for (int d = 0; d < D; d++) {
                score = fmaf(Q[d], cptr[d], score);
            }
        }

        BatchScores[tid] = score;

        __syncthreads();

        // Update running top-k.
        if (tid == 0) {

            int count = min(
                (int)blockDim.x,
                N - base
            );

            for (int i = 0; i < count; i++) {

                float s = BatchScores[i];
                int index = base + i;

                if (s == -INFINITY)
                    continue;

                if (s < BestScores[k - 1])
                    continue;

                if (s == BestScores[k - 1] &&
                    BestIndices[k - 1] >= 0 &&
                    index >= BestIndices[k - 1])
                    continue;

                int pos = k - 1;

                while (pos > 0 &&
                    (s > BestScores[pos - 1] ||
                     (s == BestScores[pos - 1] &&
                      index < BestIndices[pos - 1]))) {

                    BestScores[pos] =
                        BestScores[pos - 1];

                    BestIndices[pos] =
                        BestIndices[pos - 1];

                    pos--;
                }

                BestScores[pos] = s;
                BestIndices[pos] = index;
            }
        }

        __syncthreads();
    }

    if (tid < k) {

        out_scores[(size_t)q * k + tid] =
            BestScores[tid];

        out_indices[(size_t)q * k + tid] =
            BestIndices[tid];
    }
}