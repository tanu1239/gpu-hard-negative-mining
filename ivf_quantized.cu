#include <cuda_runtime.h>
#include "args.h"
#include "dataset.h"
#include "topk.cuh" // tiled_fused_kernel, merge_topk_kernel and their host helpers
#include "quantized_topk.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

#define SCAN_THREADS 256
#define SCAN_WARPS (SCAN_THREADS / WARP_SIZE) // 8 warps
#define CANDS_PER_WARP 4 // candidates each warp scores per loop iteration (loads in flight together)
#define QUERIES_PER_PASS 4 // most queries a scan block holds in shared memory at once
#define PREFIX_THREADS 1024 // how many threads the prefix sum kernel uses 

//Takes in probe_ids which contains the clusters each query choose
 __global__ void count_kernel(const int* probe_ids, int* counts, int num_slots) {
      int slot = blockIdx.x * blockDim.x + threadIdx.x;
      //we have one thread per (query, cluster) pair
      if (slot < num_slots) {
        atomicAdd(&counts[probe_ids[slot]], 1); //looks up which cluster the slot choses and adds 1
      }
      // counts[c] = how many queries chose cluster c 
  }

//One block of PREFIX_THREADS threads. This turns counts in starting positions.
// Gives each cluster its own section of list. A cluster's section starts after all the 
// earlier cluster's section
__global__ void prefix_sum_kernel(const int* counts, int* starts, int* cursor, int C) {
    __shared__ int s_sum[PREFIX_THREADS];
    int tid = threadIdx.x;
    int per = (C + PREFIX_THREADS - 1) / PREFIX_THREADS;  // clusters per thread (4096/1024 = 4)
    int lo = min(tid * per, C);
    int hi = min(lo + per, C);

    // Each thread adds up its own clusters
    int sum = 0;
    for (int c = lo; c < hi; c++) {
        sum += counts[c];
    }
    s_sum[tid] = sum;
    __syncthreads();

    // running totals of the 1024 thread sums (each round, we round the value off values back)
    for (int off = 1; off < PREFIX_THREADS; off *= 2) {
        int v = (tid >= off) ? s_sum[tid - off] : 0;
        __syncthreads();
        s_sum[tid] += v;
        __syncthreads();
    }

    // each thread writes the starts of its own clusters
    int run = s_sum[tid] - sum; // total of everything before this thread's clusters
    for (int c = lo; c < hi; c++) {
        starts[c] = run;
        cursor[c] = run;
        run += counts[c];
    }
    if (tid == PREFIX_THREADS - 1) starts[C] = s_sum[tid];

    // start[c] = where cluster c's section of lists begins (kept for scan kernel)
    // cursor[c] = a copy that fill_kernel moves as it fills the section
}

// put each slot (one query, chosen cluster pair) into its cluster's section of list
// One thread per slot/(query, cluster) pair
__global__ void fill_kernel(const int* probe_ids, int* cursor, int* list, int num_slots) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < num_slots) {
        //probe_ids[slot] is the cluster this slot choses
        //cursor[idx] is the next free position in cluster idx's section
        int pos = atomicAdd(&cursor[probe_ids[slot]], 1);
        list[pos] = slot;
    }
}


//One block per cluster. We score every member against every query that chose that cluster,
// so each clsuter is read from memory once instead of once per query
// Queries are loaded qdb at a time 
__global__ void ivf_scan_kernel(
    const float* queries,
    const float* candidates, // sorted by cluster from preprocessing
    const int* query_labels,
    const int* candidate_labels,
    const int* offsets, // cluster c owns rows [offsets[c], offsets[c+1])
    const int* starts, // cluster c's slots are list[starts[c] .. starts[c+1])
    const int* list, // slots grouped by cluster (from fill_kernel)
    float* partial_scores, // B x nprobe lists of k
    int* partial_indices,
    int D, int nprobe, int k, int max_cluster, int qpb
) {

    extern __shared__ __align__(16) unsigned char smem[];
    float* s_query = (float*)smem;
    float* s_scores = s_query + qpb * D; // qpb rows of max_cluster scores
    int* s_slot = (int*)(s_scores + qpb * max_cluster); 
    int* s_qlabel = s_slot + qpb;

    //A block is a cluster
    int cluster = blockIdx.x;
    int list_start = starts[cluster];
    int num_queries = starts[cluster + 1] - list_start;
    if (num_queries == 0) return; // nobody chose this cluster

    int tid = threadIdx.x;
    int warp = tid / WARP_SIZE;
    int lane = tid % WARP_SIZE; // each lane covers 4 dimensions (one float4)
    int start = offsets[cluster];
    int size = offsets[cluster + 1] - start;
    const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4* s_query4 = reinterpret_cast<const float4*>(s_query);

    // Handle this cluster's queries qpb at a time (because of limited shared mem)
    for (int first = 0; first < num_queries; first += qpb) {
        int nq = min(qpb, num_queries - first); // queries in this pass

        // load this pass's queries into shared memory
        for (int idx = tid; idx < nq * D; idx += blockDim.x) {
            int qi = idx / D;
            int q = list[list_start + first + qi] / nprobe;
            s_query[idx] = queries[(size_t)q * D + idx % D];
        }

        if (tid < nq) {
            int slot = list[list_start + first + tid];
            s_slot[tid] = slot; //where the results go
            s_qlabel[tid] = query_labels[slot / nprobe]; //that query's label
        }
        __syncthreads();

        // The 8 warps split the candidates, 4 at a time (warp 0 takes 0-3, then 32-35 ...). A warp
        // loads its 4 candidates once into registers (each lane holds 4 dimensions of each,
        // one coalesced float4 load per candidate), then loops over the queries in shared memory,
        // computing each query x candidate dot product and writing it to that query's row.
        // So each candidate is read from global memory once per pass, not once per query.
        // fill s_scores, a table with one row per query in this pass and one column per
        // candidate in the cluster (-inf where the labels match).

        for (int base = warp * CANDS_PER_WARP; base < size; base += SCAN_WARPS * CANDS_PER_WARP) {
            // base = first of this warp's 4 candidates
            float4 c4[CANDS_PER_WARP];
            int clabel[CANDS_PER_WARP];

            // loads, for each of the warp's 4 candidates, this lane's four numbers (and its label)
            for (int u = 0; u < CANDS_PER_WARP; u++) {
                int i = base + u;
                c4[u] = (i < size && lane * 4 < D)
                    ? reinterpret_cast<const float4*>(candidates + (size_t)(start + i) * D)[lane]
                    : zero4;
                clabel[u] = (i < size) ? candidate_labels[start + i] : 0;
            }

            for (int qi = 0; qi < nq; qi++) {
                //Get this lane's 4 numbers of the query
                const float4 q4 = (lane * 4 < D) ? s_query4[qi * (D / 4) + lane] : zero4;

                // this lane's piece of each dot product
                float partial[CANDS_PER_WARP];
                for (int u = 0; u < CANDS_PER_WARP; u++)
                    partial[u] = q4.x * c4[u].x + q4.y * c4[u].y + q4.z * c4[u].z + q4.w * c4[u].w;

                // add up the 32 lanes' pieces, for all the candidates at once
                for (int offset = 16; offset > 0; offset /= 2) {
                    for (int u = 0; u < CANDS_PER_WARP; u++) {
                        partial[u] += __shfl_xor_sync(FULL_MASK, partial[u], offset);
                    }
                }

                // lane 0 stores the scores in this query's row
                if (lane == 0) {
                    for (int u = 0; u < CANDS_PER_WARP; u++) {
                        int i = base + u;
                        if (i < size) // same label candidates are not negatives
                            s_scores[qi * max_cluster + i] = (clabel[u] != s_qlabel[qi]) ? partial[u] : -INFINITY;
                    }
                }
            }
        }
        __syncthreads();

        // one warp per query in this pass (warp 0 takes query 0, warp 1 query 1)
        // Each warp finds the best score in its query's row, writes it out, sets it to -inf,
        // and repeats k times, so it writes that query's top k for this cluster.
        for (int qi = warp; qi < nq; qi += SCAN_WARPS) {
            float* scores = s_scores + qi * max_cluster; // this query's row
            int slot = s_slot[qi];
            for (int r = 0; r < k; r++) {
                // each lane's best over its positions (lane, lane + 32, ...)
                float best = -INFINITY;
                int best_pos = -1;
                for (int i = lane; i < size; i += WARP_SIZE) {
                    if (scores[i] > best) {
                        best = scores[i];
                        best_pos = i;
                    }
                }

                // best within the warp; xor shuffles leave every lane with the same winner
                for (int offset = 16; offset > 0; offset /= 2) {
                    float other_score = __shfl_xor_sync(FULL_MASK, best, offset);
                    int other_pos = __shfl_xor_sync(FULL_MASK, best_pos, offset);
                    if (other_score > best || (other_score == best && other_pos < best_pos)) {
                        best = other_score;
                        best_pos = other_pos;
                    }
                }
                // lane 0 writes it to this slot's list (slot = q * nprobe + j) and removes it
                if (lane == 0) {
                    bool found = (best_pos >= 0 && best != -INFINITY);
                    int out = slot * k + r;
                    partial_scores[out] = best;
                    partial_indices[out] = found ? start + best_pos : -1; // position -> candidate row
                    if (found) scores[best_pos] = -INFINITY;
                }
                __syncwarp(); // the whole warp sees the removal before the next round
            }
        }
        __syncthreads(); // finished with shared memory before the next pass overwrites it
    } // end of pass loop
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

    // shared memory for the scan kernel: per query, its vector + a score per member of the
    // largest cluster + its slot and label. Fit up to QUERIES_PER_PASS queries in 47 KB.
    int max_cluster = 0;
    for (int c = 0; c < C; c++)
        max_cluster = std::max(max_cluster, data.offsets[c + 1] - data.offsets[c]);
    const size_t smem_per_query = (size_t)(D + max_cluster) * sizeof(float) + 2 * sizeof(int);
    const int qpb = (int)std::min<size_t>(QUERIES_PER_PASS, (47 * 1024) / smem_per_query);
    require(qpb >= 1, "largest cluster doesn't fit in shared memory (use more clusters)");
    const size_t scan_smem = qpb * smem_per_query;
    const int num_slots = B * nprobe; // one slot per (query, chosen cluster)

    // centroids get label -1, which never equals a query's label, so no centroid is masked
    std::vector<int> h_centroid_labels(C, -1);

    // GPU pointers
    float *d_queries, *d_candidates, *d_centroids;
    int *d_query_labels, *d_candidate_labels, *d_centroid_labels, *d_offsets;
    float *d_probe_scores, *d_scan_scores, *d_topk_scores;
    int *d_probe_ids, *d_scan_indices, *d_topk_indices;
    int *d_counts, *d_starts, *d_cursor, *d_list; // group step: slots grouped by cluster
    int8_t *d_quant_candidates, *d_quant_queries;
    float *d_candidate_scales, *d_query_scales;
    float *d_candidate_errors, *d_query_errors;
    float *d_thresholds;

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
    CUDA_CHECK(cudaMalloc((void**)&d_counts, C * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_starts, (C + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_cursor, C * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_list, (size_t)num_slots * sizeof(int)));
    CUDA_CHECK(cudaMalloc(
        (void**)&d_quant_candidates,
        (size_t)N * D * sizeof(int8_t)
    ));
    
    CUDA_CHECK(cudaMalloc(
        (void**)&d_quant_queries,
        (size_t)B * D * sizeof(int8_t)
    ));
    
    CUDA_CHECK(cudaMalloc(
        (void**)&d_candidate_scales,
        N * sizeof(float)
    ));
    
    CUDA_CHECK(cudaMalloc(
        (void**)&d_query_scales,
        B * sizeof(float)
    ));
    
    CUDA_CHECK(cudaMalloc(
        (void**)&d_candidate_errors,
        N * sizeof(float)
    ));
    
    CUDA_CHECK(cudaMalloc(
        (void**)&d_query_errors,
        B * sizeof(float)
    ));
    
    CUDA_CHECK(cudaMalloc(
        (void**)&d_thresholds,
        B * sizeof(float)
    ));

    // step 1 workspace: top-nprobe centroids per query, via the brute-force pipeline
    FusedTopk probe_work = alloc_fused_topk(B, C, D, nprobe);
    // step 3 workspace: merge nprobe lists per query
    MergeBuffers final_merge = alloc_merge_buffers(B, nprobe, k);
    FusedTopk quant_work = alloc_fused_topk(B, N, D, k);
    int* d_survivor_indices;
    int* d_survivor_counts;
    float* d_survivor_scores;
    std::vector<int> h_survivor_counts(B);
    float* d_exact_scores;
    int* d_exact_indices;

    CUDA_CHECK(cudaMalloc(
        (void**)&d_exact_scores,
        (size_t)B * k * sizeof(float)
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_exact_indices,
        (size_t)B * k * sizeof(int)
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_survivor_indices,
        (size_t)B * SPARSE_CAPACITY * sizeof(int)
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_survivor_counts,
        B * sizeof(int)
    ));

    CUDA_CHECK(cudaMalloc(
        (void**)&d_survivor_scores,
        (size_t)B * SPARSE_CAPACITY * sizeof(float)
    ));

    // copy inputs from CPU to GPU
    CUDA_CHECK(cudaMemcpy(d_queries, data.queries.data(), (size_t)B * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_candidates, data.candidates.data(), (size_t)N * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroids, data.centroids.data(), (size_t)C * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_query_labels, data.query_labels.data(), B * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_candidate_labels, data.candidate_labels.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroid_labels, h_centroid_labels.data(), C * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_offsets, data.offsets.data(), (C + 1) * sizeof(int), cudaMemcpyHostToDevice));
    const int quant_threads = 256;
    const int vectors_per_block = quant_threads / 32;

    quantize_vectors<<<
        (N + vectors_per_block - 1) / vectors_per_block,
        quant_threads
    >>>(
        d_candidates,
        d_quant_candidates,
        d_candidate_scales,
        d_candidate_errors,
        N,
        D
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // the four steps
    auto choose_clusters = [&]() {
        run_fused_topk(probe_work, d_queries, d_centroids, d_query_labels, d_centroid_labels,
                       d_probe_scores, d_probe_ids);
    };
    // group: count per cluster -> starts (prefix sum) -> fill list (one thread per slot)
    auto group = [&]() {
        const int threads = 256;
        const int blocks = (num_slots + threads - 1) / threads;
        CUDA_CHECK(cudaMemsetAsync(d_counts, 0, C * sizeof(int)));
        count_kernel<<<blocks, threads>>>(d_probe_ids, d_counts, num_slots);
        prefix_sum_kernel<<<1, PREFIX_THREADS>>>(d_counts, d_starts, d_cursor, C);
        fill_kernel<<<blocks, threads>>>(d_probe_ids, d_cursor, d_list, num_slots);
        CUDA_CHECK(cudaGetLastError());
    };
    // scan: one block per cluster
    auto scan = [&]() {
        ivf_scan_kernel<<<C, SCAN_THREADS, scan_smem>>>(
            d_queries, d_candidates, d_query_labels, d_candidate_labels,
            d_offsets, d_starts, d_list, d_scan_scores, d_scan_indices,
            D, nprobe, k, max_cluster, qpb
        );
        CUDA_CHECK(cudaGetLastError());
    };
    auto merge = [&]() {
        merge_lists(d_scan_scores, d_scan_indices, B, nprobe, k, final_merge,
                    d_topk_scores, d_topk_indices);
    };
    auto quantized_scan = [&](unsigned long long* survivor_count = nullptr) {

        dim3 blocks(
            (B + QUERIES_PER_BLOCK - 1) / QUERIES_PER_BLOCK,
            quant_work.num_tiles
        );
    
        tiled_quantized_kernel<<<blocks, BLOCK_THREADS>>>(
            d_queries,
            d_candidates,
            d_quant_queries,
            d_quant_candidates,
            d_query_scales,
            d_candidate_scales,
            d_query_errors,
            d_candidate_errors,
            d_thresholds,
            d_query_labels,
            d_candidate_labels,
            quant_work.partial_scores,
            quant_work.partial_indices,
            B,
            N,
            D,
            k,
            quant_work.num_tiles,
            survivor_count
        );
    
        CUDA_CHECK(cudaGetLastError());
    };
    
    auto quantized_merge = [&]() {
    
        merge_lists(
            quant_work.partial_scores,
            quant_work.partial_indices,
            B,
            quant_work.num_tiles,
            k,
            quant_work.merge,
            d_exact_scores,
            d_exact_indices
        );
    };
    auto sparse_screen = [&]() {

        CUDA_CHECK(cudaMemsetAsync(
            d_survivor_counts,
            0,
            B * sizeof(int)
        ));
    
        dim3 blocks(
            (B + QUERIES_PER_BLOCK - 1)
                / QUERIES_PER_BLOCK,
            quant_work.num_tiles
        );
    
        sparse_screen_kernel<<<blocks, BLOCK_THREADS>>>(
            d_quant_queries,
            d_quant_candidates,
            d_query_scales,
            d_candidate_scales,
            d_query_errors,
            d_candidate_errors,
            d_thresholds,
            d_query_labels,
            d_candidate_labels,
            d_survivor_indices,
            d_survivor_counts,
            B,
            N,
            D
        );
    
        CUDA_CHECK(cudaGetLastError());
    };
    
    auto sparse_verify = [&]() {
    
        dim3 blocks(8, B);
    
        sparse_verify_kernel<<<blocks, VERIFY_THREADS>>>(
            d_queries,
            d_candidates,
            d_survivor_indices,
            d_survivor_counts,
            d_survivor_scores,
            B,
            D
        );
    
        CUDA_CHECK(cudaGetLastError());
    };
    
    auto sparse_topk = [&]() {
    
        sparse_topk_kernel<<<B, 256>>>(
            d_survivor_scores,
            d_survivor_indices,
            d_survivor_counts,
            d_exact_scores,
            d_exact_indices,
            k
        );
    
        CUDA_CHECK(cudaGetLastError());
    };
    auto sparse_pipeline = [&]() {

        sparse_screen();
    
        CUDA_CHECK(cudaMemcpy(
            h_survivor_counts.data(),
            d_survivor_counts,
            B * sizeof(int),
            cudaMemcpyDeviceToHost
        ));
    
        bool overflow = false;
    
        for (int count : h_survivor_counts) {
    
            if (count > SPARSE_CAPACITY) {
                overflow = true;
                break;
            }
        }
    
        if (overflow) {
    
            // Existing exact implementation.
            quantized_scan();
            quantized_merge();
    
        } else {
    
            sparse_verify();
            sparse_topk();
        }
    };
    auto run = [&]() {
        choose_clusters();
        group();
        scan();
        merge();

        extract_thresholds<<<(B + 255) / 256, 256>>>(
            d_topk_scores,
            d_topk_indices,
            d_thresholds,
            B,
            k
        );

        CUDA_CHECK(cudaGetLastError());

        quantize_vectors<<<
            (B + vectors_per_block - 1) / vectors_per_block,
            quant_threads
        >>>(
            d_queries,
            d_quant_queries,
            d_query_scales,
            d_query_errors,
            B,
            D
        );

        CUDA_CHECK(cudaGetLastError());

        sparse_pipeline();
    };

    // Warm-up
    for (int i = 0; i < 20; i++) run();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark the whole pipeline, then each step on its own (each step reuses the
    // previous step's output still sitting in its buffer)
    float total_ms = time_ms(run, iterations);
    float choose_ms = time_ms(choose_clusters, iterations);
    float group_ms = time_ms(group, iterations);
    float scan_ms = time_ms(scan, iterations);
    float merge_ms = time_ms(merge, iterations);
    float sparse_screen_ms = time_ms(sparse_screen, iterations);

    float sparse_verify_ms = time_ms(sparse_verify, iterations);

    // sparse_topk modifies survivor_scores,
    // so restore scores before every top-k run.
    float verify_topk_ms = time_ms([&]() {

        sparse_verify();
        sparse_topk();

    }, iterations);

    float sparse_topk_ms = verify_topk_ms - sparse_verify_ms;

    float sparse_pipeline_ms = time_ms(sparse_pipeline, iterations);

    printf("B=%d N=%d D=%d k=%d C=%d nprobe=%d (largest cluster %d, %d queries per scan pass)\n",
           B, N, D, k, C, nprobe, max_cluster, qpb);
    printf("Average latency: %.4f ms\n", total_ms);
    printf("  choose clusters %.4f ms | group %.4f ms | scan %.4f ms | merge %.4f ms\n",
           choose_ms, group_ms, scan_ms, merge_ms);
    printf("  Sparse screening: %.4f ms\n", sparse_screen_ms);
    printf("  Sparse verification: %.4f ms\n", sparse_verify_ms);
    printf("  Sparse top-k (estimated): %.4f ms\n", sparse_topk_ms);
    printf("  Sparse pipeline: %.4f ms\n", sparse_pipeline_ms);
    CUDA_CHECK(cudaMemcpy(
        h_survivor_counts.data(),
        d_survivor_counts,
        B * sizeof(int),
        cudaMemcpyDeviceToHost
    ));
    
    unsigned long long h_survivor_count = 0;
    int max_survivors = 0;
    int overflow_queries = 0;
    
    for (int count : h_survivor_counts) {
    
        h_survivor_count += count;
    
        max_survivors =
            std::max(max_survivors, count);
    
        if (count > SPARSE_CAPACITY) {
            overflow_queries++;
        }
    }
    
    unsigned long long total_pairs =
        (unsigned long long)B * N;
    
    double survivor_rate =
        (double)h_survivor_count / total_pairs;
    
    printf(
        "Total query-candidate pairs: %llu\n",
        total_pairs
    );
    
    printf(
        "Surviving pairs: %llu\n",
        h_survivor_count
    );
    
    printf(
        "Survivor rate: %.6f%%\n",
        survivor_rate * 100.0
    );
    
    printf(
        "Maximum survivors per query: %d\n",
        max_survivors
    );
    
    printf(
        "Overflow queries: %d\n",
        overflow_queries
    );

    // Copy outputs to CPU
    std::vector<float> h_scores((size_t)B * k);
    std::vector<int> h_indices((size_t)B * k);
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_exact_scores, (size_t)B * k * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_indices.data(), d_exact_indices, (size_t)B * k * sizeof(int), cudaMemcpyDeviceToHost));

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

    // quantization errors start
    std::vector<float> h_errors(N);

    CUDA_CHECK(cudaMemcpy(
        h_errors.data(),
        d_candidate_errors,
        N * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    double avg_error = 0.0;
    float max_error = 0.0f;

    for (float e : h_errors) {
        avg_error += e;
        max_error = std::max(max_error, e);
    }

    avg_error /= N;

    printf("Average quantization error: %.8f\n", avg_error);
    printf("Maximum quantization error: %.8f\n", max_error);
    // quantization errors end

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
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_starts));
    CUDA_CHECK(cudaFree(d_cursor));
    CUDA_CHECK(cudaFree(d_list));
    free_fused_topk(probe_work);
    free_merge_buffers(final_merge);
    CUDA_CHECK(cudaFree(d_quant_candidates));
    CUDA_CHECK(cudaFree(d_quant_queries));
    CUDA_CHECK(cudaFree(d_candidate_scales));
    CUDA_CHECK(cudaFree(d_query_scales));
    CUDA_CHECK(cudaFree(d_candidate_errors));
    CUDA_CHECK(cudaFree(d_query_errors));
    CUDA_CHECK(cudaFree(d_thresholds));
    free_fused_topk(quant_work);
    CUDA_CHECK(cudaFree(d_exact_scores));
    CUDA_CHECK(cudaFree(d_exact_indices));
    CUDA_CHECK(cudaFree(d_survivor_indices));
    CUDA_CHECK(cudaFree(d_survivor_counts));
    CUDA_CHECK(cudaFree(d_survivor_scores));

    return (valid && scores_ok) ? 0 : 1;
}