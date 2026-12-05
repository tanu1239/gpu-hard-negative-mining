#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cfloat>
#include <cub/cub.cuh>
#include <chrono>
#include <cstdio>

#define THREADS 256
#define QUERY_TILE 32
#define CANDIDATE_TILE 256
#define CANDIDATES_PER_PASS 32
#define WARPS_PER_BLOCK 8
#define QUERIES_PER_WARP 4

const int B = 32;
const int N = 100000;
const int D = 128;
const int K = 10;

const int C = 32;
const int NPROBE = 4;
const int KMEANS_ITERS = 10;

void generate_embeddings(float* data, int n, int d, int seed = 42) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (int i = 0; i < n; i++) {
        float norm = 0.0f;

        for (int j = 0; j < d; j++) {
            float x = dist(rng);
            data[i * d + j] = x;
            norm += x * x;
        }

        norm = sqrtf(norm);

        for (int j = 0; j < d; j++) {
            data[i * d + j] /= norm;
        }
    }
}

void initialize_centroids(
    const float* candidates,
    float* centroids,
    int n,
    int d,
    int c
) {
    std::vector<int> indices(n);
    std::iota(indices.begin(), indices.end(), 0);

    std::mt19937 rng(123);
    std::shuffle(indices.begin(), indices.end(), rng);

    for (int i = 0; i < c; i++) {
        int candidate_id = indices[i];

        for (int j = 0; j < d; j++) {
            centroids[i * d + j] =
                candidates[candidate_id * d + j];
        }
    }
}

__global__ void assign_clusters(
    const float* candidates,
    const float* centroids,
    int* assignments,
    int n,
    int d,
    int c
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    float best_score = -FLT_MAX;
    int best_cluster = -1;

    for (int cluster = 0; cluster < c; cluster++) {
        float score = 0.0f;

        for (int j = 0; j < d; j++) {
            score += candidates[i * d + j]
                   * centroids[cluster * d + j];
        }

        if (score > best_score) {
            best_score = score;
            best_cluster = cluster;
        }
    }

    assignments[i] = best_cluster;
}

__global__ void accumulate_centroids(
    const float* candidates,
    const int* assignments,
    float* sums,
    int* counts,
    int n,
    int d
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    int cluster = assignments[i];

    atomicAdd(&counts[cluster], 1);

    for (int j = 0; j < d; j++) {
        atomicAdd(
            &sums[cluster * d + j],
            candidates[i * d + j]
        );
    }
}

__global__ void update_centroids(
    float* centroids,
    const float* sums,
    const int* counts,
    int c,
    int d
) {
    int cluster = blockIdx.x * blockDim.x + threadIdx.x;

    if (cluster >= c) return;

    // keep the previous centroid if the cluster is empty
    if (counts[cluster] == 0) return;

    float norm = 0.0f;

    // compute average embedding
    for (int j = 0; j < d; j++) {
        float value = sums[cluster * d + j]
                    / counts[cluster];

        centroids[cluster * d + j] = value;
        norm += value * value;
    }

    norm = sqrtf(norm);

    // normalize centroid
    if (norm > 0.0f) {
        for (int j = 0; j < d; j++) {
            centroids[cluster * d + j] /= norm;
        }
    }
}

__global__ void build_histogram(
    const int* assignments,
    int* counts,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    int cluster = assignments[i];

    atomicAdd(&counts[cluster], 1);
}

__global__ void scatter_candidates(
    const int* assignments,
    int* write_positions,
    int* candidate_ids,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    int cluster = assignments[i];

    int pos = atomicAdd(
        &write_positions[cluster], 1
    );

    candidate_ids[pos] = i;
}

__global__ void reorder_candidates(
    const float* candidates,
    const int* candidate_ids,
    float* sorted_candidates,
    int n,
    int d
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n * d) return;

    int pos = i / d;
    int dim = i % d;

    int original_id = candidate_ids[pos];

    sorted_candidates[i] =
        candidates[original_id * d + dim];
}

__global__ void select_query_clusters(
    const float* queries,
    const float* centroids,
    int* query_clusters,
    int b,
    int d,
    int c
) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;

    if (q >= b) return;

    float best_scores[NPROBE];
    int best_clusters[NPROBE];

    for (int p = 0; p < NPROBE; p++) {
        best_scores[p] = -FLT_MAX;
        best_clusters[p] = -1;
    }

    for (int cluster = 0; cluster < c; cluster++) {

        float score = 0.0f;

        // compute query-centroid similarity
        for (int j = 0; j < d; j++) {
            score += queries[q * d + j]
                   * centroids[cluster * d + j];
        }

        // insert into sorted top-nprobe list
        for (int p = 0; p < NPROBE; p++) {

            if (score > best_scores[p]) {

                for (int r = NPROBE - 1; r > p; r--) {
                    best_scores[r] = best_scores[r - 1];
                    best_clusters[r] = best_clusters[r - 1];
                }

                best_scores[p] = score;
                best_clusters[p] = cluster;

                break;
            }
        }
    }

    for (int p = 0; p < NPROBE; p++) {
        query_clusters[q * NPROBE + p] =
            best_clusters[p];
    }
}

__global__ void scatter_queries(
    const int* query_clusters,
    int* write_positions,
    int* query_pair_ids,
    int num_pairs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_pairs) return;

    int cluster = query_clusters[i];

    int pos = atomicAdd(&write_positions[cluster], 1);

    query_pair_ids[pos] = i;
}

struct WorkItem {
    int cluster;
    int query_start;
    int candidate_start;
    int tile_id;
};

__device__ __forceinline__ void insert_topk(
    float score,
    int id,
    float* best_scores,
    int* best_ids
) {
    if (score <= best_scores[K - 1]) return;

    int pos = K - 1;

    while (pos > 0 && score > best_scores[pos - 1]) {

        best_scores[pos] = best_scores[pos - 1];
        best_ids[pos] = best_ids[pos - 1];

        pos--;
    }

    best_scores[pos] = score;
    best_ids[pos] = id;
}

__global__ void grouped_similarity(
    const float* queries,
    const float* sorted_candidates,
    const int* candidate_ids,
    const int* candidate_offsets,
    const int* query_offsets,
    const int* query_pair_ids,
    const int* query_labels,
    const int* candidate_labels,
    const WorkItem* work_items,
    float* partial_scores,
    int* partial_ids,
    int max_tiles
) {
    WorkItem item = work_items[blockIdx.x];

    int cluster = item.cluster;

    int tid = threadIdx.x;
    int warp = tid / 32;
    int lane = tid % 32;

    __shared__ float shared_queries[QUERY_TILE][D];

    __shared__ float shared_candidates
        [CANDIDATES_PER_PASS][D];

    __shared__ int shared_query_ids[QUERY_TILE];

    __shared__ int shared_query_labels[QUERY_TILE];

    __shared__ int shared_candidate_ids[32];
    __shared__ int shared_candidate_labels[32];

    __shared__ float warp_scores[WARPS_PER_BLOCK][32];

    int query_end = query_offsets[cluster + 1];

    int candidate_end =
        candidate_offsets[cluster + 1];

    // load query IDs and labels
    if (tid < QUERY_TILE) {

        int pos = item.query_start + tid;

        if (pos < query_end) {

            int pair_id = query_pair_ids[pos];
            int q = pair_id / NPROBE;

            shared_query_ids[tid] = q;
            shared_query_labels[tid] = query_labels[q];

        } else {

            shared_query_ids[tid] = -1;
            shared_query_labels[tid] = -1;
        }
    }

    __syncthreads();

    // cooperatively load query embeddings
    for (int i = tid; i < QUERY_TILE * D;
         i += blockDim.x) {

        int q = i / D;
        int dim = i % D;

        int query_id = shared_query_ids[q];

        shared_queries[q][dim] =
            query_id >= 0
            ? queries[query_id * D + dim]
            : 0.0f;
    }

    __syncthreads();

    // local top-k for four queries per warp
    float best_scores[QUERIES_PER_WARP][K];
    int best_ids[QUERIES_PER_WARP][K];

    if (lane == 0) {

        for (int q = 0; q < QUERIES_PER_WARP; q++) {

            for (int k = 0; k < K; k++) {

                best_scores[q][k] = -FLT_MAX;
                best_ids[q][k] = -1;
            }
        }
    }

    // process candidate tile in passes of 32
    for (int pass = 0;
         pass < CANDIDATE_TILE / CANDIDATES_PER_PASS;
         pass++) {

        int pass_start =
            item.candidate_start
            + pass * CANDIDATES_PER_PASS;

        // load candidate IDs and labels
        if (tid < CANDIDATES_PER_PASS) {

            int pos = pass_start + tid;

            if (pos < candidate_end) {

                int id = candidate_ids[pos];

                shared_candidate_ids[tid] = id;

                shared_candidate_labels[tid] =
                    candidate_labels[id];

            } else {

                shared_candidate_ids[tid] = -1;
                shared_candidate_labels[tid] = -1;
            }
        }

        // cooperatively load candidate embeddings
        for (int i = tid;
             i < CANDIDATES_PER_PASS * D;
             i += blockDim.x) {

            int candidate = i / D;
            int dim = i % D;

            int pos = pass_start + candidate;

            // XOR swizzling
            shared_candidates[candidate][dim ^ candidate] =
                pos < candidate_end
                ? sorted_candidates[pos * D + dim]
                : 0.0f;
        }

        __syncthreads();

        float scores[QUERIES_PER_WARP] = {0.0f};

        int query_base = warp * QUERIES_PER_WARP;

        // reuse candidate value across four queries
        #pragma unroll
        for (int dim = 0; dim < D; dim++) {

            float value =
                shared_candidates[lane][dim ^ lane];

            #pragma unroll
            for (int q = 0; q < QUERIES_PER_WARP; q++) {

                scores[q] += value *
                    shared_queries[query_base + q][dim];
            }
        }

        // local top-k selection
        for (int q = 0; q < QUERIES_PER_WARP; q++) {

            int local_query = query_base + q;

            bool valid =
                shared_query_ids[local_query] >= 0 &&
                shared_candidate_ids[lane] >= 0 &&
                shared_query_labels[local_query] !=
                    shared_candidate_labels[lane];

            warp_scores[warp][lane] =
                valid ? scores[q] : -FLT_MAX;

            __syncwarp();

            if (lane == 0 &&
                shared_query_ids[local_query] >= 0) {

                for (int j = 0; j < 32; j++) {

                    if (warp_scores[warp][j] != -FLT_MAX) {

                        insert_topk(
                            warp_scores[warp][j],
                            shared_candidate_ids[j],
                            best_scores[q],
                            best_ids[q]
                        );
                    }
                }
            }

            __syncwarp();
        }

        __syncthreads();
    }

    // write partial top-k lists
    if (lane == 0) {

        for (int q = 0; q < QUERIES_PER_WARP; q++) {

            int local_query =
                warp * QUERIES_PER_WARP + q;

            int pos =
                item.query_start + local_query;

            if (pos >= query_end) continue;

            int pair_id = query_pair_ids[pos];

            size_t base =
                ((size_t)pair_id * max_tiles
                + item.tile_id) * K;

            for (int k = 0; k < K; k++) {

                partial_scores[base + k] =
                    best_scores[q][k];

                partial_ids[base + k] =
                    best_ids[q][k];
            }
        }
    }
}

__global__ void initialize_results(
    float* scores,
    int* ids,
    size_t n
) {
    size_t i =
        (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    scores[i] = -FLT_MAX;
    ids[i] = -1;
}

__global__ void merge_query_topk(
    const float* partial_scores,
    const int* partial_ids,
    float* final_scores,
    int* final_ids,
    int max_tiles,
    int b
) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;

    if (q >= b) return;

    float best_scores[K];
    int best_ids[K];

    for (int k = 0; k < K; k++) {

        best_scores[k] = -FLT_MAX;
        best_ids[k] = -1;
    }

    for (int p = 0; p < NPROBE; p++) {

        int pair_id = q * NPROBE + p;

        for (int t = 0; t < max_tiles; t++) {

            size_t base =
                ((size_t)pair_id * max_tiles + t) * K;

            for (int k = 0; k < K; k++) {

                int id = partial_ids[base + k];

                if (id >= 0) {

                    insert_topk(
                        partial_scores[base + k],
                        id,
                        best_scores,
                        best_ids
                    );
                }
            }
        }
    }

    for (int k = 0; k < K; k++) {

        final_scores[q * K + k] = best_scores[k];
        final_ids[q * K + k] = best_ids[k];
    }
}

int main() {
    std::vector<int> h_query_labels(B);
    std::vector<int> h_candidate_labels(N);

    std::mt19937 label_rng(44);
    std::uniform_int_distribution<int> label_dist(0, 9);

    for (int q = 0; q < B; q++) {
        h_query_labels[q] = label_dist(label_rng);
    }

    for (int i = 0; i < N; i++) {
        h_candidate_labels[i] = label_dist(label_rng);
    }

    int* d_query_labels;
    int* d_candidate_labels;

    cudaMalloc(&d_query_labels, B * sizeof(int));
    cudaMalloc(&d_candidate_labels, N * sizeof(int));

    cudaMemcpy(
        d_query_labels,
        h_query_labels.data(),
        B * sizeof(int),
        cudaMemcpyHostToDevice
    );

    cudaMemcpy(
        d_candidate_labels,
        h_candidate_labels.data(),
        N * sizeof(int),
        cudaMemcpyHostToDevice
    );

    // CPU arrays
    std::vector<float> h_candidates(N * D);
    std::vector<float> h_centroids(C * D);
    std::vector<int> h_assignments(N);
    std::vector<float> h_queries(B * D);

    generate_embeddings(h_candidates.data(), N, D, 42);
    generate_embeddings(h_queries.data(), B, D, 43);

    initialize_centroids(
        h_candidates.data(),
        h_centroids.data(),
        N, D, C
    );

    // GPU arrays
    float* d_candidates;
    float* d_centroids;
    int* d_assignments;
    float* d_sums;
    int* d_counts;
    int* d_histogram;
    int* d_offsets;
    int* d_write_positions;
    int* d_candidate_ids;
    float* d_sorted_candidates;
    float* d_queries;
    int* d_query_clusters;
    int* d_query_histogram;
    int* d_query_offsets;
    int* d_query_write_positions;
    int* d_query_pair_ids;

    cudaMalloc(&d_query_histogram, (C + 1) * sizeof(int));
    cudaMalloc(&d_query_offsets, (C + 1) * sizeof(int));
    cudaMalloc(&d_query_write_positions, C * sizeof(int));
    cudaMalloc(&d_query_pair_ids, B * NPROBE * sizeof(int));
    cudaMalloc(&d_candidates, N * D * sizeof(float));
    cudaMalloc(&d_centroids, C * D * sizeof(float));
    cudaMalloc(&d_assignments, N * sizeof(int));
    cudaMalloc(&d_sums, C * D * sizeof(float));
    cudaMalloc(&d_counts, C * sizeof(int));
    cudaMalloc(&d_histogram, (C + 1) * sizeof(int));
    cudaMalloc(&d_offsets, (C + 1) * sizeof(int));
    cudaMalloc(&d_write_positions, C * sizeof(int));
    cudaMalloc(&d_candidate_ids, N * sizeof(int));
    cudaMalloc(
        &d_sorted_candidates,
        N * D * sizeof(float)
    );
    cudaMalloc(&d_queries, B * D * sizeof(float));
    cudaMalloc(&d_query_clusters, B * NPROBE * sizeof(int));

    cudaMemcpy(
        d_queries,
        h_queries.data(),
        B * D * sizeof(float),
        cudaMemcpyHostToDevice
    );
        

    // copy embeddings and centroids to GPU
    cudaMemcpy(
        d_candidates,
        h_candidates.data(),
        N * D * sizeof(float),
        cudaMemcpyHostToDevice
    );

    cudaMemcpy(
        d_centroids,
        h_centroids.data(),
        C * D * sizeof(float),
        cudaMemcpyHostToDevice
    );

    int cluster_blocks = (C + THREADS - 1) / THREADS;
    int blocks = (N + THREADS - 1) / THREADS;

    cudaDeviceSynchronize();

    auto build_start = std::chrono::steady_clock::now();

    for (int iter = 0; iter < KMEANS_ITERS; iter++) {

        // 1. Assign candidates to closest centroids
        assign_clusters<<<blocks, THREADS>>>(
            d_candidates,
            d_centroids,
            d_assignments,
            N, D, C
        );

        // 2. Reset sums and counts
        cudaMemset(d_sums, 0, C * D * sizeof(float));
        cudaMemset(d_counts, 0, C * sizeof(int));

        // 3. Accumulate embeddings per cluster
        accumulate_centroids<<<blocks, THREADS>>>(
            d_candidates,
            d_assignments,
            d_sums,
            d_counts,
            N, D
        );

        // 4. Compute new centroids
        update_centroids<<<cluster_blocks, THREADS>>>(
            d_centroids,
            d_sums,
            d_counts,
            C, D
        );
    }

    // final assignment using the final centroids
    assign_clusters<<<blocks, THREADS>>>(
        d_candidates,
        d_centroids,
        d_assignments,
        N, D, C
    );

    cudaMemset(d_histogram, 0, (C + 1) * sizeof(int));

    // 1. Histogram
    build_histogram<<<blocks, THREADS>>>(
        d_assignments,
        d_histogram,
        N
    );

    // 2. Exclusive scan
    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;

    cub::DeviceScan::ExclusiveSum(
        d_temp_storage,
        temp_storage_bytes,
        d_histogram,
        d_offsets,
        C + 1
    );

    cudaMalloc(&d_temp_storage, temp_storage_bytes);

    cub::DeviceScan::ExclusiveSum(
        d_temp_storage,
        temp_storage_bytes,
        d_histogram,
        d_offsets,
        C + 1
    );

    // copy offsets into mutable write positions
    cudaMemcpy(
        d_write_positions,
        d_offsets,
        C * sizeof(int),
        cudaMemcpyDeviceToDevice
    );

    // 3. Scatter
    scatter_candidates<<<blocks, THREADS>>>(
        d_assignments,
        d_write_positions,
        d_candidate_ids,
        N
    );

    int reorder_blocks = (N * D + THREADS - 1) / THREADS;

    reorder_candidates<<<reorder_blocks, THREADS>>>(
        d_candidates,
        d_candidate_ids,
        d_sorted_candidates,
        N, D
    );

    cudaDeviceSynchronize();

    auto build_end = std::chrono::steady_clock::now();

    double build_ms =
        std::chrono::duration<double, std::milli>(
            build_end - build_start
        ).count();

    printf("Index construction: %.4f ms\n", build_ms);

    auto search_start = std::chrono::steady_clock::now();

    int query_blocks = (B + THREADS - 1) / THREADS;

    select_query_clusters<<<query_blocks, THREADS>>>(
        d_queries,
        d_centroids,
        d_query_clusters,
        B, D, C
    );

    int num_pairs = B * NPROBE;

    int pair_blocks =
        (num_pairs + THREADS - 1) / THREADS;

    cudaMemset(
        d_query_histogram,
        0,
        (C + 1) * sizeof(int)
    );

    // histogram
    build_histogram<<<pair_blocks, THREADS>>>(
        d_query_clusters,
        d_query_histogram,
        num_pairs
    );

    // exclusive scan
    cub::DeviceScan::ExclusiveSum(
        d_temp_storage,
        temp_storage_bytes,
        d_query_histogram,
        d_query_offsets,
        C + 1
    );

    // copy offsets
    cudaMemcpy(
        d_query_write_positions,
        d_query_offsets,
        C * sizeof(int),
        cudaMemcpyDeviceToDevice
    );

    // scatter
    scatter_queries<<<pair_blocks, THREADS>>>(
        d_query_clusters,
        d_query_write_positions,
        d_query_pair_ids,
        num_pairs
    );

    cudaError_t err = cudaDeviceSynchronize();

    if (err != cudaSuccess) {
        std::cerr << cudaGetErrorString(err) << "\n";
        return 1;
    }

    // These are tests to make sure the code is working (it is working correctly so commented it out)
    // // Copy assignments back to CPU
    // cudaMemcpy(
    //     h_assignments.data(),
    //     d_assignments,
    //     N * sizeof(int),
    //     cudaMemcpyDeviceToHost
    // );

    // // test start
    // std::vector<int> h_offsets(C + 1);
    // std::vector<int> h_candidate_ids(N);

    // cudaMemcpy(
    //     h_offsets.data(),
    //     d_offsets,
    //     (C + 1) * sizeof(int),
    //     cudaMemcpyDeviceToHost
    // );

    // cudaMemcpy(
    //     h_candidate_ids.data(),
    //     d_candidate_ids,
    //     N * sizeof(int),
    //     cudaMemcpyDeviceToHost
    // );

    // bool correct = true;

    // std::vector<int> seen(N, 0);

    // if (h_offsets[0] != 0 || h_offsets[C] != N) {
    //     correct = false;
    // }

    // for (int c = 0; c < C && correct; c++) {

    //     int start = h_offsets[c];
    //     int end = h_offsets[c + 1];

    //     if (start < 0 || end > N || start > end) {
    //         correct = false;
    //         break;
    //     }

    //     for (int pos = start; pos < end; pos++) {

    //         int id = h_candidate_ids[pos];

    //         if (id < 0 || id >= N) {
    //             correct = false;
    //             break;
    //         }

    //         if (h_assignments[id] != c) {
    //             correct = false;
    //         }

    //         seen[id]++;
    //     }
    // }

    // for (int i = 0; i < N; i++) {
    //     if (seen[i] != 1) {
    //         correct = false;
    //     }
    // }

    // std::cout << "Inverted list correctness: "
    //         << (correct ? "PASSED" : "FAILED")
    //         << "\n";

    // // test end

    // // Count candidates assigned to each cluster
    // std::vector<int> counts(C, 0);

    // for (int i = 0; i < N; i++) {
    //     int cluster = h_assignments[i];

    //     if (cluster < 0 || cluster >= C) {
    //         std::cerr << "Invalid cluster assignment\n";
    //         return 1;
    //     }

    //     counts[cluster]++;
    // }

    // for (int i = 0; i < C; i++) {
    //     std::cout << "Cluster " << i << ": "
    //               << counts[i] << " candidates\n";
    // }

    // int total = std::accumulate(
    //     counts.begin(), counts.end(), 0
    // );

    // std::cout << "Total assigned: " << total << "\n";

    // std::vector<int> h_query_clusters(B * NPROBE);

    // cudaMemcpy(
    //     h_query_clusters.data(),
    //     d_query_clusters,
    //     B * NPROBE * sizeof(int),
    //     cudaMemcpyDeviceToHost
    // );

    // for (int q = 0; q < B; q++) {

    //     std::cout << "Query " << q << " selected clusters: ";

    //     for (int p = 0; p < NPROBE; p++) {
    //         std::cout
    //             << h_query_clusters[q * NPROBE + p]
    //             << " ";
    //     }

    //     std::cout << "\n";
    // }

    // // query grouping correctness
    // std::vector<int> h_query_offsets(C + 1);
    // std::vector<int> h_query_pair_ids(B * NPROBE);

    // cudaMemcpy(
    //     h_query_offsets.data(),
    //     d_query_offsets,
    //     (C + 1) * sizeof(int),
    //     cudaMemcpyDeviceToHost
    // );

    // cudaMemcpy(
    //     h_query_pair_ids.data(),
    //     d_query_pair_ids,
    //     B * NPROBE * sizeof(int),
    //     cudaMemcpyDeviceToHost
    // );

    // bool grouping_correct = true;

    // std::vector<int> seen_pairs(B * NPROBE, 0);

    // if (h_query_offsets[0] != 0 ||
    //     h_query_offsets[C] != B * NPROBE) {

    //     grouping_correct = false;
    // }

    // for (int c = 0; c < C && grouping_correct; c++) {

    //     int start = h_query_offsets[c];
    //     int end = h_query_offsets[c + 1];

    //     if (start < 0 || end > B * NPROBE || start > end) {
    //         grouping_correct = false;
    //         break;
    //     }

    //     std::cout << "Cluster " << c << " queries: ";

    //     for (int pos = start; pos < end; pos++) {

    //         int pair_id = h_query_pair_ids[pos];

    //         if (pair_id < 0 || pair_id >= B * NPROBE) {
    //             grouping_correct = false;
    //             break;
    //         }

    //         int query_id = pair_id / NPROBE;

    //         std::cout << query_id << " ";

    //         if (h_query_clusters[pair_id] != c) {
    //             grouping_correct = false;
    //         }

    //         seen_pairs[pair_id]++;
    //     }

    //     std::cout << "\n";
    // }

    // for (int count : seen_pairs) {
    //     if (count != 1) {
    //         grouping_correct = false;
    //     }
    // }

    // std::cout << "Query grouping correctness: "
    //         << (grouping_correct ? "PASSED" : "FAILED")
    //         << "\n";
    // // query grouping correctness end

    std::vector<int> h_offsets(C + 1);
    std::vector<int> h_query_offsets(C + 1);

    cudaMemcpy(
        h_offsets.data(),
        d_offsets,
        (C + 1) * sizeof(int),
        cudaMemcpyDeviceToHost
    );

    cudaMemcpy(
        h_query_offsets.data(),
        d_query_offsets,
        (C + 1) * sizeof(int),
        cudaMemcpyDeviceToHost
    );

    // work item generation start
    std::vector<WorkItem> work_items;

    int max_tiles = 0;

    for (int c = 0; c < C; c++) {

        int num_candidates =
            h_offsets[c + 1] - h_offsets[c];

        int num_queries =
            h_query_offsets[c + 1] - h_query_offsets[c];

        int candidate_tiles =
            (num_candidates + CANDIDATE_TILE - 1)
            / CANDIDATE_TILE;

        max_tiles = std::max(max_tiles, candidate_tiles);

        for (int q = 0; q < num_queries; q += QUERY_TILE) {

            for (int t = 0; t < candidate_tiles; t++) {

                WorkItem item;

                item.cluster = c;

                item.query_start =
                    h_query_offsets[c] + q;

                item.candidate_start =
                    h_offsets[c] + t * CANDIDATE_TILE;

                item.tile_id = t;

                work_items.push_back(item);
            }
        }
    }

    WorkItem* d_work_items;

    cudaMalloc(
        &d_work_items,
        work_items.size() * sizeof(WorkItem)
    );

    cudaMemcpy(
        d_work_items,
        work_items.data(),
        work_items.size() * sizeof(WorkItem),
        cudaMemcpyHostToDevice
    );

    std::cout << "Number of work items: "
            << work_items.size() << "\n";

    std::cout << "Maximum tiles per cluster: "
            << max_tiles << "\n"; 
    // work item generation end

    size_t num_partial =
    (size_t)B * NPROBE * max_tiles * K;

    float* d_partial_scores;
    int* d_partial_ids;

    cudaMalloc(
        &d_partial_scores,
        num_partial * sizeof(float)
    );

    cudaMalloc(
        &d_partial_ids,
        num_partial * sizeof(int)
    );

    int init_blocks =
        (num_partial + THREADS - 1) / THREADS;

    initialize_results<<<init_blocks, THREADS>>>(
        d_partial_scores,
        d_partial_ids,
        num_partial
    );

    grouped_similarity<<<work_items.size(), THREADS>>>(
        d_queries,
        d_sorted_candidates,
        d_candidate_ids,
        d_offsets,
        d_query_offsets,
        d_query_pair_ids,
        d_query_labels,
        d_candidate_labels,
        d_work_items,
        d_partial_scores,
        d_partial_ids,
        max_tiles
    );

    float* d_final_scores;
    int* d_final_ids;

    cudaMalloc(&d_final_scores, B * K * sizeof(float));
    cudaMalloc(&d_final_ids, B * K * sizeof(int));

    merge_query_topk<<<query_blocks, THREADS>>>(
        d_partial_scores,
        d_partial_ids,
        d_final_scores,
        d_final_ids,
        max_tiles,
        B
    );

    cudaError_t search_err = cudaDeviceSynchronize();

    if (search_err != cudaSuccess) {
        std::cerr << cudaGetErrorString(search_err) << "\n";
        return 1;
    }

    auto search_end = std::chrono::steady_clock::now();

    double search_ms =
        std::chrono::duration<double, std::milli>(
            search_end - search_start
        ).count();

    printf("B=%d N=%d D=%d k=%d\n", B, N, D, K);
    printf("Average latency: %.4f ms\n", search_ms);
    printf("Build + search: %.4f ms\n", build_ms + search_ms);

    std::vector<float> h_final_scores(B * K);
    std::vector<int> h_final_ids(B * K);

    cudaMemcpy(
        h_final_scores.data(),
        d_final_scores,
        B * K * sizeof(float),
        cudaMemcpyDeviceToHost
    );

    cudaMemcpy(
        h_final_ids.data(),
        d_final_ids,
        B * K * sizeof(int),
        cudaMemcpyDeviceToHost
    );

    std::cout << "\nFirst query top-k results:\n";

    for (int k = 0; k < K; k++) {
        std::cout << "Candidate: " << h_final_ids[k]
                << " Score: " << h_final_scores[k]
                << "\n";
    }

    // cleanup
    cudaFree(d_candidates);
    cudaFree(d_centroids);
    cudaFree(d_assignments);
    cudaFree(d_sums);
    cudaFree(d_counts);
    cudaFree(d_histogram);
    cudaFree(d_offsets);
    cudaFree(d_write_positions);
    cudaFree(d_candidate_ids);
    cudaFree(d_temp_storage);
    cudaFree(d_sorted_candidates);
    cudaFree(d_queries);
    cudaFree(d_query_clusters);
    cudaFree(d_query_histogram);
    cudaFree(d_query_offsets);
    cudaFree(d_query_write_positions);
    cudaFree(d_query_pair_ids);
    cudaFree(d_query_labels);
    cudaFree(d_candidate_labels);
    cudaFree(d_work_items);
    cudaFree(d_partial_scores);
    cudaFree(d_partial_ids);
    cudaFree(d_final_scores);
    cudaFree(d_final_ids);

    return 0;
}