// Input data for every version: either random embeddings (the default) or a dataset
// written by prep.py (-f <dir>).
//
//   const Args args = parse_args(argc, argv, true);   // true: this version accepts -f
//   const Dataset data = load_dataset(args);
//   // data.N, data.D, data.queries (B x D), data.candidates (N x D), labels, ...
//
// Random data is generated exactly as the versions always did (seed 42, normalized
// Gaussian vectors, labels 0-99), so results stay comparable with older runs.
//
// For prep.py datasets, candidates are stored grouped by cluster (and sorted by distance
// to their centroid inside each cluster). Returned indices refer to this sorted order;
// cand_ids maps them back to rows of the original file. The cluster arrays are empty
// for random data (C = 0).
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "args.h"

struct Dataset {
    std::string source = "random";
    int N = 0, D = 0;
    int B = 0;                          // queries loaded (the first B of the file)
    int C = 0;                          // clusters (0 for random data)

    std::vector<float> queries;         // B x D, unit length
    std::vector<int> query_labels;      // B
    std::vector<float> candidates;      // N x D, unit length
    std::vector<int> candidate_labels;  // N

    // prep.py datasets only
    std::vector<int> offsets;           // C + 1: cluster c owns candidates [offsets[c], offsets[c+1])
    std::vector<float> centroids;       // C x D
    std::vector<float> radii;           // C: max distance from centroid to a member
    std::vector<float> dc;              // N: distance from each candidate to its centroid
    std::vector<int> cand_ids;          // N: row of each candidate in the original file
};

static void generate_random(Dataset& ds, int B, int N, int D) {
    ds.B = B; ds.N = N; ds.D = D;
    ds.queries.resize((size_t)B * D);
    ds.query_labels.resize(B);
    ds.candidates.resize((size_t)N * D);
    ds.candidate_labels.resize(N);

    std::mt19937 rng(42);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_int_distribution<int> label_dist(0, 99);

    // queries first, then candidates (same order as the original per-version code)
    auto fill = [&](std::vector<float>& vecs, std::vector<int>& labels, int count) {
        for (int r = 0; r < count; r++) {
            float norm_sq = 0.0f;
            for (int d = 0; d < D; d++) {
                float v = normal(rng);
                vecs[(size_t)r * D + d] = v;
                norm_sq += v * v;
            }
            float norm = std::sqrt(norm_sq);
            for (int d = 0; d < D; d++) vecs[(size_t)r * D + d] /= norm;
            labels[r] = label_dist(rng);
        }
    };
    fill(ds.queries, ds.query_labels, B);
    fill(ds.candidates, ds.candidate_labels, N);
}

// key=value lines from <dir>/meta.txt
static std::map<std::string, std::string> read_meta(const std::string& dir) {
    std::string path = dir + "/meta.txt";
    FILE* f = fopen(path.c_str(), "r");
    if (!f) {
        fprintf(stderr, "can't open %s (is -f a directory written by prep.py?)\n", path.c_str());
        exit(1);
    }
    std::map<std::string, std::string> meta;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        size_t eq = s.find('=');
        if (eq != std::string::npos) meta[s.substr(0, eq)] = s.substr(eq + 1);
    }
    fclose(f);
    return meta;
}

static int meta_int(const std::map<std::string, std::string>& meta, const char* key) {
    auto it = meta.find(key);
    if (it == meta.end()) {
        fprintf(stderr, "meta.txt is missing %s\n", key);
        exit(1);
    }
    return atoi(it->second.c_str());
}

// Read the first `count` elements of <dir>/<name>, checking the file holds exactly `total`.
template <typename T>
static void read_array(const std::string& dir, const char* name, std::vector<T>& out,
                       size_t count, size_t total) {
    std::string path = dir + "/" + name;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "can't open %s\n", path.c_str());
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (bytes != (long)(total * sizeof(T))) {
        fprintf(stderr, "%s has %ld bytes, expected %zu (meta.txt out of date?)\n",
                path.c_str(), bytes, total * sizeof(T));
        exit(1);
    }
    out.resize(count);
    if (fread(out.data(), sizeof(T), count, f) != count) {
        fprintf(stderr, "short read from %s\n", path.c_str());
        exit(1);
    }
    fclose(f);
}

static void load_files(Dataset& ds, const std::string& dir, int B) {
    auto meta = read_meta(dir);
    ds.source = dir;
    ds.N = meta_int(meta, "N");
    ds.D = meta_int(meta, "D");
    ds.C = meta_int(meta, "C");
    int Q = meta_int(meta, "Q");
    require(B <= Q, "B must be <= the number of queries in the dataset");
    ds.B = B;

    size_t N = ds.N, D = ds.D, C = ds.C;
    read_array(dir, "queries.f32", ds.queries, (size_t)B * D, (size_t)Q * D);
    read_array(dir, "query_labels.i32", ds.query_labels, B, Q);
    read_array(dir, "candidates.f32", ds.candidates, N * D, N * D);
    read_array(dir, "cand_labels.i32", ds.candidate_labels, N, N);
    read_array(dir, "offsets.i32", ds.offsets, C + 1, C + 1);
    read_array(dir, "centroids.f32", ds.centroids, C * D, C * D);
    read_array(dir, "radii.f32", ds.radii, C, C);
    read_array(dir, "dc.f32", ds.dc, N, N);
    read_array(dir, "cand_ids.i32", ds.cand_ids, N, N);

    if (ds.offsets[0] != 0 || ds.offsets[C] != ds.N) {
        fprintf(stderr, "%s/offsets.i32 doesn't cover all %d candidates\n", dir.c_str(), ds.N);
        exit(1);
    }
}

static Dataset load_dataset(const Args& args) {
    Dataset ds;
    if (args.data_dir) load_files(ds, args.data_dir, args.B);
    else generate_random(ds, args.B, args.N, args.D);

    if (args.k > ds.N) {
        fprintf(stderr, "unsupported: k (%d) must be <= N (%d)\n", args.k, ds.N);
        exit(2);
    }
    printf("Data: %s (B=%d N=%d D=%d%s)\n", ds.source.c_str(), ds.B, ds.N, ds.D,
           ds.C ? (", C=" + std::to_string(ds.C)).c_str() : "");
    return ds;
}
