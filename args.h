// Shared command-line parsing for every benchmark version.
//
//   ./build/tiled_fused -B 128 -N 200000 -D 128 -k 16 -i 50
//
// Any flag left out keeps its default (B=32, N=100000, D=128, k=10, 100 iterations).
//
//   ./build/tiled_fused -f data/sift-128-euclidean_C4096 -B 32 -k 10
//
// -f loads a dataset written by prep.py instead of generating random data; N and D then
// come from the dataset (see dataset.h). Only versions that pass allow_data_files = true
// to parse_args accept -f; the others report it as unsupported.
//
// A version that can't run a configuration prints "unsupported: ..." and exits with
// status 2, so bench.sh can tell that apart from a crash or a wrong answer.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

struct Args {
    int B = 32;
    int N = 100000;
    int D = 128;
    int k = 10;
    int iterations = 100;
    int nprobe = 16;                // -p: clusters searched per query (ivf only)
    const char* data_dir = nullptr; // -f: directory written by prep.py (nullptr = random data)
};

// Exit with status 2 if this version can't handle the requested configuration.
static void require(bool ok, const char* what) {
    if (!ok) {
        fprintf(stderr, "unsupported: %s\n", what);
        exit(2);
    }
}

static void print_usage(const char* prog) {
    fprintf(stderr,
            "usage: %s [-B queries] [-N candidates] [-D dim] [-k negatives] [-i iterations] [-f data_dir] [-p nprobe]\n"
            "defaults: -B 32 -N 100000 -D 128 -k 10 -i 100 -p 16 (random data)\n"
            "-f loads a dataset written by prep.py; N and D then come from the dataset\n"
            "-p sets how many clusters ivf searches per query (ignored by other versions)\n",
            prog);
}

static Args parse_args(int argc, char** argv, bool allow_data_files = false) {
    Args a;
    bool set_N = false, set_D = false;
    for (int i = 1; i < argc; i++) {
        const char* flag = argv[i];
        if (!strcmp(flag, "-h") || !strcmp(flag, "--help")) {
            print_usage(argv[0]);
            exit(0);
        }

        if (!strcmp(flag, "-f")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "bad argument: -f needs a directory\n");
                exit(1);
            }
            require(allow_data_files, "-f (dataset files) is not supported by this version");
            a.data_dir = argv[++i];
            continue;
        }

        int* dst = nullptr;
        if (!strcmp(flag, "-B")) dst = &a.B;
        else if (!strcmp(flag, "-N")) { dst = &a.N; set_N = true; }
        else if (!strcmp(flag, "-D")) { dst = &a.D; set_D = true; }
        else if (!strcmp(flag, "-k")) dst = &a.k;
        else if (!strcmp(flag, "-i")) dst = &a.iterations;
        else if (!strcmp(flag, "-p")) dst = &a.nprobe;

        if (!dst || i + 1 >= argc) {
            fprintf(stderr, "bad argument: %s\n", flag);
            print_usage(argv[0]);
            exit(1);
        }

        char* end;
        long v = strtol(argv[++i], &end, 10);
        if (*end != '\0' || v <= 0 || v > 1000000000L) {
            fprintf(stderr, "bad value for %s: %s\n", flag, argv[i]);
            exit(1);
        }
        *dst = (int)v;
    }

    if (a.data_dir) {
        if (set_N || set_D) {
            fprintf(stderr, "bad argument: -N and -D can't be combined with -f (the dataset sets them)\n");
            exit(1);
        }
        return a; // k <= N is checked once the dataset is loaded
    }

    if (a.k > a.N) {
        fprintf(stderr, "unsupported: k (%d) must be <= N (%d)\n", a.k, a.N);
        exit(2);
    }
    return a;
}
