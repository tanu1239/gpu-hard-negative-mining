// Shared command-line parsing for every benchmark version.
//
//   ./build/tiled_fused -B 128 -N 200000 -D 128 -k 16 -i 50
//
// Any flag left out keeps its default (B=32, N=100000, D=128, k=10, 100 iterations).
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
};

static void print_usage(const char* prog) {
    fprintf(stderr,
            "usage: %s [-B queries] [-N candidates] [-D dim] [-k negatives] [-i iterations]\n"
            "defaults: -B 32 -N 100000 -D 128 -k 10 -i 100\n",
            prog);
}

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        const char* flag = argv[i];
        if (!strcmp(flag, "-h") || !strcmp(flag, "--help")) {
            print_usage(argv[0]);
            exit(0);
        }

        int* dst = nullptr;
        if (!strcmp(flag, "-B")) dst = &a.B;
        else if (!strcmp(flag, "-N")) dst = &a.N;
        else if (!strcmp(flag, "-D")) dst = &a.D;
        else if (!strcmp(flag, "-k")) dst = &a.k;
        else if (!strcmp(flag, "-i")) dst = &a.iterations;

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

    if (a.k > a.N) {
        fprintf(stderr, "unsupported: k (%d) must be <= N (%d)\n", a.k, a.N);
        exit(2);
    }
    return a;
}

// Exit with status 2 if this version can't handle the requested configuration.
static void require(bool ok, const char* what) {
    if (!ok) {
        fprintf(stderr, "unsupported: %s\n", what);
        exit(2);
    }
}
