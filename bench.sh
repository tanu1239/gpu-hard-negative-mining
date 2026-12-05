#!/usr/bin/env bash
# Compile and benchmark every hard-negative-mining version, then print a table.
#
# Usage (on a GHC machine):
#   ./bench.sh                                  # all versions, default config, 3 runs each
#   RUNS=5 ./bench.sh                           # more runs per version
#   CONFIGS="-B 32;-B 128;-B 512" ./bench.sh    # sweep: one table per config (';'-separated)
#   CONFIGS="-k 10;-k 16;-k 32" VERSIONS="tiled_fused tiled_bitonic_warp" ./bench.sh
#   ARCH=sm_75 ./bench.sh                       # override the GPU architecture
#   PROFILE=1 ./bench.sh                        # also print per-kernel times with nsys (if installed)
#
# Each config is a set of flags passed to every binary and to baseline.py:
#   -B queries  -N candidates  -D dim  -k negatives  -i iterations
# (defaults: -B 32 -N 100000 -D 128 -k 10 -i 100; see args.h)
# A version that can't run a config is reported as "unsupported" instead of failing.
#
# Results are also saved to results/<host>_<timestamp>.csv

set -u

RUNS=${RUNS:-3}
HOST_CXX=${HOST_CXX:-g++-11}          # CUDA 11.7 needs gcc <= 11
PYTHON=${PYTHON:-python3}
CONFIGS=${CONFIGS:-}                  # empty = defaults
BUILD_DIR=build
RESULTS_DIR=results

if [ -n "${VERSIONS:-}" ]; then
    read -r -a VERSIONS <<< "$VERSIONS"
else
    VERSIONS=(
        naive
        unshared_tiled
        shared_tiled
        registered_tiled
        naive_fused
        bitonic_fused
        warp_fused
        tiled_fused
        tiled_warp_bitonic
        tiled_bitonic_warp
        ivf_naive
    )
fi

IFS=';' read -r -a CONFIG_LIST <<< "$CONFIGS"
[ ${#CONFIG_LIST[@]} -eq 0 ] && CONFIG_LIST=("")

# ---- pick the GPU architecture ----
if [ -z "${ARCH:-}" ]; then
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')
    if [ -n "$cc" ]; then ARCH="sm_$cc"; else ARCH="native"; fi
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
echo "Host: $(hostname)   GPU: ${GPU_NAME:-unknown}   arch: $ARCH   runs per version: $RUNS"
echo

mkdir -p "$BUILD_DIR" "$RESULTS_DIR"
CSV="$RESULTS_DIR/$(hostname -s)_$(date +%Y%m%d_%H%M%S).csv"
echo "config,version,run,latency_ms,correctness" > "$CSV"

# ---- compile ----
echo "Compiling..."
for v in "${VERSIONS[@]}"; do
    if [ ! -f "$v.cu" ]; then
        echo "  $v.cu not found, skipping"
        continue
    fi
    if ! nvcc -ccbin "$HOST_CXX" -arch="$ARCH" -O3 "$v.cu" -o "$BUILD_DIR/$v" 2> "$BUILD_DIR/$v.log"; then
        echo "  $v: COMPILE FAILED (see $BUILD_DIR/$v.log)"
    fi
done

# min and mean of a list of latencies (NA entries ignored)
summarize() {
    printf "%s\n" "$@" | awk '
        $1 != "NA" { n++; s += $1; if (min == "" || $1 < min) min = $1 }
        END { if (n) printf "%9.4f %9.4f", min, s / n; else printf "%9s %9s", "NA", "NA" }'
}

have_torch=0
if [ -f baseline.py ] && "$PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    have_torch=1
fi

# ---- run every config ----
for cfg in "${CONFIG_LIST[@]}"; do
    read -r -a cfg_args <<< "$cfg"      # word-split "-B 128 -k 16" into flags
    echo
    echo "===== config: ${cfg:-defaults} ====="
    # prints: version | each run's latency | min | mean | correctness
    printf "%-20s %-30s %9s %9s  %s\n" "version" "runs (ms)" "min" "mean" "correctness"
    printf "%-20s %-30s %9s %9s  %s\n" "-------" "---------" "---" "----" "-----------"

    for v in "${VERSIONS[@]}"; do
        [ -x "$BUILD_DIR/$v" ] || continue

        lats=()
        status="?"
        for ((r = 1; r <= RUNS; r++)); do
            out=$("./$BUILD_DIR/$v" ${cfg_args[@]+"${cfg_args[@]}"} 2>&1)
            code=$?

            # this version can't handle the config: report once, skip remaining runs
            if [ $code -eq 2 ] && echo "$out" | grep -q "^unsupported:"; then
                status=$(echo "$out" | grep -m1 "^unsupported:")
                lats=("NA")
                echo "\"$cfg\",$v,$r,NA,\"$status\"" >> "$CSV"
                break
            fi

            lat=$(echo "$out" | awk '/Average latency:/ {print $3}')

            # prefer the exact check (fused versions); fall back to the basic check
            if echo "$out" | grep -q "Exact top-k correctness"; then
                status=$(echo "$out" | awk -F': ' '/Exact top-k correctness/ {print "exact " $2}')
            elif echo "$out" | grep -q "Basic correctness checks"; then
                status=$(echo "$out" | awk -F': ' '/Basic correctness checks/ {print "basic " $2}')
            else
                status="CRASHED (exit $code): $(echo "$out" | tail -1)"
            fi

            lats+=("${lat:-NA}")
            echo "\"$cfg\",$v,$r,${lat:-NA},\"$status\"" >> "$CSV"
        done

        printf "%-20s %-30s %s  %s\n" "$v" "${lats[*]}" "$(summarize "${lats[@]}")" "$status"
    done

    # ---- PyTorch baseline (only if torch is importable) ----
    if [ $have_torch -eq 1 ]; then
        lats=()
        for ((r = 1; r <= RUNS; r++)); do
            lat=$("$PYTHON" baseline.py ${cfg_args[@]+"${cfg_args[@]}"} 2>&1 | awk '/Average latency:/ {print $3}')
            lats+=("${lat:-NA}")
            echo "\"$cfg\",pytorch_baseline,$r,${lat:-NA},n/a" >> "$CSV"
        done
        printf "%-20s %-30s %s  %s\n" "pytorch_baseline" "${lats[*]}" "$(summarize "${lats[@]}")" "(different random data)"
    fi
done

if [ $have_torch -eq 0 ]; then
    echo
    echo "(PyTorch baseline skipped: '$PYTHON' can't import torch with CUDA. Set PYTHON=/path/to/venv/bin/python to include it.)"
fi

echo
echo "Saved: $CSV"

# ---- optional: per-kernel breakdown with Nsight Systems (first config only) ----
if [ "${PROFILE:-0}" = "1" ]; then
    read -r -a cfg_args <<< "${CONFIG_LIST[0]}"
    if command -v nsys > /dev/null; then
        for v in warp_fused tiled_fused tiled_warp_bitonic tiled_bitonic_warp; do
            [ -x "$BUILD_DIR/$v" ] || continue
            echo
            echo "===== nsys per-kernel times: $v ${CONFIG_LIST[0]} ====="
            nsys profile --stats=true --force-overwrite true -o "$BUILD_DIR/${v}_profile" \
                "./$BUILD_DIR/$v" ${cfg_args[@]+"${cfg_args[@]}"} 2>&1 \
                | sed -n '/[Kk]ernel/,/^$/p'
        done
    else
        echo
        echo "(PROFILE=1 requested but nsys is not on PATH; try /usr/local/cuda/bin/nsys or ls /usr/local/cuda/nsight-systems*)"
    fi
fi
