#!/usr/bin/env bash
set -euo pipefail

# Head-to-head benchmark suite for Inkling 2 Mini UD-Q4_K_M + DSpark on HP Pavilion 14-dv0xxx
# Automatically pins 4 threads to the 4 physical cores and fits cleanly inside MX450's 1,640 MiB usable VRAM
# (after NVIDIA driver/GSP reserve) using -b 128 -ub 32 (~110 MiB CUDA compute buffer instead of 650 MiB).
#
# Env overrides:
#   SKIP_BASELINE=1   skip Case 1 raw mmap
#   SKIP_CPU=1        skip Case 2 CPU-only (jump straight to MX450 cases)
#   N_PRED=96         tokens to generate per case
#   CACHE_MIB=...     override RAM cache budget manually

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-laptop}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/inkling-2-mini}"
MODEL="$MODEL_DIR/Inkling-2-Mini-UD-Q4_K_M.gguf"
DRAFT="$MODEL_DIR/dspark-Inkling-2-Mini-Q8_0.gguf"

if [[ ! -f "$MODEL" ]]; then
    echo "ERROR: Model not found at $MODEL"
    exit 1
fi

# Detect physical core CPU IDs (one logical thread per physical core -> 4 threads on i5-1135G7)
PHYS_CPUS=$(lscpu -p=CPU,CORE | awk -F, '!/^#/ && !seen[$2]++ {cpus = (cpus ? cpus "," : "") $1} END {print cpus}')
N_PHYS=$(echo "$PHYS_CPUS" | awk -F, '{print NF}')
echo ">>> Pinning $N_PHYS threads to physical cores: $PHYS_CPUS"

# Detect if CUDA is linked in this build
HAS_CUDA=0
if ldd "$BUILD_DIR/bin/llama-cli" 2>/dev/null | grep -qi "cudart\|ggml-cuda"; then
    HAS_CUDA=1
fi
echo ">>> CUDA MX450 enabled: $HAS_CUDA"

# Compute safe RAM cache MiB accounting for hot non-expert weights in RAM + KV/compute + systemd-oomd headroom
AVAIL_MIB=$(awk '/MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo)
if (( HAS_CUDA == 1 )); then
    RESERVE_BASE=3584
    RESERVE_DSPARK=3584
else
    RESERVE_BASE=4352
    RESERVE_DSPARK=5120
fi

clamp_cache() {
    local v="$1"
    (( v < 2048 )) && v=2048
    (( v > 10500 )) && v=10500
    echo "$v"
}

CACHE_MIB="${CACHE_MIB:-$(clamp_cache $(( AVAIL_MIB - RESERVE_BASE )))}"
CACHE_MIB_DSPARK="${CACHE_MIB_DSPARK:-$(clamp_cache $(( AVAIL_MIB - RESERVE_DSPARK )))}"
echo ">>> MemAvailable: ${AVAIL_MIB} MiB -> cache=${CACHE_MIB} MiB (base), ${CACHE_MIB_DSPARK} MiB (with DSpark)"
if (( CACHE_MIB < 7400 )); then
    echo ">>> NOTE: Looped core is 6.88 GB (~7400 MiB cache needed to pin 100%). Closing heavy apps/tabs will boost tok/s."
fi

PROMPT="Write a fast, clean C++20 lock-free ring buffer (SPSC) with cache-line padding and explain memory ordering choices concisely."
N_PRED="${N_PRED:-96}"
CTX="${CTX:-4096}"
SKIP_BASELINE="${SKIP_BASELINE:-0}"
SKIP_CPU="${SKIP_CPU:-0}"

LOG_FILE="$ROOT/bench_last.log"
: > "$LOG_FILE"

# MX450 usable VRAM = 1,640 MiB (after NVIDIA driver/GSP reserve).
# IMPORTANT: -ot must be a single comma-separated string (multiple -ot flags overwrite earlier ones!).
#   - OT_MX450_NO_DRAFT: blk.0..19 attn + output.weight + other (~1,156 MiB) + KV (~170 MiB) + compute (~110 MiB @ ub=32) = ~1,436 MiB
OT_MX450_NO_DRAFT=(
    -ngl 99
    -cmoe
    -ot "token_embd\.=CPU,blk\.(20|21|22|23)\.attn_.*=CPU"
)

#   - OT_MX450_CORE_OUT: 3x looped core blk.6..17 + output.weight + other (~936 MiB) + KV (~170) + compute (~110) + DSpark -ngld 3 (~280) = ~1,496 MiB
OT_MX450_CORE_OUT=(
    -ngl 99
    -cmoe
    -ot "token_embd\.=CPU,blk\.([0-5]|1[89]|2[0-3])\.attn_.*=CPU"
)

#   - OT_MX450_FULL_DRAFT: blk.0..19 attn + other (~687 MiB) + ALL of DSpark -ngld 99 (469 MiB) + KV (~190) + compute (~50) = ~1,396 MiB (LM head ^output.weight on CPU)
OT_MX450_FULL_DRAFT=(
    -ngl 99
    -cmoe
    -ot "token_embd\.=CPU,^output\.weight=CPU,blk\.(20|21|22|23)\.attn_.*=CPU"
)

run_case() {
    local label="$1"
    shift
    echo "" | tee -a "$LOG_FILE"
    echo "================================================================" | tee -a "$LOG_FILE"
    echo "CASE: $label" | tee -a "$LOG_FILE"
    echo "================================================================" | tee -a "$LOG_FILE"

    # --no-op-offload prevents ggml_backend_sched from copying 445+182 MiB CPU MoE experts into CUDA0 compute buffer!
    # Drops CUDA0 compute buffer from 630 MiB -> ~50 MiB so backbone + KV + DSpark fit cleanly inside 1,641 MiB!
    taskset -c "$PHYS_CPUS" "$BUILD_DIR/bin/llama-cli" \
        -m "$MODEL" \
        -t "$N_PHYS" -tb "$N_PHYS" \
        -c "$CTX" -n "$N_PRED" \
        -b 128 -ub 32 \
        -nr \
        --no-op-offload \
        -ctk q8_0 -ctv q8_0 -fa on \
        -fit off --no-warmup \
        --temp 0.0 --seed 42 \
        -st --simple-io --show-timings --perf -lv 4 \
        -p "$PROMPT" \
        "$@" 2>&1 | tee -a "$LOG_FILE" | grep --line-buffered -vE "^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ [IDTW] (llama_model_loader|print_info|llama_kv_cache|llama_context|srv |slot |common_init|main:|build:|system_info|sched_reserve|graph_reserve)" || true
}

if (( SKIP_BASELINE == 0 )); then
    # 1. CPU-only baseline (stock mmap, AVX-512 VNNI active)
    run_case "1. CPU-only + raw mmap (no RAM cache, AVX-512 VNNI on)" \
        -dev none -ngl 0 --cpu-moe-cache-mib 0
fi

if (( SKIP_CPU == 0 )); then
    # 2. CPU-only + ClassLRU + io_uring O_DIRECT RAM cache
    run_case "2. CPU-only + ClassLRU io_uring O_DIRECT cache (${CACHE_MIB} MiB)" \
        -dev none -ngl 0 --cpu-moe-cache-mib "$CACHE_MIB"
fi

if (( HAS_CUDA == 1 )); then
    # 3. MX450 backbone (blk.0..19 + output.weight) + ClassLRU io_uring RAM cache (no DSpark)
    run_case "3. MX450 backbone + ClassLRU io_uring RAM cache (${CACHE_MIB} MiB, no DSpark)" \
        "${OT_MX450_NO_DRAFT[@]}" --cpu-moe-cache-mib "$CACHE_MIB"

    if [[ -f "$DRAFT" ]]; then
        # 4a. MX450 3x looped core + output.weight + partial DSpark (-ngld 3)
        for NMAX in 2 3; do
            run_case "4a. MX450 (3x core + output + DSpark ngl=3) + io_uring (${CACHE_MIB_DSPARK} MiB, n_max=$NMAX)" \
                "${OT_MX450_CORE_OUT[@]}" --cpu-moe-cache-mib "$CACHE_MIB_DSPARK" \
                -md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max "$NMAX" -ngld 3
        done

        # 4b. MX450 blk.0..19 + FULL DSpark (-ngld 99), output.weight on CPU
        for NMAX in 2 3; do
            run_case "4b. MX450 (blk.0..19 + FULL DSpark ngl=99, out=CPU) + io_uring (${CACHE_MIB_DSPARK} MiB, n_max=$NMAX)" \
                "${OT_MX450_FULL_DRAFT[@]}" --cpu-moe-cache-mib "$CACHE_MIB_DSPARK" \
                -md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max "$NMAX" -ngld 99
        done
    fi
else
    if [[ -f "$DRAFT" ]]; then
        for NMAX in 2 3; do
            run_case "3. CPU-only + ClassLRU io_uring RAM cache (${CACHE_MIB_DSPARK} MiB) + DSpark (n_max=$NMAX)" \
                -dev none -ngl 0 --cpu-moe-cache-mib "$CACHE_MIB_DSPARK" \
                -md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max "$NMAX"
        done
    fi
fi

echo ""
echo "================================================================"
echo "SUMMARY SCOREBOARD (full log: $LOG_FILE)"
echo "================================================================"
grep -E "^CASE:|CUDA0 model buffer|CUDA0 \(MX450\)|cpu_moe_cache:|cpu_moe_cache stats:|Prompt:|Generation:|eval time|draft|accept|cudaMalloc failed" "$LOG_FILE" || true
