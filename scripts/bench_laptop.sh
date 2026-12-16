#!/usr/bin/env bash
set -euo pipefail

# Head-to-head benchmark suite for Inkling 2 Mini UD-Q4_K_M + DSpark on HP Pavilion 14-dv0xxx
# Automatically pins 4 threads to the 4 physical cores and fits cleanly inside MX450's 1,641 MiB usable VRAM
# (after NVIDIA driver/GSP reserve) using --no-op-offload + -b 128 -ub 32 (~11 MiB CUDA0 compute buffer!).
#
# Env overrides:
#   SKIP_BASELINE=1   skip Case 1 raw mmap
#   SKIP_CPU=1        skip Case 2 CPU-only (jump straight to MX450 cases)
#   SKIP_NO_DRAFT=1   skip Case 3 MX450 no-DSpark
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

# Compute safe RAM cache MiB:
#   - On MX450, ~1.3-1.5 GiB of model+DSpark+KV lives in VRAM, Host compute is only ~49 MiB -> reserve 2.8 GiB!
#   - On CPU-only, 1.88 GiB backbone (+ 0.8 GiB DSpark) lives in RAM -> reserve 4.25 / 5.0 GiB
AVAIL_MIB=$(awk '/MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo)
if (( HAS_CUDA == 1 )); then
    RESERVE_BASE=2816
    RESERVE_DSPARK=2816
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

PROMPT="Write a fast, clean C++20 lock-free ring buffer (SPSC) with cache-line padding and explain memory ordering choices concisely."
N_PRED="${N_PRED:-96}"
CTX="${CTX:-4096}"
SKIP_BASELINE="${SKIP_BASELINE:-0}"
SKIP_CPU="${SKIP_CPU:-0}"
SKIP_NO_DRAFT="${SKIP_NO_DRAFT:-0}"

LOG_FILE="$ROOT/bench_last.log"
: > "$LOG_FILE"

# MX450 usable VRAM = 1,641 MiB (after NVIDIA driver/GSP reserve).
#   - OT_MX450_NO_DRAFT:   blk.0..19 + output.weight (1,156 MiB) + Q8_0 KV (181) + compute (11) = 1,348 MiB (245 MiB free)
OT_MX450_NO_DRAFT=(
    -ngl 99 -cmoe
    -ot "token_embd\.=CPU,blk\.(20|21|22|23)\.attn_.*=CPU"
)

#   - OT_MX450_DREAM:      3x looped core blk.6..17 + output.weight (936 MiB) + FULL DSpark (469 MiB) + Q4_0 KV (~100 MiB) + compute (11) = ~1,516 MiB
#                          Uses GGML_CUDA_DISABLE_GRAPHS=1 (saves ~130 MiB CUDA graph VRAM) so BOTH output.weight AND full DSpark run on MX450!
OT_MX450_DREAM=(
    -ngl 99 -cmoe
    -ot "token_embd\.=CPU,blk\.([0-5]|1[89]|2[0-3])\.attn_.*=CPU"
    -ctk q4_0 -ctv q4_0
)

#   - OT_MX450_FULL_DRAFT: blk.0..21 (22/24 attn!) + FULL DSpark (469 MiB) + Q8_0 KV (192) + CUDA Graphs; ^output.weight on CPU w/ our AVX-512 VNNI Q8_0 GEMM!
OT_MX450_FULL_DRAFT=(
    -ngl 99 -cmoe
    -ot "token_embd\.=CPU,^output\.weight=CPU,blk\.(22|23)\.attn_.*=CPU"
    -ctk q8_0 -ctv q8_0
)

run_case() {
    local label="$1"
    shift
    echo "" | tee -a "$LOG_FILE"
    echo "================================================================" | tee -a "$LOG_FILE"
    echo "CASE: $label" | tee -a "$LOG_FILE"
    echo "================================================================" | tee -a "$LOG_FILE"

    taskset -c "$PHYS_CPUS" "$BUILD_DIR/bin/llama-cli" \
        -m "$MODEL" \
        -t "$N_PHYS" -tb "$N_PHYS" \
        -c "$CTX" -n "$N_PRED" \
        -b 128 -ub 32 \
        -nr \
        --no-op-offload \
        -fa on \
        -fit off --no-warmup \
        --temp 0.0 --seed 42 \
        -st --simple-io --show-timings --perf -lv 4 \
        -p "$PROMPT" \
        "$@" 2>&1 | tee -a "$LOG_FILE" | grep --line-buffered -vE "^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ [IDTW] (llama_model_loader|print_info|llama_kv_cache|llama_context|srv |slot |common_init|main:|build:|system_info|sched_reserve|graph_reserve)" || true
}

if (( SKIP_BASELINE == 0 )); then
    run_case "1. CPU-only + raw mmap (no RAM cache, AVX-512 VNNI on)" \
        -dev none -ngl 0 -ctk q8_0 -ctv q8_0 --cpu-moe-cache-mib 0
fi

if (( SKIP_CPU == 0 )); then
    run_case "2. CPU-only + ClassLRU io_uring O_DIRECT cache (${CACHE_MIB} MiB)" \
        -dev none -ngl 0 -ctk q8_0 -ctv q8_0 --cpu-moe-cache-mib "$CACHE_MIB"
fi

if (( HAS_CUDA == 1 )); then
    if (( SKIP_NO_DRAFT == 0 )); then
        run_case "3. MX450 backbone + ClassLRU io_uring RAM cache (${CACHE_MIB} MiB, no DSpark)" \
            "${OT_MX450_NO_DRAFT[@]}" -ctk q8_0 -ctv q8_0 --cpu-moe-cache-mib "$CACHE_MIB"
    fi

    if [[ -f "$DRAFT" ]]; then
        # 4a. DREAM FIT: 3x looped core + output.weight + FULL DSpark ALL on MX450 (Q4_0 KV + no CUDA graphs)
        for NMAX in 2 3; do
            GGML_CUDA_DISABLE_GRAPHS=1 run_case "4a. MX450 DREAM (3x core + output + FULL DSpark, Q4_0 KV, n_max=$NMAX)" \
                "${OT_MX450_DREAM[@]}" --cpu-moe-cache-mib "$CACHE_MIB_DSPARK" \
                -md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max "$NMAX" -ngld 99
        done

        # 4b. Q8_0 KV + CUDA Graphs: blk.0..21 + FULL DSpark on MX450, ^output.weight on CPU w/ AVX-512 VNNI Q8_0 GEMM!
        for NMAX in 2 3; do
            run_case "4b. MX450 (blk.0..21 + FULL DSpark, Q8_0 KV + AVX-512 Q8_0 LM head, n_max=$NMAX)" \
                "${OT_MX450_FULL_DRAFT[@]}" --cpu-moe-cache-mib "$CACHE_MIB_DSPARK" \
                -md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max "$NMAX" -ngld 99
        done
    fi
else
    if [[ -f "$DRAFT" ]]; then
        for NMAX in 2 3; do
            run_case "3. CPU-only + ClassLRU io_uring RAM cache (${CACHE_MIB_DSPARK} MiB) + DSpark (n_max=$NMAX)" \
                -dev none -ngl 0 -ctk q8_0 -ctv q8_0 --cpu-moe-cache-mib "$CACHE_MIB_DSPARK" \
                -md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max "$NMAX"
        done
    fi
fi

echo ""
echo "================================================================"
echo "SUMMARY SCOREBOARD (full log: $LOG_FILE)"
echo "================================================================"
grep -E "^CASE:|CUDA0 model buffer|CUDA0 \(MX450\)|cpu_moe_cache:|cpu_moe_cache stats:|Prompt:|Generation:|eval time|draft|accept|CUDA error|cudaMalloc failed" "$LOG_FILE" || true
