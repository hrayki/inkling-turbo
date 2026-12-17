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
if [[ -r /sys/kernel/mm/transparent_hugepage/enabled ]]; then
    echo ">>> THP enabled=$(cat /sys/kernel/mm/transparent_hugepage/enabled) defrag=$(cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null || echo n/a)"
fi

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
    RESERVE_BASE=2304
    RESERVE_DSPARK=2304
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
SKIP_PROFILE="${SKIP_PROFILE:-0}"

LOG_FILE="$ROOT/bench_last.log"
: > "$LOG_FILE"

OT_MX450_NO_DRAFT=(
    -ngl 99 -cmoe
    -ot "token_embd\.=CPU,blk\.(20|21|22|23)\.attn_.*=CPU"
)

OT_MX450_ALL24_DRAFT=(
    -ngl 99 -cmoe
    -ot "token_embd\.=CPU,^output\.weight=CPU"
    -ctk q8_0 -ctv q8_0
)

OT_MX450_DREAM_Q8=(
    -ngl 99 -cmoe
    -ot "token_embd\.=CPU,blk\.([0-5]|1[7-9]|2[0-3])\.attn_.*=CPU"
    -ctk q8_0 -ctv q8_0
)

DRAFT_MX450_FULL=(
    -md "$DRAFT" --spec-type draft-dspark -ngld 99
    -ctkd q8_0 -ctvd q8_0
)

DRAFT_MX450_TRIM=(
    -md "$DRAFT" --spec-type draft-dspark -ngld 99
    -otd "markov_w1\.weight=CPU"
    -ctkd q8_0 -ctvd q8_0
)

run_case() {
    local label="$1"
    shift
    local ub="${UB:-32}"
    local nth="${NTH:-$N_PHYS}"
    local cpus="${CPUS:-$PHYS_CPUS}"
    echo "" | tee -a "$LOG_FILE"
    echo "================================================================" | tee -a "$LOG_FILE"
    echo "CASE: $label" | tee -a "$LOG_FILE"
    echo "================================================================" | tee -a "$LOG_FILE"

    taskset -c "$cpus" "$BUILD_DIR/bin/llama-cli" \
        -m "$MODEL" \
        -t "$nth" -tb "$nth" \
        -c "$CTX" -n "$N_PRED" \
        -b 128 -ub "$ub" \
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
        run_case "4b. MX450 ALL-24 attn + FULL DSpark on GPU + Q8_0 KV (4T, n_max=2)" \
            "${OT_MX450_ALL24_DRAFT[@]}" --cpu-moe-cache-mib "$CACHE_MIB_DSPARK" \
            "${DRAFT_MX450_FULL[@]}" --spec-draft-n-max 2

        if (( N_PHYS >= 4 )); then
            CPUS3=$(echo "$PHYS_CPUS" | awk -F, '{print $1","$2","$3}')
            NTH=3 CPUS="$CPUS3" run_case "4b-3T. MX450 ALL-24 attn + FULL DSpark on GPU + Q8_0 KV (3T + 1 free core for kcryptd/CUDA, n_max=2)" \
                "${OT_MX450_ALL24_DRAFT[@]}" --cpu-moe-cache-mib "$CACHE_MIB_DSPARK" \
                "${DRAFT_MX450_FULL[@]}" --spec-draft-n-max 2
        fi

        if (( SKIP_PROFILE == 0 )); then
            INKLING_PROFILE=1 run_case "4p. PROFILE ONLY (do not compare tok/s): 4b 4T phase/op breakdown" \
                "${OT_MX450_ALL24_DRAFT[@]}" --cpu-moe-cache-mib "$CACHE_MIB_DSPARK" \
                "${DRAFT_MX450_FULL[@]}" --spec-draft-n-max 2
        fi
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
grep -E "^CASE:|CUDA0 model buffer|CUDA0 \(MX450\)|cpu_moe_cache:|cpu_moe_cache stats:|cpu_moe_cache decode|Prompt:|Generation:|eval time|draft|accept|CUDA error|cudaMalloc failed|=== INKLING_PROFILE|SCHED |CPU |  op |=== END INKLING" "$LOG_FILE" || true
