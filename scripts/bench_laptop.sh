#!/usr/bin/env bash
set -euo pipefail

# Head-to-head benchmark suite for Inkling 2 Mini UD-Q4_K_M + DSpark on HP Pavilion 14-dv0xxx
# Automatically pins 4 threads to the 4 physical cores and compares:
#   1. Stock-equivalent baseline (--cpu-moe-cache-mib 0, raw mmap)
#   2. + CPU-RAM ClassLRU + io_uring O_DIRECT cache (--cpu-moe-cache-mib <auto>)
#   3. + DSpark speculative decoding (n_max = 3, 5) [CPU-only or + MX450 2 GiB VRAM backbone offload]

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

# Auto-compute safe RAM cache MiB leaving 3 GiB headroom for OS/Hyprland/KV
AVAIL_MIB=$(awk '/MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo)
CACHE_MIB="${CACHE_MIB:-$(( AVAIL_MIB - 3072 ))}"
if (( CACHE_MIB < 2048 )); then CACHE_MIB=2048; fi
if (( CACHE_MIB > 11000 )); then CACHE_MIB=11000; fi
echo ">>> MemAvailable: ${AVAIL_MIB} MiB -> using --cpu-moe-cache-mib ${CACHE_MIB}"
if (( CACHE_MIB < 7500 )); then
    echo ">>> NOTE: Looped core is 6.88 GB (~7500 MiB cache needed to pin 100%). Closing heavy apps/tabs will boost tok/s."
fi

PROMPT="Write a fast, clean C++20 lock-free ring buffer (SPSC) with cache-line padding and explain memory ordering choices concisely."
N_PRED="${N_PRED:-96}"
CTX="${CTX:-4096}"

LOG_FILE=$(mktemp /tmp/inkling_bench_XXXXXX.log)
trap 'rm -f "$LOG_FILE"' EXIT

# Tensor overrides for 2.0 GiB MX450 VRAM fit:
#   - -cmoe: ALL routed experts + their NVFP4 .scale tensors -> CPU (served by our ClassLRU + io_uring RAM cache!)
#   - token_embd (492 MB, 1 row lookup/tok) -> CPU
#   - blk.20..23 attn (~115 MB, non-looped tail) -> CPU (gives ~330 MB headroom for KV + CUDA ctx + DSpark!)
#   - blk.0..19 attn (incl. ALL 12 looped core layers 6..17!) + output.weight + norms/convs + DSpark -> MX450 VRAM!
OT_MX450=(
    -ngl 99
    -cmoe
    -ot "token_embd\.=CPU"
    -ot "blk\.(20|21|22|23)\.attn_.*=CPU"
)

run_case() {
    local label="$1"
    shift
    echo "" | tee -a "$LOG_FILE"
    echo "================================================================" | tee -a "$LOG_FILE"
    echo "CASE: $label" | tee -a "$LOG_FILE"
    echo "================================================================" | tee -a "$LOG_FILE"

    # Stream live output: keep all generated tokens + key cache/timing lines, drop verbose GGUF header dump
    # -fit off skips auto-fit abort on oversized mmap models; -lv 4 enables GGML_LOG_INFO (cpu_moe_cache stats)
    taskset -c "$PHYS_CPUS" "$BUILD_DIR/bin/llama-cli" \
        -m "$MODEL" \
        -t "$N_PHYS" -tb "$N_PHYS" \
        -c "$CTX" -n "$N_PRED" \
        -b 512 -ub 256 \
        -nr \
        -ctk q8_0 -ctv q8_0 -fa on \
        -fit off --no-warmup \
        --temp 0.0 --seed 42 \
        -st --simple-io --show-timings --perf -lv 4 \
        -p "$PROMPT" \
        "$@" 2>&1 | tee -a "$LOG_FILE" | grep --line-buffered -vE "^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ [IDTW] (llama_model_loader|print_info|llama_kv_cache|llama_context|srv |slot |common_init|main:|build:|system_info|sched_reserve|graph_reserve)" || true
}

# 1. CPU-only baseline (stock mmap, AVX-512 VNNI active)
run_case "1. CPU-only + raw mmap (no RAM cache, AVX-512 VNNI on)" \
    -ngl 0 --cpu-moe-cache-mib 0

# 2. CPU-only + ClassLRU + io_uring O_DIRECT RAM cache
run_case "2. CPU-only + ClassLRU io_uring O_DIRECT cache (${CACHE_MIB} MiB)" \
    -ngl 0 --cpu-moe-cache-mib "$CACHE_MIB"

if (( HAS_CUDA == 1 )); then
    # 3. MX450 2GB VRAM backbone + ClassLRU io_uring RAM cache (no DSpark)
    run_case "3. MX450 backbone + ClassLRU io_uring RAM cache (no DSpark)" \
        "${OT_MX450[@]}" --cpu-moe-cache-mib "$CACHE_MIB"

    if [[ -f "$DRAFT" ]]; then
        for NMAX in 3 5 7; do
            run_case "4. FULL STACK: MX450 + io_uring RAM cache + DSpark (n_max=$NMAX)" \
                "${OT_MX450[@]}" --cpu-moe-cache-mib "$CACHE_MIB" \
                -md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max "$NMAX" -ngld 99
        done
    fi
else
    if [[ -f "$DRAFT" ]]; then
        for NMAX in 3 5; do
            run_case "3. CPU-only + ClassLRU io_uring RAM cache + DSpark (n_max=$NMAX)" \
                -ngl 0 --cpu-moe-cache-mib "$CACHE_MIB" \
                -md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max "$NMAX"
        done
    fi
fi

echo ""
echo "================================================================"
echo "SUMMARY SCOREBOARD"
echo "================================================================"
grep -E "^CASE:|cpu_moe_cache:|cpu_moe_cache stats:|Prompt:|Generation:|drafted|accepted" "$LOG_FILE" || true
