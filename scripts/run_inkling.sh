#!/usr/bin/env bash
set -euo pipefail

# Turnkey launcher for Inkling 2 Mini on HP Pavilion 14-dv0xxx (i5-1135G7 + MX450 2GB + 16GB RAM + PM991 NVMe)
# Usage:
#   ./scripts/run_inkling.sh            # interactive CLI chat
#   ./scripts/run_inkling.sh --server   # OpenAI-compatible HTTP server on :8001

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build-laptop}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/inkling-2-mini}"
MODEL="$MODEL_DIR/Inkling-2-Mini-UD-Q4_K_M.gguf"
DRAFT="$MODEL_DIR/dspark-Inkling-2-Mini-Q8_0.gguf"

MODE="cli"
if [[ "${1:-}" == "--server" ]]; then
    MODE="server"
    shift
fi

PHYS_CPUS=$(lscpu -p=CPU,CORE | awk -F, '!/^#/ && !seen[$2]++ {cpus = (cpus ? cpus "," : "") $1} END {print cpus}')
N_PHYS=$(echo "$PHYS_CPUS" | awk -F, '{print NF}')

BIN="$BUILD_DIR/bin/llama-cli"
[[ "$MODE" == "server" ]] && BIN="$BUILD_DIR/bin/llama-server"

HAS_CUDA=0
if ldd "$BIN" 2>/dev/null | grep -qi "cudart\|ggml-cuda"; then
    HAS_CUDA=1
fi

AVAIL_MIB=$(awk '/MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo)
if (( HAS_CUDA == 1 )); then
    RESERVE_MIB=2816
else
    RESERVE_MIB=5120
fi
CACHE_MIB="${CACHE_MIB:-$(( AVAIL_MIB - RESERVE_MIB ))}"
(( CACHE_MIB < 2048 )) && CACHE_MIB=2048
(( CACHE_MIB > 10500 )) && CACHE_MIB=10500

GPU_ARGS=(-ngl 0)
DRAFT_NGL=(-ngld 0)
if (( HAS_CUDA == 1 )); then
    GPU_ARGS=(
        -ngl 99
        -cmoe
        -ot "token_embd\.=CPU,^output\.weight=CPU,blk\.(22|23)\.attn_.*=CPU"
    )
    DRAFT_NGL=(-ngld 99)
fi

DRAFT_ARGS=()
if [[ -f "$DRAFT" ]]; then
    DRAFT_ARGS=(-md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max 2 "${DRAFT_NGL[@]}")
fi

EXTRA_ARGS=(--jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0)
[[ "$MODE" == "server" ]] && EXTRA_ARGS+=(--port 8001)

exec taskset -c "$PHYS_CPUS" "$BIN" \
    -m "$MODEL" \
    -t "$N_PHYS" -tb "$N_PHYS" \
    -c "${CTX:-4096}" \
    -b 128 -ub 32 \
    -nr \
    --no-op-offload \
    -ctk q8_0 -ctv q8_0 -fa on \
    -fit off \
    --cpu-moe-cache-mib "$CACHE_MIB" \
    "${GPU_ARGS[@]}" \
    "${DRAFT_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
