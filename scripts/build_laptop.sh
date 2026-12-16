#!/usr/bin/env bash
set -euo pipefail

# Build inkling-turbo specifically tuned for HP Pavilion 14-dv0xxx:
#   CPU: Intel i5-1135G7 (Tiger Lake: AVX-512F/BW/VL/VBMI/VNNI, 4 physical cores)
#   GPU: NVIDIA GeForce MX450 (TU117M, sm_75, NO Tensor Cores -> native DP4a via GGML_CUDA_NO_TURING_MMA=ON)
#   I/O: Linux io_uring + O_DIRECT RAM-tier MoE expert streamer

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Make sure /opt/cuda/bin is in PATH on Arch/Omarchy if cuda was just installed
if [[ -d /opt/cuda/bin && ":$PATH:" != *":/opt/cuda/bin:"* ]]; then
    export PATH="/opt/cuda/bin:$PATH"
fi

USE_CUDA="OFF"
CUDA_ARGS=()
if command -v nvcc >/dev/null 2>&1; then
    USE_CUDA="ON"
    CUDA_ARGS=(
        -DGGML_CUDA=ON
        -DCMAKE_CUDA_ARCHITECTURES=75
        -DGGML_CUDA_NO_TURING_MMA=ON
        -DGGML_CUDA_FORCE_MMQ=ON
    )
    echo ">>> CUDA detected ($(nvcc --version | tail -n 1)): building with MX450 TU117M native DP4a support!"
else
    echo ">>> nvcc not found: building CPU Tiger Lake AVX-512 VNNI + io_uring build (install 'sudo pacman -S cuda' and re-run to add MX450 GPU)."
fi

BUILD_DIR="${BUILD_DIR:-build-laptop}"
cmake -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON \
    -DGGML_AVX512=ON \
    -DGGML_AVX512_VBMI=ON \
    -DGGML_AVX512_VNNI=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_UI=OFF \
    "${CUDA_ARGS[@]}"

cmake --build "$BUILD_DIR" -j "$(nproc)" --target llama-cli llama-server llama-bench llama-completion

echo ""
echo ">>> Build complete: $ROOT/$BUILD_DIR/bin/"
echo ">>> Binaries: llama-cli, llama-server, llama-bench, llama-completion"
echo ">>> CUDA MX450 enabled: $USE_CUDA"
