# inkling-turbo

Custom hardware-specific fork of `llama.cpp` engineered to run **Inkling 2 Mini** (`UD-Q4_K_M`, 16.61 GB + `DSpark` Q8_0, 0.50 GB) at maximum speed on constrained laptop hardware:

- **CPU:** 11th Gen Intel Core i5-1135G7 (Tiger Lake: 4C/8T, AVX-512F/BW/VL/VBMI/VNNI, 18W PL1)
- **RAM:** 1×16 GiB DDR4-3200 single-channel (22.46 GB/s sustained read)
- **GPU:** NVIDIA GeForce MX450 (`TU117M`, `sm_75`, 2048 MiB GDDR5 ~56 GB/s, **no Tensor Cores**, PCIe 4.0 x4)
- **Storage:** Samsung PM991 1TB NVMe behind LUKS (`dm-crypt`) + `btrfs` (`chattr +C` NOCOW)

## What We Changed Over Mainline `llama.cpp`

1. **AVX-512 + AVX-512 VNNI Single-Token & Multi-Token (`K=1..8`) `NVFP4 × Q8_0` Kernels**
   - Files: `ggml/src/ggml-cpu/arch/x86/nvfp4_avx512.h`, `ggml/src/ggml-cpu/arch/x86/quants.c`, `ggml/src/ggml-cpu/ggml-cpu.c`
   - Mainline only had an AVX2 single-vector (`nrc=1`) `NVFP4` dot product and omitted `NVFP4` from `tiled.cpp`, re-decoding and re-reading expert weights 5–7× during DSpark batch verification.
   - Uses a `+12` unsigned LUT shift (`kvalues_fp4 + 12 ∈ [0..24]`) + pre-computed `-12 * sum(y)` accumulator seed so each 64-weight `block_nvfp4` executes in a single `VPDPBUSD` (`_mm512_dpbusd_epi32`), with interleaved `[ib][k]` activation packing (eliminating L1d set-conflict aliasing) and fused per-expert `src[3]` scaling.
   - Measured single-core speedup (`-march=tigerlake`, `2304×2304`): **2.41× at K=1**, **4.76× at K=4**, **5.34× at K=6** (`norm_err < 1.7e-7`).

2. **CPU-RAM ClassLRU Expert Cache + Linux `io_uring` `O_DIRECT` Async NVMe Streamer (`--cpu-moe-cache-mib`)**
   - Files: `ggml/src/ggml-cpu/moe-ram-cache.h`, `ggml/src/ggml-cpu/moe-ram-cache.cpp`, `src/llama-model.cpp`, `ggml/src/ggml-cpu/tiled/tiled.cpp`
   - Mainline's `--moe-cache-mib` only caches into GPU VRAM and falls back to raw OS `mmap()` page faults (and `zram` swap thrashing) when host experts overflow system RAM.
   - Automatically detects looped core layers (`inkling2_loop` layers 6–17 = 3× visit weight → 6.88 GB total) and weights both pool budgets and ClassLRU CRF by `loop_weight`, pinning 100% of the looped core permanently in RAM.
   - Submits paired `ffn_gate_up_exps` + `ffn_down_exps` `O_DIRECT` reads in a single `io_uring_submit()` batch (current tensor queued first for minimum tail latency), overlaps all NVMe reads with AVX-512 compute on RAM-hit experts, streams misses out-of-order as CQEs arrive, and puts worker threads into 0%-CPU futex sleep during NVMe waits so Linux `dm-crypt` gets full Tiger Lake turbo.

3. **Native Turing `TU117M` / MX450 CUDA 13 Support (`-DGGML_CUDA_NO_TURING_MMA=ON`)**
   - Files: `ggml/CMakeLists.txt`, `ggml/src/ggml-cuda/{CMakeLists.txt,common.cuh,common-arch.cuh,mmq-config.cuh,ggml-cuda.cu}`
   - CUDA 13 dropped `compute_61`, leaving mainline unable to disable emulated Turing MMA Tensor Core instructions on Tensor-Core-less `TU117` cards (MX450 / GTX 1650).
   - `-DGGML_CUDA_NO_TURING_MMA=ON` compiles native `sm_75` SASS using pure DP4a MMQ tiles (`mmq-config-pascal-dp4a`) and non-MMA FlashAttention (`VEC` / `TILE`) on CUDA 13.

4. **2.0 GiB MX450 Backbone + DSpark Placement & Turnkey Scripts**
   - `scripts/build_laptop.sh` — auto-detects `nvcc`, builds Tiger Lake AVX-512 VNNI + `io_uring` (+ MX450 `sm_75` DP4a CUDA when installed).
   - `scripts/bench_laptop.sh` — pins 4 threads to the 4 physical cores via `taskset` and runs a full head-to-head tok/s scoreboard.
   - `scripts/run_inkling.sh` — interactive chat (`./scripts/run_inkling.sh`) or local OpenAI API server (`./scripts/run_inkling.sh --server`).

## Quick Start on Your Laptop

```bash
# 1. Clone & build (builds CPU+io_uring now; install 'sudo pacman -S cuda' and re-run to add MX450 GPU)
git clone https://github.com/hrayki/inkling-turbo.git ~/projects/inkling-turbo
cd ~/projects/inkling-turbo
./scripts/build_laptop.sh

# 2. Run the head-to-head benchmark suite (once model download finishes)
./scripts/bench_laptop.sh

# 3. Chat or serve locally
./scripts/run_inkling.sh
./scripts/run_inkling.sh --server
```
