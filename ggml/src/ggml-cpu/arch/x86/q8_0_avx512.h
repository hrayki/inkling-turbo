#pragma once

// Hardware-specific AVX-512 + AVX-512 VNNI kernels for Q8_0 x Q8_0 GEMV (K=1) and
// multi-token GEMM (K=2..8) targeting Intel Tiger Lake (i5-1135G7).
//
// Accelerates both:
//   - MUL_MAT    (e.g. Inkling 2 Mini 469 MiB Q8_0 output.weight LM head on CPU during DSpark verify)
//   - MUL_MAT_ID (e.g. Inkling 2 Mini blk.20..23 1.44 GB Q8_0 ffn_down_exps via io_uring RAM cache)
//
// Core trick:
//   Signed int8 weight q_w in [-128, 127] becomes unsigned u_w = q_w ^ 0x80 = q_w + 128 in [0, 255]
//   in one 1-cycle VPXORD. Pre-computing nb = -128 * sum_32(q_y) in lane 0 (block 0) and lane 8 (block 1)
//   lets a single _mm512_dpbusd_epi32(nb, u_w, q_y) compute two full block_q8_0 dot products (64 weights)
//   with exact int32 bias cancellation (zero FP32 catastrophic cancellation, zero overflow).

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)

#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define GGML_Q8_0_MAX_K   4
#define GGML_Q8_0_MAX_NP  256  // up to 256 * 64 = 16384 elements per row

// Interleaved [ip * K + k] layout: 192 bytes (3 cache lines) per (block-pair, token).
// At ne00=2304 (np=36), K=4 -> 27.6 KiB (fits 100% in Tiger Lake 48 KiB L1d!).
typedef struct __attribute__((aligned(64))) {
    int8_t  qs[64];
    int32_t nb[16]; // nb[0] = -128*sum(b0.qs), nb[8] = -128*sum(b1.qs), others = 0
    float   d[16];  // d[0..7] = fp32(b0.d), d[8..15] = fp32(b1.d)
} ggml_q8_0_y_entry_t;

typedef struct __attribute__((aligned(64))) {
    ggml_q8_0_y_entry_t e[GGML_Q8_0_MAX_NP * GGML_Q8_0_MAX_K];
} ggml_q8_0_packed_y_t;

static inline void ggml_q8_0_pack_y_strip_avx512(
        ggml_q8_0_packed_y_t * GGML_RESTRICT py,
        const block_q8_0 * const * GGML_RESTRICT y_ptrs,
        const int K,
        const int np) {
    for (int ip = 0; ip < np; ++ip) {
        const int base = ip * K;
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * b0 = &y_ptrs[k][2 * ip + 0];
            const block_q8_0 * b1 = &y_ptrs[k][2 * ip + 1];
            ggml_q8_0_y_entry_t * dst = &py->e[base + k];

            memcpy(dst->qs,      b0->qs, 32);
            memcpy(dst->qs + 32, b1->qs, 32);

            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 32; ++j) {
                s0 += (int32_t) b0->qs[j];
                s1 += (int32_t) b1->qs[j];
            }
            memset(dst->nb, 0, sizeof(dst->nb));
            dst->nb[0] = -128 * s0;
            dst->nb[8] = -128 * s1;

            const float d0 = GGML_CPU_FP16_TO_FP32(b0->d);
            const float d1 = GGML_CPU_FP16_TO_FP32(b1->d);
            _mm256_store_ps(dst->d + 0, _mm256_set1_ps(d0));
            _mm256_store_ps(dst->d + 8, _mm256_set1_ps(d1));
        }
    }
}

static inline __m512i ggml_q8_0_load_pair_u8(const block_q8_0 * b, const __m512i v80) {
    const __m256i lo = _mm256_loadu_si256((const __m256i *) b[0].qs);
    const __m256i hi = _mm256_loadu_si256((const __m256i *) b[1].qs);
    const __m512i qw = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    return _mm512_xor_si512(qw, v80);
}

static inline __m512 ggml_q8_0_load_pair_dx(const block_q8_0 * b) {
    const float dx0 = GGML_CPU_FP16_TO_FP32(b[0].d);
    const float dx1 = GGML_CPU_FP16_TO_FP32(b[1].d);
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(dx0)), _mm256_set1_ps(dx1), 1);
}

static inline void ggml_q8_0_gemv_k1_avx512(
        const char * GGML_RESTRICT src0,
        const size_t nb01,
        const int64_t ir0_start,
        const int64_t ir0_end,
        const int np,
        const ggml_q8_0_packed_y_t * GGML_RESTRICT py,
        float * GGML_RESTRICT dst0) {
    const __m512i v80 = _mm512_set1_epi8((char) 0x80);
    const int64_t n_rows  = ir0_end - ir0_start;
    const int64_t n_rows4 = n_rows & ~3LL;
    int64_t r = 0;

    for (; r < n_rows4; r += 4) {
        const int64_t ir0 = ir0_start + r;
        const block_q8_0 * x0 = (const block_q8_0 *) (src0 + (ir0 + 0) * nb01);
        const block_q8_0 * x1 = (const block_q8_0 *) (src0 + (ir0 + 1) * nb01);
        const block_q8_0 * x2 = (const block_q8_0 *) (src0 + (ir0 + 2) * nb01);
        const block_q8_0 * x3 = (const block_q8_0 *) (src0 + (ir0 + 3) * nb01);

        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();

        for (int ip = 0; ip < np; ++ip) {
            const ggml_q8_0_y_entry_t * ye = &py->e[ip];
            const __m512i yq = _mm512_load_si512((const __m512i *) ye->qs);
            const __m512i nb = _mm512_load_si512((const __m512i *) ye->nb);
            const __m512  yd = _mm512_load_ps(ye->d);

            const int b = 2 * ip;
            if (ip + 2 < np) {
                _mm_prefetch((const char *) (x0 + b + 4), _MM_HINT_T0);
                _mm_prefetch((const char *) (x1 + b + 4), _MM_HINT_T0);
                _mm_prefetch((const char *) (x2 + b + 4), _MM_HINT_T0);
                _mm_prefetch((const char *) (x3 + b + 4), _MM_HINT_T0);
            }

            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nb, ggml_q8_0_load_pair_u8(x0 + b, v80), yq)),
                                   _mm512_mul_ps(ggml_q8_0_load_pair_dx(x0 + b), yd), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nb, ggml_q8_0_load_pair_u8(x1 + b, v80), yq)),
                                   _mm512_mul_ps(ggml_q8_0_load_pair_dx(x1 + b), yd), acc1);
            acc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nb, ggml_q8_0_load_pair_u8(x2 + b, v80), yq)),
                                   _mm512_mul_ps(ggml_q8_0_load_pair_dx(x2 + b), yd), acc2);
            acc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nb, ggml_q8_0_load_pair_u8(x3 + b, v80), yq)),
                                   _mm512_mul_ps(ggml_q8_0_load_pair_dx(x3 + b), yd), acc3);
        }

        dst0[ir0 + 0] = _mm512_reduce_add_ps(acc0);
        dst0[ir0 + 1] = _mm512_reduce_add_ps(acc1);
        dst0[ir0 + 2] = _mm512_reduce_add_ps(acc2);
        dst0[ir0 + 3] = _mm512_reduce_add_ps(acc3);
    }

    for (; r < n_rows; ++r) {
        const int64_t ir0 = ir0_start + r;
        const block_q8_0 * x0 = (const block_q8_0 *) (src0 + ir0 * nb01);
        __m512 acc0 = _mm512_setzero_ps();
        for (int ip = 0; ip < np; ++ip) {
            const ggml_q8_0_y_entry_t * ye = &py->e[ip];
            const __m512i yq = _mm512_load_si512((const __m512i *) ye->qs);
            const __m512i nb = _mm512_load_si512((const __m512i *) ye->nb);
            const __m512  yd = _mm512_load_ps(ye->d);
            const int b = 2 * ip;
            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nb, ggml_q8_0_load_pair_u8(x0 + b, v80), yq)),
                                   _mm512_mul_ps(ggml_q8_0_load_pair_dx(x0 + b), yd), acc0);
        }
        dst0[ir0] = _mm512_reduce_add_ps(acc0);
    }
}

#define GGML_Q8_0_DEFINE_GEMM_K(K)                                                              \
static inline void ggml_q8_0_gemm_k##K##_avx512(                                                \
        const char * GGML_RESTRICT src0,                                                        \
        const size_t nb01,                                                                      \
        const int64_t ir0_start,                                                                \
        const int64_t ir0_end,                                                                  \
        const int np,                                                                           \
        const ggml_q8_0_packed_y_t * GGML_RESTRICT py,                                          \
        float * const * GGML_RESTRICT dst_ptrs) {                                               \
    const __m512i v80 = _mm512_set1_epi8((char) 0x80);                                          \
    const int64_t n_rows  = ir0_end - ir0_start;                                                \
    const int64_t n_rows2 = n_rows & ~1LL;                                                      \
    int64_t r = 0;                                                                              \
    for (; r < n_rows2; r += 2) {                                                               \
        const int64_t ir0 = ir0_start + r;                                                      \
        const block_q8_0 * x0 = (const block_q8_0 *) (src0 + (ir0 + 0) * nb01);                 \
        const block_q8_0 * x1 = (const block_q8_0 *) (src0 + (ir0 + 1) * nb01);                 \
        __m512 acc0[K];                                                                         \
        __m512 acc1[K];                                                                         \
        for (int k = 0; k < K; ++k) {                                                           \
            acc0[k] = _mm512_setzero_ps();                                                      \
            acc1[k] = _mm512_setzero_ps();                                                      \
        }                                                                                       \
        for (int ip = 0; ip < np; ++ip) {                                                       \
            const int b = 2 * ip;                                                               \
            if (ip + 2 < np) {                                                                  \
                _mm_prefetch((const char *) (x0 + b + 4), _MM_HINT_T0);                         \
                _mm_prefetch((const char *) (x1 + b + 4), _MM_HINT_T0);                         \
            }                                                                                   \
            const __m512i uw0 = ggml_q8_0_load_pair_u8(x0 + b, v80);                            \
            const __m512i uw1 = ggml_q8_0_load_pair_u8(x1 + b, v80);                            \
            const __m512  dx0 = ggml_q8_0_load_pair_dx(x0 + b);                                 \
            const __m512  dx1 = ggml_q8_0_load_pair_dx(x1 + b);                                 \
            const ggml_q8_0_y_entry_t * ye = &py->e[ip * K];                                    \
            for (int k = 0; k < K; ++k) {                                                       \
                const __m512i yq = _mm512_load_si512((const __m512i *) ye[k].qs);               \
                const __m512i nb = _mm512_load_si512((const __m512i *) ye[k].nb);               \
                const __m512  yd = _mm512_load_ps(ye[k].d);                                     \
                acc0[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nb, uw0, yq)), \
                                          _mm512_mul_ps(dx0, yd), acc0[k]);                     \
                acc1[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nb, uw1, yq)), \
                                          _mm512_mul_ps(dx1, yd), acc1[k]);                     \
            }                                                                                   \
        }                                                                                       \
        for (int k = 0; k < K; ++k) {                                                           \
            dst_ptrs[k][ir0 + 0] = _mm512_reduce_add_ps(acc0[k]);                               \
            dst_ptrs[k][ir0 + 1] = _mm512_reduce_add_ps(acc1[k]);                               \
        }                                                                                       \
    }                                                                                           \
    for (; r < n_rows; ++r) {                                                                   \
        const int64_t ir0 = ir0_start + r;                                                      \
        const block_q8_0 * x0 = (const block_q8_0 *) (src0 + ir0 * nb01);                       \
        __m512 acc0[K];                                                                         \
        for (int k = 0; k < K; ++k) acc0[k] = _mm512_setzero_ps();                              \
        for (int ip = 0; ip < np; ++ip) {                                                       \
            const int b = 2 * ip;                                                               \
            const __m512i uw0 = ggml_q8_0_load_pair_u8(x0 + b, v80);                            \
            const __m512  dx0 = ggml_q8_0_load_pair_dx(x0 + b);                                 \
            const ggml_q8_0_y_entry_t * ye = &py->e[ip * K];                                    \
            for (int k = 0; k < K; ++k) {                                                       \
                const __m512i yq = _mm512_load_si512((const __m512i *) ye[k].qs);               \
                const __m512i nb = _mm512_load_si512((const __m512i *) ye[k].nb);               \
                const __m512  yd = _mm512_load_ps(ye[k].d);                                     \
                acc0[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(nb, uw0, yq)), \
                                          _mm512_mul_ps(dx0, yd), acc0[k]);                     \
            }                                                                                   \
        }                                                                                       \
        for (int k = 0; k < K; ++k) {                                                           \
            dst_ptrs[k][ir0] = _mm512_reduce_add_ps(acc0[k]);                                   \
        }                                                                                       \
    }                                                                                           \
}

GGML_Q8_0_DEFINE_GEMM_K(2)
GGML_Q8_0_DEFINE_GEMM_K(3)
GGML_Q8_0_DEFINE_GEMM_K(4)

#undef GGML_Q8_0_DEFINE_GEMM_K

static inline void ggml_q8_0_gemm_strip_avx512(
        const char * GGML_RESTRICT src0,
        const size_t nb01,
        const int64_t ir0_start,
        const int64_t ir0_end,
        const int np,
        const ggml_q8_0_packed_y_t * GGML_RESTRICT py,
        float * const * GGML_RESTRICT dst_ptrs,
        const int K) {
    switch (K) {
        case 1: ggml_q8_0_gemv_k1_avx512(src0, nb01, ir0_start, ir0_end, np, py, dst_ptrs[0]); break;
        case 2: ggml_q8_0_gemm_k2_avx512(src0, nb01, ir0_start, ir0_end, np, py, dst_ptrs);    break;
        case 3: ggml_q8_0_gemm_k3_avx512(src0, nb01, ir0_start, ir0_end, np, py, dst_ptrs);    break;
        case 4: ggml_q8_0_gemm_k4_avx512(src0, nb01, ir0_start, ir0_end, np, py, dst_ptrs);    break;
        default: break;
    }
}

#endif // __AVX512F__ && __AVX512BW__ && __AVX512VL__ && __AVX512VNNI__
