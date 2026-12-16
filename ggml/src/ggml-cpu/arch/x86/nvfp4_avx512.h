#pragma once

// AVX-512 + AVX-512 VNNI kernels for GGML_TYPE_NVFP4 x GGML_TYPE_Q8_0.
// Targets Tiger Lake (i5-1135G7) and newer CPUs with AVX512F + AVX512BW + AVX512VL + AVX512VNNI
// (intentionally avoids AVX512_BF16 / AMX so binaries run natively on Tiger Lake).

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)

#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
#define GGML_NVFP4_ALIGN64 alignas(64)
#else
#define GGML_NVFP4_ALIGN64 _Alignas(64)
#endif

// kvalues_fp4 + 12 => unsigned [0..24], enabling single-instruction VPDPBUSD (u8 * i8 -> i32)
// Exact identity per 4-byte lane:
//   sum((w + 12) * y) + (-12 * sum(y)) == sum(w * y)
static const uint8_t ggml_nvfp4_lut_u8_plus12[16] = {
    12, 13, 14, 15, 16, 18, 20, 24,
    12, 11, 10,  9,  8,  6,  4,  0,
};

// Unpack one block_nvfp4 (64 E2M1 weights) into 64 unsigned bytes (w + 12) in exact y order:
//   bytes  0..15: subblock 0 (lo 0..7, hi 8..15)
//   bytes 16..31: subblock 1 (lo 16..23, hi 24..31)
//   bytes 32..47: subblock 2 (lo 32..39, hi 40..47)
//   bytes 48..63: subblock 3 (lo 48..55, hi 56..63)
static inline __m512i ggml_nvfp4_unpack_u8_avx512(
        const block_nvfp4 * b,
        const __m256i m4b_256,
        const __m512i idx_64,
        const __m512i lut_u8) {
    const __m256i q4_raw = _mm256_loadu_si256((const __m256i *) b->qs);
    const __m256i lo256  = _mm256_and_si256(q4_raw, m4b_256);
    const __m256i hi256  = _mm256_and_si256(_mm256_srli_epi16(q4_raw, 4), m4b_256);
    const __m512i nib512 = _mm512_permutex2var_epi64(
        _mm512_castsi256_si512(lo256), idx_64, _mm512_castsi256_si512(hi256));
    return _mm512_shuffle_epi8(lut_u8, nib512);
}

// Broadcast 4 UE4M3 block scales to 16 float lanes: [d0 x4, d1 x4, d2 x4, d3 x4]
static inline __m512 ggml_nvfp4_scales_avx512(const block_nvfp4 * b, const __m512i scale_idx) {
    const __m128 d4 = _mm_set_ps(
        GGML_CPU_UE4M3_TO_FP32(b->d[3]),
        GGML_CPU_UE4M3_TO_FP32(b->d[2]),
        GGML_CPU_UE4M3_TO_FP32(b->d[1]),
        GGML_CPU_UE4M3_TO_FP32(b->d[0]));
    return _mm512_permutexvar_ps(scale_idx, _mm512_broadcast_f32x4(d4));
}

// Standalone single-vector dot product: nvfp4 x q8_0
static inline float ggml_vec_dot_nvfp4_q8_0_avx512_vnni(int nb, const block_nvfp4 * GGML_RESTRICT x, const block_q8_0 * GGML_RESTRICT y) {
    const __m512i lut_u8    = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) ggml_nvfp4_lut_u8_plus12));
    const __m256i m4b_256   = _mm256_set1_epi8(0x0f);
    const __m512i idx_64    = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    const __m512i scale_idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i twelve_u8 = _mm512_set1_epi8(12);
    const __m512i zero      = _mm512_setzero_si512();

    __m512 accum = _mm512_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m512i w_u8 = ggml_nvfp4_unpack_u8_avx512(&x[ib], m4b_256, idx_64, lut_u8);
        const __m512i y512 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y[2*ib + 0].qs)),
            _mm256_loadu_si256((const __m256i *) y[2*ib + 1].qs), 1);

        const __m512i bias12 = _mm512_dpbusd_epi32(zero, twelve_u8, y512);
        const __m512i dot_u  = _mm512_dpbusd_epi32(zero, w_u8, y512);
        const __m512i dot    = _mm512_sub_epi32(dot_u, bias12);

        const float dy0 = GGML_CPU_FP16_TO_FP32(y[2*ib + 0].d);
        const float dy1 = GGML_CPU_FP16_TO_FP32(y[2*ib + 1].d);
        const __m128 s4 = _mm_set_ps(
            GGML_CPU_UE4M3_TO_FP32(x[ib].d[3]) * dy1,
            GGML_CPU_UE4M3_TO_FP32(x[ib].d[2]) * dy1,
            GGML_CPU_UE4M3_TO_FP32(x[ib].d[1]) * dy0,
            GGML_CPU_UE4M3_TO_FP32(x[ib].d[0]) * dy0);
        const __m512 scales = _mm512_permutexvar_ps(scale_idx, _mm512_broadcast_f32x4(s4));
        accum = _mm512_fmadd_ps(scales, _mm512_cvtepi32_ps(dot), accum);
    }
    return _mm512_reduce_add_ps(accum);
}

#define GGML_NVFP4_MAX_NB 256
#define GGML_NVFP4_MAX_K  8

// Contiguous per-(ib, k) packed activation block:
// Interleaving by [ib * K + k] eliminates L1d set-conflict aliasing across tokens!
typedef struct {
    GGML_NVFP4_ALIGN64 __m512i qs;       // 64 int8 activation bytes (2 Q8_0 blocks)
    GGML_NVFP4_ALIGN64 __m512i neg_bias; // -12 * sum_4(qs) per int32 lane (VPDPBUSD seed)
    GGML_NVFP4_ALIGN64 __m512  d;        // [dy0 x8, dy1 x8]
} ggml_nvfp4_y_elem_t;

typedef struct {
    GGML_NVFP4_ALIGN64 ggml_nvfp4_y_elem_t e[GGML_NVFP4_MAX_NB * GGML_NVFP4_MAX_K];
} ggml_nvfp4_packed_y_t;

static inline void ggml_nvfp4_pack_y_strip_avx512(
        ggml_nvfp4_packed_y_t * py,
        const block_q8_0 * const * y_ptrs,
        int K,
        int nb) {
    const __m512i twelve_u8 = _mm512_set1_epi8(12);
    const __m512i zero      = _mm512_setzero_si512();
    const __m512i yd_idx    = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);

    for (int ib = 0; ib < nb; ++ib) {
        ggml_nvfp4_y_elem_t * dst_ib = &py->e[ib * K];
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * y = y_ptrs[k];
            const __m512i y512 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y[2*ib + 0].qs)),
                _mm256_loadu_si256((const __m256i *) y[2*ib + 1].qs), 1);
            dst_ib[k].qs       = y512;
            dst_ib[k].neg_bias = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, twelve_u8, y512));

            const __m128 d2 = _mm_set_ps(
                0.0f, 0.0f,
                GGML_CPU_FP16_TO_FP32(y[2*ib + 1].d),
                GGML_CPU_FP16_TO_FP32(y[2*ib + 0].d));
            dst_ib[k].d = _mm512_permutexvar_ps(yd_idx, _mm512_broadcast_f32x4(d2));
        }
    }
}

// Compute dst_ptrs[k][ir0] = scale * dot(src0_row[ir0], y_ptrs[k]) for ir0 in [ir0_start, ir0_end), k in [0, K).
static inline void ggml_nvfp4_gemm_strip_avx512(
        const char * GGML_RESTRICT src0_base,
        size_t nb01,
        int64_t ir0_start,
        int64_t ir0_end,
        int nb,
        const ggml_nvfp4_packed_y_t * GGML_RESTRICT py,
        float * const * dst_ptrs,
        int K,
        float expert_scale) {
    const __m512i lut_u8    = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) ggml_nvfp4_lut_u8_plus12));
    const __m256i m4b_256   = _mm256_set1_epi8(0x0f);
    const __m512i idx_64    = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    const __m512i scale_idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);

    if (K == 1) {
        float * GGML_RESTRICT d0 = dst_ptrs[0];
        const int64_t n_rows = ir0_end - ir0_start;
        const int64_t n_rows4 = n_rows & ~3LL;
        int64_t r = 0;
        for (; r < n_rows4; r += 4) {
            const int64_t ir0 = ir0_start + r;
            const block_nvfp4 * GGML_RESTRICT x0 = (const block_nvfp4 *) (src0_base + (ir0 + 0)*nb01);
            const block_nvfp4 * GGML_RESTRICT x1 = (const block_nvfp4 *) (src0_base + (ir0 + 1)*nb01);
            const block_nvfp4 * GGML_RESTRICT x2 = (const block_nvfp4 *) (src0_base + (ir0 + 2)*nb01);
            const block_nvfp4 * GGML_RESTRICT x3 = (const block_nvfp4 *) (src0_base + (ir0 + 3)*nb01);

            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();

            for (int ib = 0; ib < nb; ++ib) {
                if (ib + 4 < nb) {
                    _mm_prefetch((const char *) &x0[ib + 4], _MM_HINT_T0);
                    _mm_prefetch((const char *) &x1[ib + 4], _MM_HINT_T0);
                    _mm_prefetch((const char *) &x2[ib + 4], _MM_HINT_T0);
                    _mm_prefetch((const char *) &x3[ib + 4], _MM_HINT_T0);
                }
                const __m512i yq = py->e[ib].qs;
                const __m512i yb = py->e[ib].neg_bias;
                const __m512  yd = py->e[ib].d;

                const __m512i w0 = ggml_nvfp4_unpack_u8_avx512(&x0[ib], m4b_256, idx_64, lut_u8);
                const __m512i w1 = ggml_nvfp4_unpack_u8_avx512(&x1[ib], m4b_256, idx_64, lut_u8);
                const __m512i w2 = ggml_nvfp4_unpack_u8_avx512(&x2[ib], m4b_256, idx_64, lut_u8);
                const __m512i w3 = ggml_nvfp4_unpack_u8_avx512(&x3[ib], m4b_256, idx_64, lut_u8);

                const __m512i p0 = _mm512_dpbusd_epi32(yb, w0, yq);
                const __m512i p1 = _mm512_dpbusd_epi32(yb, w1, yq);
                const __m512i p2 = _mm512_dpbusd_epi32(yb, w2, yq);
                const __m512i p3 = _mm512_dpbusd_epi32(yb, w3, yq);

                a0 = _mm512_fmadd_ps(_mm512_mul_ps(ggml_nvfp4_scales_avx512(&x0[ib], scale_idx), yd), _mm512_cvtepi32_ps(p0), a0);
                a1 = _mm512_fmadd_ps(_mm512_mul_ps(ggml_nvfp4_scales_avx512(&x1[ib], scale_idx), yd), _mm512_cvtepi32_ps(p1), a1);
                a2 = _mm512_fmadd_ps(_mm512_mul_ps(ggml_nvfp4_scales_avx512(&x2[ib], scale_idx), yd), _mm512_cvtepi32_ps(p2), a2);
                a3 = _mm512_fmadd_ps(_mm512_mul_ps(ggml_nvfp4_scales_avx512(&x3[ib], scale_idx), yd), _mm512_cvtepi32_ps(p3), a3);
            }
            d0[ir0 + 0] = _mm512_reduce_add_ps(a0) * expert_scale;
            d0[ir0 + 1] = _mm512_reduce_add_ps(a1) * expert_scale;
            d0[ir0 + 2] = _mm512_reduce_add_ps(a2) * expert_scale;
            d0[ir0 + 3] = _mm512_reduce_add_ps(a3) * expert_scale;
        }
        for (; r < n_rows; ++r) {
            const int64_t ir0 = ir0_start + r;
            const block_nvfp4 * GGML_RESTRICT x0 = (const block_nvfp4 *) (src0_base + ir0*nb01);
            __m512 a0 = _mm512_setzero_ps();
            for (int ib = 0; ib < nb; ++ib) {
                const __m512i w0 = ggml_nvfp4_unpack_u8_avx512(&x0[ib], m4b_256, idx_64, lut_u8);
                const __m512i p0 = _mm512_dpbusd_epi32(py->e[ib].neg_bias, w0, py->e[ib].qs);
                a0 = _mm512_fmadd_ps(_mm512_mul_ps(ggml_nvfp4_scales_avx512(&x0[ib], scale_idx), py->e[ib].d), _mm512_cvtepi32_ps(p0), a0);
            }
            d0[ir0] = _mm512_reduce_add_ps(a0) * expert_scale;
        }
        return;
    }

#define GGML_NVFP4_RUN_2ROW_K(KC) do {                                                              \
        int64_t ir0 = ir0_start;                                                                    \
        const int64_t ir0_end2 = ir0_end - 1;                                                       \
        for (; ir0 < ir0_end2; ir0 += 2) {                                                          \
            const block_nvfp4 * GGML_RESTRICT x0 = (const block_nvfp4 *) (src0_base + (ir0 + 0)*nb01); \
            const block_nvfp4 * GGML_RESTRICT x1 = (const block_nvfp4 *) (src0_base + (ir0 + 1)*nb01); \
            __m512 a0[(KC)], a1[(KC)];                                                              \
            for (int k = 0; k < (KC); ++k) { a0[k] = _mm512_setzero_ps(); a1[k] = _mm512_setzero_ps(); } \
            for (int ib = 0; ib < nb; ++ib) {                                                       \
                if (ib + 4 < nb) {                                                                  \
                    _mm_prefetch((const char *) &x0[ib + 4], _MM_HINT_T0);                          \
                    _mm_prefetch((const char *) &x1[ib + 4], _MM_HINT_T0);                          \
                }                                                                                   \
                const __m512i w0 = ggml_nvfp4_unpack_u8_avx512(&x0[ib], m4b_256, idx_64, lut_u8);   \
                const __m512i w1 = ggml_nvfp4_unpack_u8_avx512(&x1[ib], m4b_256, idx_64, lut_u8);   \
                const __m512  s0 = ggml_nvfp4_scales_avx512(&x0[ib], scale_idx);                    \
                const __m512  s1 = ggml_nvfp4_scales_avx512(&x1[ib], scale_idx);                    \
                const ggml_nvfp4_y_elem_t * ye = &py->e[ib * (KC)];                                 \
                for (int k = 0; k < (KC); ++k) {                                                    \
                    const __m512i yq = ye[k].qs;                                                    \
                    const __m512i yb = ye[k].neg_bias;                                              \
                    const __m512  yd = ye[k].d;                                                     \
                    const __m512i p0 = _mm512_dpbusd_epi32(yb, w0, yq);                             \
                    const __m512i p1 = _mm512_dpbusd_epi32(yb, w1, yq);                             \
                    a0[k] = _mm512_fmadd_ps(_mm512_mul_ps(s0, yd), _mm512_cvtepi32_ps(p0), a0[k]);  \
                    a1[k] = _mm512_fmadd_ps(_mm512_mul_ps(s1, yd), _mm512_cvtepi32_ps(p1), a1[k]);  \
                }                                                                                   \
            }                                                                                       \
            for (int k = 0; k < (KC); ++k) {                                                        \
                dst_ptrs[k][ir0 + 0] = _mm512_reduce_add_ps(a0[k]) * expert_scale;                  \
                dst_ptrs[k][ir0 + 1] = _mm512_reduce_add_ps(a1[k]) * expert_scale;                  \
            }                                                                                       \
        }                                                                                           \
        if (ir0 < ir0_end) {                                                                        \
            const block_nvfp4 * GGML_RESTRICT x0 = (const block_nvfp4 *) (src0_base + ir0*nb01);    \
            __m512 a0[(KC)];                                                                        \
            for (int k = 0; k < (KC); ++k) { a0[k] = _mm512_setzero_ps(); }                         \
            for (int ib = 0; ib < nb; ++ib) {                                                       \
                const __m512i w0 = ggml_nvfp4_unpack_u8_avx512(&x0[ib], m4b_256, idx_64, lut_u8);   \
                const __m512  s0 = ggml_nvfp4_scales_avx512(&x0[ib], scale_idx);                    \
                const ggml_nvfp4_y_elem_t * ye = &py->e[ib * (KC)];                                 \
                for (int k = 0; k < (KC); ++k) {                                                    \
                    const __m512i p0 = _mm512_dpbusd_epi32(ye[k].neg_bias, w0, ye[k].qs);           \
                    a0[k] = _mm512_fmadd_ps(_mm512_mul_ps(s0, ye[k].d), _mm512_cvtepi32_ps(p0), a0[k]); \
                }                                                                                   \
            }                                                                                       \
            for (int k = 0; k < (KC); ++k) {                                                        \
                dst_ptrs[k][ir0] = _mm512_reduce_add_ps(a0[k]) * expert_scale;                      \
            }                                                                                       \
        }                                                                                           \
    } while (0)

    switch (K) {
        case 2: GGML_NVFP4_RUN_2ROW_K(2); break;
        case 3: GGML_NVFP4_RUN_2ROW_K(3); break;
        case 4: GGML_NVFP4_RUN_2ROW_K(4); break;
        case 5: GGML_NVFP4_RUN_2ROW_K(5); break;
        case 6: GGML_NVFP4_RUN_2ROW_K(6); break;
        case 7: GGML_NVFP4_RUN_2ROW_K(7); break;
        case 8: GGML_NVFP4_RUN_2ROW_K(8); break;
        default: break;
    }
#undef GGML_NVFP4_RUN_2ROW_K
}

#endif // __AVX512F__ && __AVX512BW__ && __AVX512VL__ && __AVX512VNNI__
