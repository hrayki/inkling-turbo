#pragma once

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)

#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#ifdef __cplusplus
#define GGML_NVFP4_ALIGN64 alignas(64)
#else
#define GGML_NVFP4_ALIGN64 _Alignas(64)
#endif

static const uint8_t ggml_nvfp4_lut_u8_plus12[16] = {
    12, 13, 14, 15, 16, 18, 20, 24,
    12, 11, 10,  9,  8,  6,  4,  0,
};

static inline __m512 ggml_nvfp4_ue4m3_x16_avx512(__m128i bytes16) {
    const __m512i raw_x = _mm512_cvtepu8_epi32(bytes16);
    const __m512i v     = _mm512_and_epi32(raw_x, _mm512_set1_epi32(0x7f));
    const __m512  norm  = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(v, 20), _mm512_set1_epi32(119 << 23)));
    const __m512  sub   = _mm512_mul_ps(_mm512_cvtepi32_ps(v), _mm512_set1_ps(1.0f / 1024.0f));
    const __mmask16 m_sub = _mm512_cmplt_epi32_mask(v, _mm512_set1_epi32(8));
    const __mmask16 m_ok  = _mm512_cmpneq_epi32_mask(raw_x, _mm512_set1_epi32(0x7f));
    return _mm512_maskz_mov_ps(m_ok, _mm512_mask_blend_ps(m_sub, norm, sub));
}

static inline __m256 ggml_nvfp4_ue4m3_x8_avx512(__m128i bytes8_lo) {
    const __m256i raw_x = _mm256_cvtepu8_epi32(bytes8_lo);
    const __m256i v     = _mm256_and_si256(raw_x, _mm256_set1_epi32(0x7f));
    const __m256  norm  = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(v, 20), _mm256_set1_epi32(119 << 23)));
    const __m256  sub   = _mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(1.0f / 1024.0f));
    const __mmask8 m_sub = _mm256_cmplt_epi32_mask(v, _mm256_set1_epi32(8));
    const __mmask8 m_ok  = _mm256_cmpneq_epi32_mask(raw_x, _mm256_set1_epi32(0x7f));
    return _mm256_maskz_mov_ps(m_ok, _mm256_mask_blend_ps(m_sub, norm, sub));
}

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

static inline __m512 ggml_nvfp4_scales_avx512(const block_nvfp4 * b, const __m512i scale_idx) {
    uint32_t u0;
    memcpy(&u0, b->d, 4);
    const __m128 d4 = _mm256_castps256_ps128(ggml_nvfp4_ue4m3_x8_avx512(_mm_cvtsi32_si128((int) u0)));
    return _mm512_permutexvar_ps(scale_idx, _mm512_broadcast_f32x4(d4));
}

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
        const __m512 yd = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(dy0)), _mm256_set1_ps(dy1), 1);
        const __m512 scales = _mm512_mul_ps(ggml_nvfp4_scales_avx512(&x[ib], scale_idx), yd);
        accum = _mm512_fmadd_ps(scales, _mm512_cvtepi32_ps(dot), accum);
    }
    return _mm512_reduce_add_ps(accum);
}

#define GGML_NVFP4_MAX_NB 256
#define GGML_NVFP4_MAX_K  8

typedef struct {
    GGML_NVFP4_ALIGN64 __m512i qs;
    GGML_NVFP4_ALIGN64 __m512i neg_bias;
    GGML_NVFP4_ALIGN64 __m512  d;
    GGML_NVFP4_ALIGN64 __m256  d8;
    float                      pad[8];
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

    for (int ib = 0; ib < nb; ++ib) {
        ggml_nvfp4_y_elem_t * dst_ib = &py->e[ib * K];
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * y = y_ptrs[k];
            const __m512i y512 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y[2*ib + 0].qs)),
                _mm256_loadu_si256((const __m256i *) y[2*ib + 1].qs), 1);
            dst_ib[k].qs       = y512;
            dst_ib[k].neg_bias = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, twelve_u8, y512));

            const float dy0 = GGML_CPU_FP16_TO_FP32(y[2*ib + 0].d);
            const float dy1 = GGML_CPU_FP16_TO_FP32(y[2*ib + 1].d);
            dst_ib[k].d  = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(dy0)), _mm256_set1_ps(dy1), 1);
            dst_ib[k].d8 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(dy0)), _mm_set1_ps(dy1), 1);
        }
    }
}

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
        const __m128i d_shuf4 = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        const __m128 v_escale = _mm_set1_ps(expert_scale);
        int64_t r = 0;
        for (; r < n_rows4; r += 4) {
            const int64_t ir0 = ir0_start + r;
            const block_nvfp4 * GGML_RESTRICT x0 = (const block_nvfp4 *) (src0_base + (ir0 + 0)*nb01);
            const block_nvfp4 * GGML_RESTRICT x1 = (const block_nvfp4 *) (src0_base + (ir0 + 1)*nb01);
            const block_nvfp4 * GGML_RESTRICT x2 = (const block_nvfp4 *) (src0_base + (ir0 + 2)*nb01);
            const block_nvfp4 * GGML_RESTRICT x3 = (const block_nvfp4 *) (src0_base + (ir0 + 3)*nb01);

            __m512 acc = _mm512_setzero_ps();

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

                const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
                const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
                const __m512i s  = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));

                uint32_t u0, u1, u2, u3;
                memcpy(&u0, x0[ib].d, 4);
                memcpy(&u1, x1[ib].d, 4);
                memcpy(&u2, x2[ib].d, 4);
                memcpy(&u3, x3[ib].d, 4);
                const __m128i d_bytes = _mm_shuffle_epi8(_mm_set_epi32((int) u3, (int) u2, (int) u1, (int) u0), d_shuf4);
                const __m512 sc16 = _mm512_mul_ps(ggml_nvfp4_ue4m3_x16_avx512(d_bytes), yd);
                acc = _mm512_fmadd_ps(sc16, _mm512_cvtepi32_ps(s), acc);
            }
            const __m128 r0 = _mm512_castps512_ps128(acc);
            const __m128 r1 = _mm512_extractf32x4_ps(acc, 1);
            const __m128 r2 = _mm512_extractf32x4_ps(acc, 2);
            const __m128 r3 = _mm512_extractf32x4_ps(acc, 3);
            const __m128 sum4 = _mm_mul_ps(_mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3)), v_escale);
            _mm_storeu_ps(d0 + ir0, sum4);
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

    const __m128i d_shuf2 = _mm_setr_epi8(0, 4, 1, 5, 2, 6, 3, 7, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m512i pack2_idx = _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 0, 0, 0, 0, 0, 0, 0, 0);

#define GGML_NVFP4_RUN_2ROW_K(KC) do {                                                              \
        int64_t ir0 = ir0_start;                                                                    \
        const int64_t ir0_end2 = ir0_end - 1;                                                       \
        for (; ir0 < ir0_end2; ir0 += 2) {                                                          \
            const block_nvfp4 * GGML_RESTRICT x0 = (const block_nvfp4 *) (src0_base + (ir0 + 0)*nb01); \
            const block_nvfp4 * GGML_RESTRICT x1 = (const block_nvfp4 *) (src0_base + (ir0 + 1)*nb01); \
            __m256 a[(KC)];                                                                         \
            for (int k = 0; k < (KC); ++k) { a[k] = _mm256_setzero_ps(); }                          \
            for (int ib = 0; ib < nb; ++ib) {                                                       \
                if (ib + 4 < nb) {                                                                  \
                    _mm_prefetch((const char *) &x0[ib + 4], _MM_HINT_T0);                          \
                    _mm_prefetch((const char *) &x1[ib + 4], _MM_HINT_T0);                          \
                }                                                                                   \
                const __m512i w0 = ggml_nvfp4_unpack_u8_avx512(&x0[ib], m4b_256, idx_64, lut_u8);   \
                const __m512i w1 = ggml_nvfp4_unpack_u8_avx512(&x1[ib], m4b_256, idx_64, lut_u8);   \
                uint32_t u0, u1;                                                                    \
                memcpy(&u0, x0[ib].d, 4);                                                           \
                memcpy(&u1, x1[ib].d, 4);                                                           \
                const __m128i d_bytes = _mm_shuffle_epi8(_mm_set_epi32(0, 0, (int) u1, (int) u0), d_shuf2); \
                const __m256 sc8 = ggml_nvfp4_ue4m3_x8_avx512(d_bytes);                             \
                const ggml_nvfp4_y_elem_t * ye = &py->e[ib * (KC)];                                 \
                for (int k = 0; k < (KC); ++k) {                                                    \
                    const __m512i yq = ye[k].qs;                                                    \
                    const __m512i yb = ye[k].neg_bias;                                              \
                    const __m512i p0 = _mm512_dpbusd_epi32(yb, w0, yq);                             \
                    const __m512i p1 = _mm512_dpbusd_epi32(yb, w1, yq);                             \
                    const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1)); \
                    const __m512i s5 = _mm512_add_epi32(t0, _mm512_bsrli_epi128(t0, 8));            \
                    const __m256i s8 = _mm512_castsi512_si256(_mm512_permutexvar_epi32(pack2_idx, s5)); \
                    a[k] = _mm256_fmadd_ps(_mm256_mul_ps(sc8, ye[k].d8), _mm256_cvtepi32_ps(s8), a[k]); \
                }                                                                                   \
            }                                                                                       \
            for (int k = 0; k < (KC); ++k) {                                                        \
                const __m128 lo = _mm256_castps256_ps128(a[k]);                                     \
                const __m128 hi = _mm256_extractf128_ps(a[k], 1);                                   \
                const __m128 s4 = _mm_add_ps(lo, hi);                                               \
                const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));                            \
                dst_ptrs[k][ir0 + 0] = _mm_cvtss_f32(s2) * expert_scale;                            \
                dst_ptrs[k][ir0 + 1] = _mm_cvtss_f32(_mm_shuffle_ps(s2, s2, 1)) * expert_scale;     \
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

#endif
