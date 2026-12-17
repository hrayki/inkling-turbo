#pragma once

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)

#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#define GGML_Q5_K_MAX_K  4
#define GGML_Q5_K_MAX_NB 64

typedef struct __attribute__((aligned(64))) {
    int8_t  qs[256];
    int16_t bsums8[8];
    float   d;
    float   pad[11];
} ggml_q5_k_y_entry_t;

typedef struct __attribute__((aligned(64))) {
    ggml_q5_k_y_entry_t e[GGML_Q5_K_MAX_NB * GGML_Q5_K_MAX_K];
} ggml_q5_k_packed_y_t;

static inline void ggml_q5_k_pack_y_strip_avx512(
        ggml_q5_k_packed_y_t * GGML_RESTRICT py,
        const block_q8_K * const * GGML_RESTRICT y_ptrs,
        const int K,
        const int nb) {
    for (int ib = 0; ib < nb; ++ib) {
        const int base = ib * K;
        for (int k = 0; k < K; ++k) {
            const block_q8_K * y = &y_ptrs[k][ib];
            ggml_q5_k_y_entry_t * dst = &py->e[base + k];
            memcpy(dst->qs, y->qs, 256);
            for (int s = 0; s < 8; ++s) {
                dst->bsums8[s] = (int16_t) (y->bsums[2 * s + 0] + y->bsums[2 * s + 1]);
            }
            dst->d = y->d;
        }
    }
}

static inline void ggml_q5_k_unpack_scales_mins(
        const uint8_t * GGML_RESTRICT scales12,
        uint8_t sc_out[8],
        __m128i * mn_epi16_out) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];
    memcpy(utmp, scales12, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    memcpy(sc_out, &utmp[0], 8);
    const __m128i mn_u8 = _mm_set_epi32(0, 0, (int) utmp[3], (int) utmp[2]);
    *mn_epi16_out = _mm_cvtepu8_epi16(mn_u8);
}

static inline int32_t ggml_q5_k_dot_mins_bsums(__m128i mn16, const int16_t * bsums8) {
    const __m128i bs = _mm_loadu_si128((const __m128i *) bsums8);
    const __m128i prod = _mm_madd_epi16(mn16, bs);
    const __m128i hi = _mm_srli_si128(prod, 8);
    const __m128i s2 = _mm_add_epi32(prod, hi);
    const __m128i s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
    return _mm_cvtsi128_si32(s1);
}

static inline __m512i ggml_q5_k_unpack_64(
        const uint8_t * GGML_RESTRICT qs32,
        const __m256i hbits,
        const __m256i m_bit0,
        const __m256i m_bit1,
        const __m256i m4,
        const __m256i v16) {
    const __m256i q5bits = _mm256_loadu_si256((const __m256i *) qs32);
    const __m256i lo_raw = _mm256_and_si256(q5bits, m4);
    const __m256i hi_raw = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
    const __mmask32 k0 = _mm256_test_epi8_mask(hbits, m_bit0);
    const __mmask32 k1 = _mm256_test_epi8_mask(hbits, m_bit1);
    const __m256i q0 = _mm256_mask_add_epi8(lo_raw, k0, lo_raw, v16);
    const __m256i q1 = _mm256_mask_add_epi8(hi_raw, k1, hi_raw, v16);
    return _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
}

static inline __m512i ggml_q5_k_sc_vec(uint8_t s0, uint8_t s1) {
    return _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_set1_epi32((int32_t) s0)),
        _mm256_set1_epi32((int32_t) s1), 1);
}

static inline void ggml_q5_k_gemv_k1_avx512(
        const char * GGML_RESTRICT src0,
        const size_t nb01,
        const int64_t ir0_start,
        const int64_t ir0_end,
        const int nb,
        const ggml_q5_k_packed_y_t * GGML_RESTRICT py,
        float * GGML_RESTRICT dst0) {
    const __m256i m4   = _mm256_set1_epi8(0x0f);
    const __m256i v16  = _mm256_set1_epi8(16);
    const __m512i zero = _mm512_setzero_si512();
    const __m256i bmasks[8] = {
        _mm256_set1_epi8(1),  _mm256_set1_epi8(2),
        _mm256_set1_epi8(4),  _mm256_set1_epi8(8),
        _mm256_set1_epi8(16), _mm256_set1_epi8(32),
        _mm256_set1_epi8(64), _mm256_set1_epi8((char) 128),
    };

    const int64_t n_rows  = ir0_end - ir0_start;
    const int64_t n_rows2 = n_rows & ~1LL;
    int64_t r = 0;

    for (; r < n_rows2; r += 2) {
        const int64_t ir0 = ir0_start + r;
        const block_q5_K * x0 = (const block_q5_K *) (src0 + (ir0 + 0) * nb01);
        const block_q5_K * x1 = (const block_q5_K *) (src0 + (ir0 + 1) * nb01);

        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        float summs0 = 0.0f;
        float summs1 = 0.0f;

        for (int ib = 0; ib < nb; ++ib) {
            if (ib + 2 < nb) {
                _mm_prefetch((const char *) &x0[ib + 2], _MM_HINT_T0);
                _mm_prefetch((const char *) &x1[ib + 2], _MM_HINT_T0);
            }
            const ggml_q5_k_y_entry_t * ye = &py->e[ib];

            uint8_t sc0[8], sc1[8];
            __m128i mn0, mn1;
            ggml_q5_k_unpack_scales_mins(x0[ib].scales, sc0, &mn0);
            ggml_q5_k_unpack_scales_mins(x1[ib].scales, sc1, &mn1);

            const float dy = ye->d;
            summs0 += (-dy * GGML_CPU_FP16_TO_FP32(x0[ib].dmin)) * (float) ggml_q5_k_dot_mins_bsums(mn0, ye->bsums8);
            summs1 += (-dy * GGML_CPU_FP16_TO_FP32(x1[ib].dmin)) * (float) ggml_q5_k_dot_mins_bsums(mn1, ye->bsums8);

            const __m256i h0 = _mm256_loadu_si256((const __m256i *) x0[ib].qh);
            const __m256i h1 = _mm256_loadu_si256((const __m256i *) x1[ib].qh);

            __m512i sumi0 = zero;
            __m512i sumi1 = zero;

            for (int j = 0; j < 4; ++j) {
                const __m512i yq = _mm512_load_si512((const __m512i *) (ye->qs + 64 * j));
                const __m512i w0 = ggml_q5_k_unpack_64(x0[ib].qs + 32 * j, h0, bmasks[2 * j], bmasks[2 * j + 1], m4, v16);
                const __m512i w1 = ggml_q5_k_unpack_64(x1[ib].qs + 32 * j, h1, bmasks[2 * j], bmasks[2 * j + 1], m4, v16);

                const __m512i p0 = _mm512_dpbusd_epi32(zero, w0, yq);
                const __m512i p1 = _mm512_dpbusd_epi32(zero, w1, yq);

                sumi0 = _mm512_add_epi32(sumi0, _mm512_mullo_epi32(p0, ggml_q5_k_sc_vec(sc0[2 * j], sc0[2 * j + 1])));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_mullo_epi32(p1, ggml_q5_k_sc_vec(sc1[2 * j], sc1[2 * j + 1])));
            }

            acc0 = _mm512_fmadd_ps(_mm512_set1_ps(dy * GGML_CPU_FP16_TO_FP32(x0[ib].d)), _mm512_cvtepi32_ps(sumi0), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_set1_ps(dy * GGML_CPU_FP16_TO_FP32(x1[ib].d)), _mm512_cvtepi32_ps(sumi1), acc1);
        }

        dst0[ir0 + 0] = _mm512_reduce_add_ps(acc0) + summs0;
        dst0[ir0 + 1] = _mm512_reduce_add_ps(acc1) + summs1;
    }

    for (; r < n_rows; ++r) {
        const int64_t ir0 = ir0_start + r;
        const block_q5_K * x0 = (const block_q5_K *) (src0 + ir0 * nb01);
        __m512 acc0 = _mm512_setzero_ps();
        float summs0 = 0.0f;
        for (int ib = 0; ib < nb; ++ib) {
            const ggml_q5_k_y_entry_t * ye = &py->e[ib];
            uint8_t sc0[8];
            __m128i mn0;
            ggml_q5_k_unpack_scales_mins(x0[ib].scales, sc0, &mn0);
            const float dy = ye->d;
            summs0 += (-dy * GGML_CPU_FP16_TO_FP32(x0[ib].dmin)) * (float) ggml_q5_k_dot_mins_bsums(mn0, ye->bsums8);
            const __m256i h0 = _mm256_loadu_si256((const __m256i *) x0[ib].qh);
            __m512i sumi0 = zero;
            for (int j = 0; j < 4; ++j) {
                const __m512i yq = _mm512_load_si512((const __m512i *) (ye->qs + 64 * j));
                const __m512i w0 = ggml_q5_k_unpack_64(x0[ib].qs + 32 * j, h0, bmasks[2 * j], bmasks[2 * j + 1], m4, v16);
                sumi0 = _mm512_add_epi32(sumi0, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w0, yq), ggml_q5_k_sc_vec(sc0[2 * j], sc0[2 * j + 1])));
            }
            acc0 = _mm512_fmadd_ps(_mm512_set1_ps(dy * GGML_CPU_FP16_TO_FP32(x0[ib].d)), _mm512_cvtepi32_ps(sumi0), acc0);
        }
        dst0[ir0] = _mm512_reduce_add_ps(acc0) + summs0;
    }
}

#define GGML_Q5_K_DEFINE_GEMM_K(K)                                                              \
static inline void ggml_q5_k_gemm_k##K##_avx512(                                                \
        const char * GGML_RESTRICT src0,                                                        \
        const size_t nb01,                                                                      \
        const int64_t ir0_start,                                                                \
        const int64_t ir0_end,                                                                  \
        const int nb,                                                                           \
        const ggml_q5_k_packed_y_t * GGML_RESTRICT py,                                          \
        float * const * GGML_RESTRICT dst_ptrs) {                                               \
    const __m256i m4   = _mm256_set1_epi8(0x0f);                                                \
    const __m256i v16  = _mm256_set1_epi8(16);                                                  \
    const __m512i zero = _mm512_setzero_si512();                                                \
    const __m256i bmasks[8] = {                                                                 \
        _mm256_set1_epi8(1),  _mm256_set1_epi8(2),                                              \
        _mm256_set1_epi8(4),  _mm256_set1_epi8(8),                                              \
        _mm256_set1_epi8(16), _mm256_set1_epi8(32),                                             \
        _mm256_set1_epi8(64), _mm256_set1_epi8((char) 128),                                     \
    };                                                                                          \
    const int64_t n_rows = ir0_end - ir0_start;                                                 \
    for (int64_t r = 0; r < n_rows; ++r) {                                                      \
        const int64_t ir0 = ir0_start + r;                                                      \
        const block_q5_K * x0 = (const block_q5_K *) (src0 + ir0 * nb01);                       \
        __m512 acc[K];                                                                          \
        float summs[K];                                                                         \
        for (int k = 0; k < K; ++k) {                                                           \
            acc[k] = _mm512_setzero_ps();                                                       \
            summs[k] = 0.0f;                                                                    \
        }                                                                                       \
        for (int ib = 0; ib < nb; ++ib) {                                                       \
            if (ib + 2 < nb) {                                                                  \
                _mm_prefetch((const char *) &x0[ib + 2], _MM_HINT_T0);                          \
            }                                                                                   \
            uint8_t sc0[8];                                                                     \
            __m128i mn0;                                                                        \
            ggml_q5_k_unpack_scales_mins(x0[ib].scales, sc0, &mn0);                             \
            const float dx    = GGML_CPU_FP16_TO_FP32(x0[ib].d);                                \
            const float dxmin = -GGML_CPU_FP16_TO_FP32(x0[ib].dmin);                            \
            const __m256i h0  = _mm256_loadu_si256((const __m256i *) x0[ib].qh);                \
            const ggml_q5_k_y_entry_t * ye = &py->e[ib * K];                                    \
            __m512i sumi[K];                                                                    \
            for (int k = 0; k < K; ++k) {                                                       \
                sumi[k] = zero;                                                                 \
                summs[k] += (dxmin * ye[k].d) * (float) ggml_q5_k_dot_mins_bsums(mn0, ye[k].bsums8); \
            }                                                                                   \
            for (int j = 0; j < 4; ++j) {                                                       \
                const __m512i w0  = ggml_q5_k_unpack_64(x0[ib].qs + 32 * j, h0, bmasks[2 * j], bmasks[2 * j + 1], m4, v16); \
                const __m512i scv = ggml_q5_k_sc_vec(sc0[2 * j], sc0[2 * j + 1]);               \
                for (int k = 0; k < K; ++k) {                                                   \
                    const __m512i yq = _mm512_load_si512((const __m512i *) (ye[k].qs + 64 * j)); \
                    const __m512i p  = _mm512_dpbusd_epi32(zero, w0, yq);                       \
                    sumi[k] = _mm512_add_epi32(sumi[k], _mm512_mullo_epi32(p, scv));            \
                }                                                                               \
            }                                                                                   \
            for (int k = 0; k < K; ++k) {                                                       \
                acc[k] = _mm512_fmadd_ps(_mm512_set1_ps(dx * ye[k].d), _mm512_cvtepi32_ps(sumi[k]), acc[k]); \
            }                                                                                   \
        }                                                                                       \
        for (int k = 0; k < K; ++k) {                                                           \
            dst_ptrs[k][ir0] = _mm512_reduce_add_ps(acc[k]) + summs[k];                         \
        }                                                                                       \
    }                                                                                           \
}

GGML_Q5_K_DEFINE_GEMM_K(2)
GGML_Q5_K_DEFINE_GEMM_K(3)
GGML_Q5_K_DEFINE_GEMM_K(4)

#undef GGML_Q5_K_DEFINE_GEMM_K

static inline void ggml_q5_k_gemm_strip_avx512(
        const char * GGML_RESTRICT src0,
        const size_t nb01,
        const int64_t ir0_start,
        const int64_t ir0_end,
        const int nb,
        const ggml_q5_k_packed_y_t * GGML_RESTRICT py,
        float * const * GGML_RESTRICT dst_ptrs,
        const int K) {
    switch (K) {
        case 1: ggml_q5_k_gemv_k1_avx512(src0, nb01, ir0_start, ir0_end, nb, py, dst_ptrs[0]); break;
        case 2: ggml_q5_k_gemm_k2_avx512(src0, nb01, ir0_start, ir0_end, nb, py, dst_ptrs);    break;
        case 3: ggml_q5_k_gemm_k3_avx512(src0, nb01, ir0_start, ir0_end, nb, py, dst_ptrs);    break;
        case 4: ggml_q5_k_gemm_k4_avx512(src0, nb01, ir0_start, ir0_end, nb, py, dst_ptrs);    break;
        default: break;
    }
}

#endif
