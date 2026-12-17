#pragma once

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

static inline __m512 ggml_situ_rcp_nr_avx512(__m512 d) {
    const __m512 r0 = _mm512_rcp14_ps(d);
    return _mm512_mul_ps(r0, _mm512_fnmadd_ps(d, r0, _mm512_set1_ps(2.0f)));
}

static inline __m512 ggml_situ_exp_avx512(__m512 x) {
    const __m512 lo     = _mm512_set1_ps(-87.33654475f);
    const __m512 hi     = _mm512_set1_ps(88.37626266f);
    const __m512 log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    const __m512 c1     = _mm512_set1_ps(1.0f);
    const __m512 c2     = _mm512_set1_ps(0.5f);
    const __m512 c3     = _mm512_set1_ps(0.16666667163f);
    const __m512 c4     = _mm512_set1_ps(0.04166666791f);
    const __m512 c5     = _mm512_set1_ps(0.00833333377f);
    const __m512 c6     = _mm512_set1_ps(0.00138888892f);

    x = _mm512_max_ps(lo, _mm512_min_ps(hi, x));
    const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);

    __m512 p = _mm512_fmadd_ps(r, c6, c5);
    p = _mm512_fmadd_ps(r, p, c4);
    p = _mm512_fmadd_ps(r, p, c3);
    p = _mm512_fmadd_ps(r, p, c2);
    p = _mm512_fmadd_ps(r, p, c1);
    p = _mm512_fmadd_ps(r, p, c1);

    const __m512i k = _mm512_cvtps_epi32(fx);
    const __m512 pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(k, _mm512_set1_epi32(127)), 23));
    return _mm512_mul_ps(p, pow2k);
}

static inline __m512 ggml_situ_sigmoid_avx512(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 nx  = _mm512_xor_ps(x, _mm512_set1_ps(-0.0f));
    return ggml_situ_rcp_nr_avx512(_mm512_add_ps(one, ggml_situ_exp_avx512(nx)));
}

static inline __m512 ggml_situ_tanh_avx512(__m512 x) {
    const __m512i sign_mask = _mm512_set1_epi32((int) 0x80000000u);
    const __m512i abs_mask  = _mm512_set1_epi32(0x7fffffff);
    const __m512  one       = _mm512_set1_ps(1.0f);
    const __m512  neg2      = _mm512_set1_ps(-2.0f);
    const __m512  cap       = _mm512_set1_ps(10.0f);
    const __m512  thresh    = _mm512_set1_ps(0.25f);
    const __m512  p1        = _mm512_set1_ps(-0.3333333333f);
    const __m512  p2        = _mm512_set1_ps(0.1333333333f);
    const __m512  p3        = _mm512_set1_ps(-0.0539682540f);
    const __m512  p4        = _mm512_set1_ps(0.0218694885f);

    const __m512i xi   = _mm512_castps_si512(x);
    const __m512  ax   = _mm512_castsi512_ps(_mm512_and_epi32(xi, abs_mask));
    const __m512i sign = _mm512_and_epi32(xi, sign_mask);

    const __m512 e    = ggml_situ_exp_avx512(_mm512_mul_ps(neg2, _mm512_min_ps(ax, cap)));
    const __m512 t_hi = _mm512_mul_ps(_mm512_sub_ps(one, e), ggml_situ_rcp_nr_avx512(_mm512_add_ps(one, e)));

    const __m512 x2   = _mm512_mul_ps(ax, ax);
    __m512 t_lo = _mm512_fmadd_ps(x2, p4, p3);
    t_lo = _mm512_fmadd_ps(x2, t_lo, p2);
    t_lo = _mm512_fmadd_ps(x2, t_lo, p1);
    t_lo = _mm512_fmadd_ps(_mm512_mul_ps(ax, x2), t_lo, ax);

    const __mmask16 small_m = _mm512_cmp_ps_mask(ax, thresh, _CMP_LT_OQ);
    const __m512 mag = _mm512_mask_blend_ps(small_m, t_hi, t_lo);
    return _mm512_castsi512_ps(_mm512_or_epi32(_mm512_castps_si512(mag), sign));
}

static inline void ggml_situ_row_avx512(
        const float * GGML_RESTRICT gate,
        const float * GGML_RESTRICT up,
        float * GGML_RESTRICT dst,
        int64_t n,
        float inv_beta,
        float beta,
        float inv_lb,
        float lb,
        bool has_lb) {
    const __m512 v_inv_beta = _mm512_set1_ps(inv_beta);
    const __m512 v_beta     = _mm512_set1_ps(beta);
    const __m512 v_inv_lb   = _mm512_set1_ps(inv_lb);
    const __m512 v_lb       = _mm512_set1_ps(lb);

    int64_t i = 0;
    if (has_lb) {
        const __m512 v_scale = _mm512_mul_ps(v_beta, v_lb);
        for (; i + 16 <= n; i += 16) {
            const __m512 g  = _mm512_loadu_ps(gate + i);
            const __m512 u  = _mm512_loadu_ps(up + i);
            const __m512 tg = ggml_situ_tanh_avx512(_mm512_mul_ps(g, v_inv_beta));
            const __m512 sg = ggml_situ_sigmoid_avx512(g);
            const __m512 tu = ggml_situ_tanh_avx512(_mm512_mul_ps(u, v_inv_lb));
            const __m512 r  = _mm512_mul_ps(_mm512_mul_ps(v_scale, _mm512_mul_ps(tg, sg)), tu);
            _mm512_storeu_ps(dst + i, r);
        }
        for (; i < n; ++i) {
            const float g = gate[i];
            const float u = up[i];
            const float act = (beta * tanhf(g * inv_beta)) * (1.0f / (1.0f + expf(-g)));
            dst[i] = act * (lb * tanhf(u * inv_lb));
        }
    } else {
        for (; i + 16 <= n; i += 16) {
            const __m512 g  = _mm512_loadu_ps(gate + i);
            const __m512 u  = _mm512_loadu_ps(up + i);
            const __m512 tg = ggml_situ_tanh_avx512(_mm512_mul_ps(g, v_inv_beta));
            const __m512 sg = ggml_situ_sigmoid_avx512(g);
            const __m512 r  = _mm512_mul_ps(_mm512_mul_ps(v_beta, _mm512_mul_ps(tg, sg)), u);
            _mm512_storeu_ps(dst + i, r);
        }
        for (; i < n; ++i) {
            const float g = gate[i];
            const float u = up[i];
            const float act = (beta * tanhf(g * inv_beta)) * (1.0f / (1.0f + expf(-g)));
            dst[i] = act * u;
        }
    }
}

#endif
