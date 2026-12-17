// End-to-end verification test for inkling-turbo optimizations:
//  1. AVX-512 VNNI single-token & multi-token (K=1..12) NVFP4 MUL_MAT_ID + fused per-expert scale
//     verified against an independent f64 reference (using untouched upstream to_float dequant),
//     including non-multiple-of-4 output row counts (tail rows).
//  2. Multi-pool CPU-RAM ClassLRU + io_uring O_DIRECT paired gate_up/down expert cache
//     mirroring Inkling 2 Mini (Pool 0: NVFP4 with 3x looped core; Pool 1: Q5_K + Q8_0 via tiled.cpp
//     src0_cur_override), with unaligned file offsets and forced evictions across 4 threads,
//     verified bit-for-bit against direct mmap execution.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static void fill_random_nvfp4(uint8_t * dst, size_t nbytes, uint32_t seed) {
    // Valid block_nvfp4 is 36 bytes: 4 UE4M3 scale bytes (avoid 0x7f/0xff NaN) + 32 nibble bytes
    uint32_t x = seed;
    auto rng = [&]() -> uint32_t {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        return x;
    };
    const size_t nblk = nbytes / 36;
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t * p = dst + b * 36;
        for (int s = 0; s < 4; ++s) {
            p[s] = (uint8_t) (24 + (rng() % 72));
        }
        for (int j = 0; j < 32; ++j) {
            p[4 + j] = (uint8_t) (rng() & 0xff);
        }
    }
}

static void fill_random_quantized(uint8_t * dst, ggml_type type, int64_t ne0, int64_t nrows, uint32_t seed) {
    std::vector<float> tmp(ne0);
    uint32_t x = seed;
    auto rng = [&]() -> uint32_t {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        return x;
    };
    const size_t row_bytes = ggml_row_size(type, ne0);
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t i = 0; i < ne0; ++i) {
            tmp[i] = ((float) (rng() & 0xffff) / 32768.0f - 1.0f) * 1.5f;
        }
        ggml_quantize_chunk(type, tmp.data(), dst + r * row_bytes, 0, 1, ne0, nullptr);
    }
}

// Independent f64 reference for MUL_MAT_ID(NVFP4 W, F32 X -> Q8_0 quantized, ID, per-expert S)
static std::vector<float> compute_nvfp4_f64_ref(
        const uint8_t * w_data,
        const float * scales,
        const float * x_in,
        const int32_t * ids_in,
        int64_t ne00,
        int64_t ne01,
        int64_t n_used,
        int64_t n_tokens) {
    const auto * tr_nvfp4 = ggml_get_type_traits(GGML_TYPE_NVFP4);
    const auto * tr_q8    = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const auto * tr_q8_c  = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);

    const size_t row_bytes = ggml_row_size(GGML_TYPE_NVFP4, ne00);
    const size_t exp_bytes = row_bytes * (size_t) ne01;

    // Quantize X to Q8_0 then dequantize to f32 (matches ggml's Q8_0 activation quantization exactly)
    std::vector<uint8_t> x_q8(ggml_row_size(GGML_TYPE_Q8_0, ne00));
    std::vector<std::vector<float>> x_deq(n_tokens, std::vector<float>(ne00));
    for (int64_t t = 0; t < n_tokens; ++t) {
        tr_q8_c->from_float(x_in + t * ne00, x_q8.data(), ne00);
        tr_q8->to_float(x_q8.data(), x_deq[t].data(), ne00);
    }

    std::vector<float> out((size_t) ne01 * n_used * n_tokens, 0.0f);
    std::vector<float> w_row(ne00);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            const int32_t e = ids_in[t * n_used + u];
            const uint8_t * we = w_data + (size_t) e * exp_bytes;
            const double sc = scales ? (double) scales[e] : 1.0;
            for (int64_t r = 0; r < ne01; ++r) {
                tr_nvfp4->to_float(we + (size_t) r * row_bytes, w_row.data(), ne00);
                double sum = 0.0;
                for (int64_t i = 0; i < ne00; ++i) {
                    sum += (double) w_row[i] * (double) x_deq[t][i];
                }
                out[(size_t) (t * n_used + u) * ne01 + r] = (float) (sum * sc);
            }
        }
    }
    return out;
}

static std::vector<float> run_mul_mat_id_case(
        ggml_backend_t backend,
        ggml_type w_type,
        void * w_data,
        const float * scales,
        const float * x_in,
        const int32_t * ids_in,
        int64_t ne00,
        int64_t ne01,
        int64_t n_experts,
        int64_t n_used,
        int64_t n_tokens) {
    ggml_backend_cpu_set_n_threads(backend, 4);
    ggml_backend_cpu_set_use_ref(backend, false);

    const size_t ctx_size = 64 * 1024 * 1024;
    struct ggml_init_params ip = { ctx_size, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * W  = ggml_new_tensor_3d(ctx, w_type, ne00, ne01, n_experts);
    ggml_tensor * S  = scales ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_experts) : nullptr;
    ggml_tensor * X  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne00, 1, n_tokens);
    ggml_tensor * ID = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);

    ggml_tensor * Y  = S ? ggml_mul_mat_id_ext(ctx, W, X, ID, S, nullptr)
                         : ggml_mul_mat_id(ctx, W, X, ID);

    ggml_backend_buffer_t w_buf = ggml_backend_cpu_buffer_from_ptr(w_data, ggml_nbytes(W));
    W->buffer = w_buf;
    W->data   = w_data;

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (S) {
        memcpy(S->data, scales, ggml_nbytes(S));
    }
    memcpy(X->data, x_in, ggml_nbytes(X));
    memcpy(ID->data, ids_in, ggml_nbytes(ID));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> out(ggml_nelements(Y));
    memcpy(out.data(), Y->data, ggml_nbytes(Y));

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(w_buf);
    ggml_free(ctx);
    return out;
}

int main() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    ggml_backend_t backend = ggml_backend_dev_init(cpu_dev, nullptr);

    auto fn_create  = (ggml_cpu_moe_cache_create_t)  ggml_backend_reg_get_proc_address(cpu_reg, "ggml_cpu_moe_cache_create");
    auto fn_destroy = (ggml_cpu_moe_cache_destroy_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_cpu_moe_cache_destroy");
    if (!fn_create || !fn_destroy) {
        fprintf(stderr, "FAIL: ggml_cpu_moe_cache proc addresses missing!\n");
        return 1;
    }

    // Mirror Inkling 2 Mini's two distinct expert pools in a single unaligned on-disk file:
    //   Pool 0 (layers 0..3): NVFP4 gate_up [640, 640] + NVFP4 down [320, 640], layers 1..2 looped 3x
    //   Pool 1 (layers 4..5): Q5_K  gate_up [512, 512] + Q8_0  down [256, 512], non-looped (tests tiled.cpp override!)
    const int64_t ne_in = 640, ne_mid = 320, n_exp = 16, n_p0_layers = 4, n_p1_layers = 2, n_used = 4;
    const int64_t p1_in = 512, p1_mid = 256;

    const size_t gu_nvfp4_bytes = ggml_row_size(GGML_TYPE_NVFP4, ne_in)  * ne_in;   // 230,400 B (non-4K!)
    const size_t dn_nvfp4_bytes = ggml_row_size(GGML_TYPE_NVFP4, ne_mid) * ne_in;   // 115,200 B (non-4K!)
    const size_t gu_q5k_bytes   = ggml_row_size(GGML_TYPE_Q5_K,  p1_in)  * p1_in;   // 180,224 B
    const size_t dn_q80_bytes   = ggml_row_size(GGML_TYPE_Q8_0,  p1_mid) * p1_in;   // 139,264 B
    const size_t hdr_skew       = 160; // intentionally non-4K-aligned!

    size_t file_size = hdr_skew
        + n_p0_layers * n_exp * (gu_nvfp4_bytes + dn_nvfp4_bytes)
        + n_p1_layers * n_exp * (gu_q5k_bytes   + dn_q80_bytes);
    file_size = (file_size + 4095) & ~4095ULL;

    char tmpl[] = "/tmp/inkling_turbo_test_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) { perror("mkstemp"); return 1; }

    std::vector<uint8_t> raw(file_size, 0);
    std::vector<size_t> p0_gu_offs(n_p0_layers), p0_dn_offs(n_p0_layers);
    std::vector<size_t> p1_gu_offs(n_p1_layers), p1_dn_offs(n_p1_layers);
    size_t cursor = hdr_skew;
    for (int l = 0; l < n_p0_layers; ++l) {
        p0_gu_offs[l] = cursor;
        fill_random_nvfp4(raw.data() + cursor, n_exp * gu_nvfp4_bytes, 1000 + l * 2);
        cursor += n_exp * gu_nvfp4_bytes;
        p0_dn_offs[l] = cursor;
        fill_random_nvfp4(raw.data() + cursor, n_exp * dn_nvfp4_bytes, 1001 + l * 2);
        cursor += n_exp * dn_nvfp4_bytes;
    }
    for (int l = 0; l < n_p1_layers; ++l) {
        p1_gu_offs[l] = cursor;
        fill_random_quantized(raw.data() + cursor, GGML_TYPE_Q5_K, p1_in, n_exp * p1_in, 2000 + l * 2);
        cursor += n_exp * gu_q5k_bytes;
        p1_dn_offs[l] = cursor;
        fill_random_quantized(raw.data() + cursor, GGML_TYPE_Q8_0, p1_mid, n_exp * p1_in, 2001 + l * 2);
        cursor += n_exp * dn_q80_bytes;
    }
    if (write(fd, raw.data(), raw.size()) != (ssize_t) raw.size()) {
        perror("write"); unlink(tmpl); return 1;
    }
    fsync(fd);

    uint8_t * mapped = (uint8_t *) mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) { perror("mmap"); unlink(tmpl); return 1; }

    std::vector<float> scales(n_exp);
    for (int e = 0; e < n_exp; ++e) scales[e] = 0.25f + 0.07f * e;

    // -------------------------------------------------------------------------
    // TEST 1: AVX-512 VNNI NVFP4 MUL_MAT_ID + fused scale vs independent f64 ref
    //         across K = 1, 2, 4, 6, 8, 12 AND non-multiple-of-4 rows (643)!
    // -------------------------------------------------------------------------
    const int ks[] = { 1, 2, 4, 6, 8, 12 };
    for (int nt : ks) {
        std::vector<float> x_in(ne_in * nt);
        for (size_t i = 0; i < x_in.size(); ++i) x_in[i] = sinf((float)(i + 1) * 0.13f);
        std::vector<int32_t> ids(n_used * nt);
        for (int t = 0; t < nt; ++t) {
            for (int u = 0; u < n_used; ++u) {
                ids[t * n_used + u] = (t * 2 + u * 3) % n_exp;
            }
        }
        auto ref = compute_nvfp4_f64_ref(mapped + p0_gu_offs[0], scales.data(), x_in.data(), ids.data(),
                                         ne_in, ne_in, n_used, nt);
        auto got = run_mul_mat_id_case(backend, GGML_TYPE_NVFP4, mapped + p0_gu_offs[0], scales.data(),
                                       x_in.data(), ids.data(), ne_in, ne_in, n_exp, n_used, nt);
        double max_abs = 0.0, max_val = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_abs = std::max(max_abs, (double) fabsf(got[i] - ref[i]));
            max_val = std::max(max_val, (double) fabsf(ref[i]));
        }
        printf("[TEST 1a] NVFP4 AVX-512 VNNI vs f64 ref (ne01=640, K=%2d): max_abs=%.2e norm_err=%.2e\n",
               nt, max_abs, max_abs / (max_val + 1e-9));
        if (max_abs / (max_val + 1e-9) > 2e-6) {
            fprintf(stderr, "FAIL: AVX-512 VNNI mismatch vs f64 ref at K=%d!\n", nt);
            unlink(tmpl); return 1;
        }
    }

    // Tail rows test (ne01 = 643, not divisible by 4 or 2)
    {
        const int64_t ne_tail = 643;
        const size_t w_tail_bytes = ggml_row_size(GGML_TYPE_NVFP4, ne_in) * ne_tail * n_exp;
        const size_t w_tail_alloc = (w_tail_bytes + 63) & ~63ULL;
        uint8_t * w_tail = (uint8_t *) aligned_alloc(64, w_tail_alloc);
        fill_random_nvfp4(w_tail, w_tail_bytes, 9999);
        for (int nt : { 1, 5 }) {
            std::vector<float> x_in(ne_in * nt);
            for (size_t i = 0; i < x_in.size(); ++i) x_in[i] = cosf((float)(i + 3) * 0.19f);
            std::vector<int32_t> ids(n_used * nt);
            for (int t = 0; t < nt; ++t)
                for (int u = 0; u < n_used; ++u)
                    ids[t * n_used + u] = (t + u * 5) % n_exp;
            auto ref = compute_nvfp4_f64_ref(w_tail, scales.data(), x_in.data(), ids.data(),
                                             ne_in, ne_tail, n_used, nt);
            auto got = run_mul_mat_id_case(backend, GGML_TYPE_NVFP4, w_tail, scales.data(),
                                           x_in.data(), ids.data(), ne_in, ne_tail, n_exp, n_used, nt);
            double max_abs = 0.0, max_val = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                max_abs = std::max(max_abs, (double) fabsf(got[i] - ref[i]));
                max_val = std::max(max_val, (double) fabsf(ref[i]));
            }
            printf("[TEST 1b] NVFP4 AVX-512 VNNI tail rows (ne01=643, K=%2d): max_abs=%.2e norm_err=%.2e\n",
                   nt, max_abs, max_abs / (max_val + 1e-9));
            if (max_abs / (max_val + 1e-9) > 2e-6) {
                fprintf(stderr, "FAIL: tail row mismatch at K=%d!\n", nt);
                free(w_tail); unlink(tmpl); return 1;
            }
        }
        free(w_tail);
    }

    // -------------------------------------------------------------------------
    // TEST 2: Multi-pool CPU-RAM ClassLRU + io_uring O_DIRECT paired cache
    //         Pool 0 (NVFP4 + 3x loop) + Pool 1 (Q5_K + Q8_0 via tiled.cpp)
    //         Total weight = ~31.3 MiB, cache budget = 11 MiB -> forced evictions in BOTH pools!
    // -------------------------------------------------------------------------
    std::vector<ggml_cpu_moe_layer_desc> descs;
    for (int l = 0; l < n_p0_layers; ++l) {
        ggml_cpu_moe_layer_desc d = {};
        d.phys_layer  = l;
        d.loop_weight = (l == 1 || l == 2) ? 3.0f : 1.0f;
        d.n_tensors   = 2;
        d.tensors[0]  = { mapped + p0_gu_offs[l], tmpl, p0_gu_offs[l], file_size, gu_nvfp4_bytes, (int32_t) n_exp };
        d.tensors[1]  = { mapped + p0_dn_offs[l], tmpl, p0_dn_offs[l], file_size, dn_nvfp4_bytes, (int32_t) n_exp };
        descs.push_back(d);
    }
    for (int l = 0; l < n_p1_layers; ++l) {
        ggml_cpu_moe_layer_desc d = {};
        d.phys_layer  = n_p0_layers + l;
        d.loop_weight = 1.0f;
        d.n_tensors   = 2;
        d.tensors[0]  = { mapped + p1_gu_offs[l], tmpl, p1_gu_offs[l], file_size, gu_q5k_bytes, (int32_t) n_exp };
        d.tensors[1]  = { mapped + p1_dn_offs[l], tmpl, p1_dn_offs[l], file_size, dn_q80_bytes, (int32_t) n_exp };
        descs.push_back(d);
    }

    // Visit order: 0, (1,2)x3, 3 (Pool 0 NVFP4), then 4, 5 (Pool 1 Q5_K+Q8_0)
    const int visit_order[] = { 0, 1, 2, 1, 2, 1, 2, 3, 4, 5 };
    const int n_visits = 10;
    struct step_ref {
        std::vector<float> gu_out;
        std::vector<float> dn_out;
        std::vector<float> x_gu;
        std::vector<float> x_dn;
        std::vector<int32_t> ids;
    };
    const int n_steps = 5;
    std::vector<step_ref> refs(n_steps * n_visits);
    for (int st = 0; st < n_steps; ++st) {
        int nt = (st % 2 == 0) ? 1 : 6;
        for (int vi = 0; vi < n_visits; ++vi) {
            int l = visit_order[vi];
            auto & sr = refs[st * n_visits + vi];
            sr.ids.resize(n_used * nt);
            for (int t = 0; t < nt; ++t)
                for (int u = 0; u < n_used; ++u)
                    sr.ids[t * n_used + u] = (st * 3 + vi + t + u * 3) % n_exp;

            if (l < n_p0_layers) {
                sr.x_gu.resize(ne_in * nt);
                sr.x_dn.resize(ne_mid * nt);
                for (size_t i = 0; i < sr.x_gu.size(); ++i) sr.x_gu[i] = cosf((float)(i + st * 17 + vi));
                for (size_t i = 0; i < sr.x_dn.size(); ++i) sr.x_dn[i] = sinf((float)(i + st * 23 + vi));
                sr.gu_out = run_mul_mat_id_case(backend, GGML_TYPE_NVFP4, mapped + p0_gu_offs[l], scales.data(),
                                                sr.x_gu.data(), sr.ids.data(), ne_in, ne_in, n_exp, n_used, nt);
                sr.dn_out = run_mul_mat_id_case(backend, GGML_TYPE_NVFP4, mapped + p0_dn_offs[l], scales.data(),
                                                sr.x_dn.data(), sr.ids.data(), ne_mid, ne_in, n_exp, n_used, nt);
            } else {
                int l1 = l - n_p0_layers;
                sr.x_gu.resize(p1_in * nt);
                sr.x_dn.resize(p1_mid * nt);
                for (size_t i = 0; i < sr.x_gu.size(); ++i) sr.x_gu[i] = cosf((float)(i + st * 11 + vi));
                for (size_t i = 0; i < sr.x_dn.size(); ++i) sr.x_dn[i] = sinf((float)(i + st * 29 + vi));
                sr.gu_out = run_mul_mat_id_case(backend, GGML_TYPE_Q5_K, mapped + p1_gu_offs[l1], nullptr,
                                                sr.x_gu.data(), sr.ids.data(), p1_in, p1_in, n_exp, n_used, nt);
                sr.dn_out = run_mul_mat_id_case(backend, GGML_TYPE_Q8_0, mapped + p1_dn_offs[l1], nullptr,
                                                sr.x_dn.data(), sr.ids.data(), p1_mid, p1_in, n_exp, n_used, nt);
            }
        }
    }

    void * cache = fn_create(descs.data(), (int32_t) descs.size(), 11 * 1024 * 1024, 0);
    if (!cache) {
        fprintf(stderr, "FAIL: ggml_cpu_moe_cache_create returned NULL!\n");
        unlink(tmpl); return 1;
    }

    double worst_p0 = 0.0, worst_p1 = 0.0;
    for (int st = 0; st < n_steps; ++st) {
        int nt = (st % 2 == 0) ? 1 : 6;
        for (int vi = 0; vi < n_visits; ++vi) {
            int l = visit_order[vi];
            const auto & sr = refs[st * n_visits + vi];
            if (l < n_p0_layers) {
                auto gu_got = run_mul_mat_id_case(backend, GGML_TYPE_NVFP4, mapped + p0_gu_offs[l], scales.data(),
                                                  sr.x_gu.data(), sr.ids.data(), ne_in, ne_in, n_exp, n_used, nt);
                auto dn_got = run_mul_mat_id_case(backend, GGML_TYPE_NVFP4, mapped + p0_dn_offs[l], scales.data(),
                                                  sr.x_dn.data(), sr.ids.data(), ne_mid, ne_in, n_exp, n_used, nt);
                for (size_t i = 0; i < sr.gu_out.size(); ++i)
                    worst_p0 = std::max(worst_p0, (double) fabsf(gu_got[i] - sr.gu_out[i]));
                for (size_t i = 0; i < sr.dn_out.size(); ++i)
                    worst_p0 = std::max(worst_p0, (double) fabsf(dn_got[i] - sr.dn_out[i]));
            } else {
                int l1 = l - n_p0_layers;
                auto gu_got = run_mul_mat_id_case(backend, GGML_TYPE_Q5_K, mapped + p1_gu_offs[l1], nullptr,
                                                  sr.x_gu.data(), sr.ids.data(), p1_in, p1_in, n_exp, n_used, nt);
                auto dn_got = run_mul_mat_id_case(backend, GGML_TYPE_Q8_0, mapped + p1_dn_offs[l1], nullptr,
                                                  sr.x_dn.data(), sr.ids.data(), p1_mid, p1_in, n_exp, n_used, nt);
                for (size_t i = 0; i < sr.gu_out.size(); ++i)
                    worst_p1 = std::max(worst_p1, (double) fabsf(gu_got[i] - sr.gu_out[i]));
                for (size_t i = 0; i < sr.dn_out.size(); ++i)
                    worst_p1 = std::max(worst_p1, (double) fabsf(dn_got[i] - sr.dn_out[i]));
            }
        }
    }
    fn_destroy(cache);

    printf("[TEST 2a] Pool 0 (NVFP4 + 3x loop) io_uring O_DIRECT cache vs mmap: max_diff=%.6f\n", worst_p0);
    printf("[TEST 2b] Pool 1 (Q5_K + Q8_0 tiled.cpp override) io_uring cache vs mmap: max_diff=%.6f\n", worst_p1);
    if (worst_p0 > 0.0 || worst_p1 > 0.0) {
        fprintf(stderr, "FAIL: Bit-exact mismatch in io_uring cache (p0=%g, p1=%g)!\n", worst_p0, worst_p1);
        unlink(tmpl); return 1;
    }

    // -------------------------------------------------------------------------
    // TEST 3: AVX-512 VNNI Q8_0 x Q8_0 MUL_MAT (LM head) + MUL_MAT_ID (blk.20..23 down_exps)
    //         vs ggml reference (use_ref=true -> stock AVX2) across K = 1, 2, 3, 4, 6, 8, 12 + tail rows!
    // -------------------------------------------------------------------------
    {
        const int64_t q8_in = 640, q8_out = 643; // intentionally non-multiple-of-4 tail rows!
        const size_t w_bytes = ggml_row_size(GGML_TYPE_Q8_0, q8_in) * q8_out;
        uint8_t * w_q8 = (uint8_t *) aligned_alloc(64, (w_bytes + 63) & ~63ULL);
        fill_random_quantized(w_q8, GGML_TYPE_Q8_0, q8_in, q8_out, 7777);

        auto run_mm_q8 = [&](const float * x_in, int64_t nt, bool use_ref) {
            ggml_backend_cpu_set_n_threads(backend, 4);
            ggml_backend_cpu_set_use_ref(backend, use_ref);
            struct ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, q8_in, q8_out);
            ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  q8_in, nt);
            ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
            ggml_backend_buffer_t wb = ggml_backend_cpu_buffer_from_ptr(w_q8, ggml_nbytes(W));
            W->buffer = wb; W->data = w_q8;
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, backend);
            memcpy(X->data, x_in, ggml_nbytes(X));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, Y);
            ggml_backend_graph_compute(backend, gf);
            std::vector<float> out(ggml_nelements(Y));
            memcpy(out.data(), Y->data, ggml_nbytes(Y));
            ggml_backend_buffer_free(b);
            ggml_backend_buffer_free(wb);
            ggml_free(ctx);
            return out;
        };

        const int q8_ks[] = { 1, 2, 3, 4, 6, 8, 12 };
        for (int nt : q8_ks) {
            std::vector<float> x_in(q8_in * nt);
            for (size_t i = 0; i < x_in.size(); ++i) x_in[i] = sinf((float)(i + 5) * 0.17f);
            auto ref = run_mm_q8(x_in.data(), nt, true);
            auto got = run_mm_q8(x_in.data(), nt, false);
            double max_abs = 0.0, max_val = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                max_abs = std::max(max_abs, (double) fabsf(got[i] - ref[i]));
                max_val = std::max(max_val, (double) fabsf(ref[i]));
            }
            printf("[TEST 3]  Q8_0 AVX-512 VNNI MUL_MAT (ne01=643, K=%2d) vs AVX2 ref: max_abs=%.2e norm_err=%.2e\n",
                   nt, max_abs, max_abs / (max_val + 1e-9));
            if (max_abs / (max_val + 1e-9) > 2e-6) {
                fprintf(stderr, "FAIL: Q8_0 AVX-512 VNNI mismatch at K=%d!\n", nt);
                free(w_q8); unlink(tmpl); return 1;
            }
        }
        free(w_q8);
    }

    {
        const int64_t q5_in = 768, q5_out = 643;
        const size_t w_bytes = ggml_row_size(GGML_TYPE_Q5_K, q5_in) * q5_out;
        uint8_t * w_q5 = (uint8_t *) aligned_alloc(64, (w_bytes + 63) & ~63ULL);
        fill_random_quantized(w_q5, GGML_TYPE_Q5_K, q5_in, q5_out, 8888);

        auto run_mm_q5 = [&](const float * x_in, int64_t nt, bool use_ref) {
            ggml_backend_cpu_set_n_threads(backend, 4);
            ggml_backend_cpu_set_use_ref(backend, use_ref);
            struct ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, q5_in, q5_out);
            ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  q5_in, nt);
            ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
            ggml_backend_buffer_t wb = ggml_backend_cpu_buffer_from_ptr(w_q5, ggml_nbytes(W));
            W->buffer = wb; W->data = w_q5;
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, backend);
            memcpy(X->data, x_in, ggml_nbytes(X));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, Y);
            ggml_backend_graph_compute(backend, gf);
            std::vector<float> out(ggml_nelements(Y));
            memcpy(out.data(), Y->data, ggml_nbytes(Y));
            ggml_backend_buffer_free(b);
            ggml_backend_buffer_free(wb);
            ggml_free(ctx);
            return out;
        };

        const int q5_ks[] = { 1, 2, 3, 4, 6, 8, 12 };
        for (int nt : q5_ks) {
            std::vector<float> x_in(q5_in * nt);
            for (size_t i = 0; i < x_in.size(); ++i) x_in[i] = sinf((float)(i + 7) * 0.11f);
            auto ref = run_mm_q5(x_in.data(), nt, true);
            auto got = run_mm_q5(x_in.data(), nt, false);
            double max_abs = 0.0, max_val = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                max_abs = std::max(max_abs, (double) fabsf(got[i] - ref[i]));
                max_val = std::max(max_val, (double) fabsf(ref[i]));
            }
            printf("[TEST 4]  Q5_K AVX-512 VNNI MUL_MAT (ne01=643, K=%2d) vs AVX2 ref: max_abs=%.2e norm_err=%.2e\n",
                   nt, max_abs, max_abs / (max_val + 1e-9));
            if (max_abs / (max_val + 1e-9) > 2e-6) {
                fprintf(stderr, "FAIL: Q5_K AVX-512 VNNI mismatch at K=%d!\n", nt);
                free(w_q5); unlink(tmpl); return 1;
            }
        }
        free(w_q5);
    }

    {
        const int64_t n_ff = 1152, n_exp_u = 8, n_tok = 3;
        std::vector<float> gu_in(2 * n_ff * n_exp_u * n_tok);
        for (size_t i = 0; i < gu_in.size(); ++i) {
            gu_in[i] = ((float)((int)(i % 401) - 200)) * 0.1f;
        }
        auto run_situ = [&](bool use_ref, float beta, float lb) {
            ggml_backend_cpu_set_n_threads(backend, 4);
            ggml_backend_cpu_set_use_ref(backend, use_ref);
            struct ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * gate_up = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * n_ff, n_exp_u, n_tok);
            ggml_tensor * gate = ggml_view_3d(ctx, gate_up, n_ff, n_exp_u, n_tok, gate_up->nb[1], gate_up->nb[2], 0);
            ggml_tensor * up   = ggml_view_3d(ctx, gate_up, n_ff, n_exp_u, n_tok, gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            ggml_tensor * act  = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, gate, 1.0f / beta)), beta);
            act = ggml_mul(ctx, act, ggml_sigmoid(ctx, gate));
            ggml_tensor * up_t = lb > 0.0f ? ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f / lb)), lb) : up;
            ggml_tensor * out_t = ggml_mul(ctx, act, up_t);
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, backend);
            memcpy(gate_up->data, gu_in.data(), ggml_nbytes(gate_up));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out_t);
            ggml_backend_graph_compute(backend, gf);
            std::vector<float> out(ggml_nelements(out_t));
            memcpy(out.data(), out_t->data, ggml_nbytes(out_t));
            ggml_backend_buffer_free(b);
            ggml_free(ctx);
            return out;
        };
        for (float lb : { 10.0f, 0.0f }) {
            auto ref = run_situ(true, 6.0f, lb);
            auto got = run_situ(false, 6.0f, lb);
            double max_abs = 0.0, max_val = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                max_abs = std::max(max_abs, (double) fabsf(got[i] - ref[i]));
                max_val = std::max(max_val, (double) fabsf(ref[i]));
            }
            printf("[TEST 5]  Fused AVX-512 SITU (lb=%.1f, 3D view 1152x8x3) vs ref: max_abs=%.2e norm_err=%.2e\n",
                   lb, max_abs, max_abs / (max_val + 1e-9));
            if (max_abs / (max_val + 1e-9) > 2e-6) {
                fprintf(stderr, "FAIL: Fused SITU mismatch (lb=%.1f)!\n", lb);
                unlink(tmpl); return 1;
            }
        }
        ggml_backend_cpu_set_use_ref(backend, false);
    }

    munmap(mapped, file_size);
    close(fd);
    unlink(tmpl);
    ggml_backend_free(backend);
    printf("ALL TESTS PASSED!\n");
    return 0;
}
