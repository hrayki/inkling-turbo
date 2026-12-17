#include "moe-ram-cache.h"

#include "ggml-impl.h"
#include "inkling-prof.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

#if defined(__linux__) && defined(GGML_USE_IO_URING)
#include <liburing.h>
#endif

namespace {

static constexpr size_t kMinAlign = 4096;

static inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

static inline uint64_t now_ns() {
#if defined(__linux__)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
#else
    return 0;
#endif
}

static size_t query_mem_available_bytes() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key, unit;
        size_t kb = 0;
        while (f >> key >> kb) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kb * 1024ull;
                break;
            }
        }
    }
    return avail;
#else
    return 0;
#endif
}

struct backing_file {
    std::string path;
    int         fd        = -1;
    bool        direct_io = false;
    size_t      align     = kMinAlign;
    uint64_t    size      = 0;

    ~backing_file() {
#if defined(__linux__)
        if (fd >= 0) {
            close(fd);
        }
#endif
    }
};

// Complete an O_DIRECT or normal pread cleanly across short reads and EINTR.
static bool pread_full(int fd, uint8_t * buf, size_t aligned_len, size_t valid_end, uint64_t aligned_offs, size_t align) {
#if defined(__linux__)
    size_t done = 0;
    while (done < valid_end) {
        const ssize_t n = pread(fd, buf + done, aligned_len - done, (off_t) (aligned_offs + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return done >= valid_end;
        }
        if (done + (size_t) n >= valid_end) {
            return true;
        }
        const size_t next = (done + (size_t) n) & ~(align - 1);
        if (next <= done) {
            return false;
        }
        done = next;
    }
    return true;
#else
    (void) fd; (void) buf; (void) aligned_len; (void) valid_end; (void) aligned_offs; (void) align;
    return false;
#endif
}

// Frequency + recency ClassLRU with per-layer loop-weight boost.
// Looped core layers (e.g. Inkling 2 Mini layers 6..17, loop_weight=3.0) accumulate CRF 9x faster
// than non-looped outer layers, keeping 100% of the looped core pinned in RAM automatically.
struct ram_class_lru {
    static constexpr int   n_class       = 8;
    static constexpr float crf_half_life = 128.0f;

    int32_t n_layers = 0;
    int32_t n_expert = 0;
    int32_t n_slots  = 0;

    std::vector<int32_t> slot_of;   // [n_layers * n_expert], -1 if not cached
    std::vector<int32_t> key_of;    // [n_slots], -1 if empty
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<int8_t>  list_of;
    int32_t head[n_class];
    int32_t tail[n_class];

    std::vector<float>   crf;        // [n_layers * n_expert]
    std::vector<int64_t> last_use;   // [n_layers * n_expert]
    std::vector<int64_t> clock;      // [n_layers]
    std::vector<float>   loop_boost; // [n_layers]

    void init(int32_t nl, int32_t ne, int32_t ns, const std::vector<float> & boosts) {
        n_layers   = nl;
        n_expert   = ne;
        n_slots    = ns;
        loop_boost = boosts;

        slot_of.assign((size_t) nl * ne, -1);
        key_of.assign(ns, -1);
        prev.resize(ns);
        next.resize(ns);
        for (int32_t s = 0; s < ns; ++s) {
            prev[s] = s - 1;
            next[s] = (s + 1 < ns) ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        if (ns > 0) {
            head[0] = 0;
            tail[0] = ns - 1;
        }
        list_of.assign(ns, 0);
        crf.assign((size_t) nl * ne, 0.0f);
        last_use.assign((size_t) nl * ne, -1);
        clock.assign(nl, 0);
    }

    int32_t make_key(int32_t l, int32_t e) const { return l * n_expert + e; }
    int32_t key_layer(int32_t key) const { return key / n_expert; }

    static int class_of_crf(float x) {
        if (x <= 1.0f) {
            return 0;
        }
        return std::min(n_class - 1, (int) std::log2(x));
    }

    void move_mru(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c]    = s;
        list_of[s] = (int8_t) c;
    }

    void touch(int32_t l, int32_t e, float count) {
        const int32_t key = make_key(l, e);
        const int64_t age = (last_use[key] >= 0) ? (clock[l] - last_use[key]) : 0;
        const float dec   = (last_use[key] >= 0) ? std::exp2(-(float) age / crf_half_life) : 0.0f;
        crf[key]          = std::fma(crf[key], dec, loop_boost[l] * count);
        last_use[key]     = clock[l];
        const int32_t s   = slot_of[key];
        if (s >= 0) {
            move_mru(s, class_of_crf(crf[key]));
        }
    }

    int32_t pick_victim(const std::vector<uint8_t> & pinned, const std::vector<uint8_t> & inflight_mask) const {
        int32_t best_outer = -1;
        double  best_outer_score = -1.0;
        int32_t best_loop  = -1;
        double  best_loop_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            bool got_outer = false;
            bool got_loop  = false;
            for (int32_t s = head[c]; s >= 0; s = next[s]) {
                if (pinned[s] || inflight_mask[s] != 0) {
                    continue;
                }
                const int32_t key = key_of[s];
                if (key < 0) {
                    return s;
                }
                const int32_t l     = key_layer(key);
                const bool    is_lp = loop_boost[l] > 1.0f;
                if ((is_lp && got_loop) || (!is_lp && got_outer)) {
                    continue;
                }
                const int64_t age   = std::max<int64_t>(0, clock[l] - last_use[key]);
                const double  b     = (double) loop_boost[l];
                const double  score = std::ldexp((double) (age + 1), -c) / (b * b);
                if (is_lp) {
                    got_loop = true;
                    if (score > best_loop_score) {
                        best_loop       = s;
                        best_loop_score = score;
                    }
                } else {
                    got_outer = true;
                    if (score > best_outer_score) {
                        best_outer       = s;
                        best_outer_score = score;
                    }
                }
                if (got_outer && got_loop) {
                    break;
                }
            }
        }
        return (best_outer >= 0) ? best_outer : best_loop;
    }
};

struct io_req_meta {
    int32_t  slot         = -1;
    int32_t  t_idx        = -1;
    int      fd           = -1;
    uint8_t * dst_buf     = nullptr;
    uint64_t aligned_offs = 0;
    size_t   aligned_len  = 0;
    size_t   valid_end    = 0;
    size_t   align        = kMinAlign;
    bool     active       = false;
    bool     is_decode    = false;
};

struct pool_layer {
    int32_t phys_layer  = -1;
    float   loop_weight = 1.0f;
    int32_t n_experts   = 0;
    struct tensor_info {
        const void * data          = nullptr;
        int          file_idx      = -1;
        uint64_t     file_offset   = 0;
        size_t       expert_stride = 0;
    } tensors[GGML_CPU_MOE_MAX_TENSORS];
};

struct cache_pool {
    int32_t n_tensors = 0;
    int32_t n_experts = 0;
    size_t  align     = kMinAlign;
    size_t  expert_stride[GGML_CPU_MOE_MAX_TENSORS] = {};
    size_t  sub_offset[GGML_CPU_MOE_MAX_TENSORS]    = {};
    size_t  sub_cap[GGML_CPU_MOE_MAX_TENSORS]       = {};
    size_t  slot_stride = 0;

    std::vector<pool_layer> layers;

    int32_t   n_slots   = 0;
    uint8_t * slab      = nullptr;
    size_t    slab_size = 0;

    ram_class_lru        lru;
    std::vector<uint8_t> ready_mask;
    std::vector<uint8_t> inflight_mask;
    std::vector<uint8_t> pinned;
    std::vector<uint8_t> pending_miss; // slot is awaited by current plan's tensor_idx
    std::vector<int32_t> pending_expert;
    std::vector<uint16_t> skew; // [n_slots * GGML_CPU_MOE_MAX_TENSORS]

    // io_uring ring (one per pool, owned by Thread 0 under op_mutex)
    bool use_uring = false;
#if defined(__linux__) && defined(GGML_USE_IO_URING)
    struct io_uring ring = {};
    static constexpr int kRingDepth = 512;
#endif
    static constexpr int kMaxReqs = 512;
    io_req_meta reqs[kMaxReqs];
    int32_t     n_inflight_reqs = 0;

    // Fallback sync queue when io_uring is unavailable
    std::vector<int32_t> sync_pending_reqs;

    std::mutex              op_mutex;
    bool                    active_valid     = false;
    bool                    active_is_decode = false;
    ggml_cpu_moe_plan       active_plan      = {};
    std::vector<int32_t>    pinned_slots_list;

    std::mutex              cv_mutex;
    std::condition_variable cv_ready;
    std::atomic<int32_t>    n_ready{0};

    uint64_t stat_hits             = 0;
    uint64_t stat_misses           = 0;
    uint64_t stat_loop_hits        = 0;
    uint64_t stat_loop_misses      = 0;
    uint64_t stat_paired_hits      = 0;
    uint64_t stat_direct_bytes     = 0;
    uint64_t stat_io_wait_ns       = 0;
    uint64_t stat_dec_calls        = 0;
    uint64_t stat_dec_active_exps  = 0;
    uint64_t stat_dec_hits         = 0;
    uint64_t stat_dec_misses       = 0;
    uint64_t stat_dec_loop_hits    = 0;
    uint64_t stat_dec_loop_misses  = 0;
    uint64_t stat_dec_direct_bytes = 0;
    uint64_t stat_dec_io_wait_ns   = 0;

    uint8_t * slot_buf(int32_t s, int32_t t) const {
        return slab + (size_t) s * slot_stride + sub_offset[t];
    }

    const char * slot_data(int32_t s, int32_t t) const {
        return (const char *) (slot_buf(s, t) + skew[(size_t) s * GGML_CPU_MOE_MAX_TENSORS + t]);
    }

    ~cache_pool() {
#if defined(__linux__) && defined(GGML_USE_IO_URING)
        if (use_uring) {
            io_uring_queue_exit(&ring);
            use_uring = false;
        }
#endif
        if (slab) {
            free(slab);
            slab = nullptr;
        }
    }
};

struct tensor_binding {
    struct cpu_moe_cache_impl * cache      = nullptr;
    int32_t                     pool_id    = -1;
    int32_t                     layer_idx  = -1;
    int32_t                     tensor_idx = -1;
};

struct cpu_moe_cache_impl {
    std::vector<std::unique_ptr<backing_file>> files;
    std::vector<std::unique_ptr<cache_pool>>   pools;
    std::vector<const void *>                  registered_ptrs;

    int32_t find_or_open_file(const char * path, uint64_t size) {
        for (size_t i = 0; i < files.size(); ++i) {
            if (files[i]->path == path) {
                return (int32_t) i;
            }
        }
        auto bf = std::make_unique<backing_file>();
        bf->path  = path;
        bf->size  = size;
        bf->align = kMinAlign;
#if defined(__linux__)
        long ps = sysconf(_SC_PAGESIZE);
        if (ps > 0 && ((size_t) ps & ((size_t) ps - 1)) == 0) {
            bf->align = std::max<size_t>(kMinAlign, (size_t) ps);
        }
        bf->fd = open(path, O_RDONLY | O_DIRECT);
        if (bf->fd >= 0) {
            bf->direct_io = true;
        } else {
            bf->fd        = open(path, O_RDONLY);
            bf->direct_io = false;
        }
        if (bf->fd < 0) {
            return -1;
        }
#else
        return -1;
#endif
        files.push_back(std::move(bf));
        return (int32_t) files.size() - 1;
    }

    int alloc_req_slot(cache_pool & pool) {
        for (int i = 0; i < cache_pool::kMaxReqs; ++i) {
            if (!pool.reqs[i].active) {
                return i;
            }
        }
        return -1;
    }

    void finish_req(cache_pool & pool, int req_id, ssize_t res) {
        io_req_meta & r = pool.reqs[req_id];
        if (!r.active) {
            return;
        }
        if (res < 0 || (size_t) res < r.valid_end) {
            // Short read or EINTR/EAGAIN: finish synchronously via pread
            if (!pread_full(r.fd, r.dst_buf, r.aligned_len, r.valid_end, r.aligned_offs, r.align)) {
                GGML_LOG_ERROR("cpu_moe_cache: O_DIRECT read failed (fd=%d offs=%llu len=%zu errno=%d)\n",
                    r.fd, (unsigned long long) r.aligned_offs, r.aligned_len, errno);
            }
        }
        pool.stat_direct_bytes += r.aligned_len;
        if (r.is_decode) {
            pool.stat_dec_direct_bytes += r.aligned_len;
        }
        pool.inflight_mask[r.slot] &= (uint8_t) ~(1u << r.t_idx);
        pool.ready_mask[r.slot]    |= (uint8_t) (1u << r.t_idx);
        r.active = false;
        pool.n_inflight_reqs--;
    }

    void drain_completed_nonblock(cache_pool & pool) {
#if defined(__linux__) && defined(GGML_USE_IO_URING)
        if (!pool.use_uring || pool.n_inflight_reqs == 0) {
            return;
        }
        struct io_uring_cqe * cqe = nullptr;
        while (pool.n_inflight_reqs > 0 && io_uring_peek_cqe(&pool.ring, &cqe) == 0 && cqe != nullptr) {
            const int req_id = (int) io_uring_cqe_get_data64(cqe);
            const ssize_t res = cqe->res;
            io_uring_cqe_seen(&pool.ring, cqe);
            finish_req(pool, req_id, res);
        }
#else
        (void) pool;
#endif
    }

    // Waits for one CQE and returns the completed (slot, t_idx).
    bool wait_one_cqe(cache_pool & pool, int32_t & out_slot, int32_t & out_tidx) {
        out_slot = -1;
        out_tidx = -1;
#if defined(__linux__) && defined(GGML_USE_IO_URING)
        if (pool.use_uring) {
            if (pool.n_inflight_reqs <= 0) {
                return false;
            }
            struct io_uring_cqe * cqe = nullptr;
            int ret = io_uring_peek_cqe(&pool.ring, &cqe);
            if (ret != 0 || cqe == nullptr) {
                const uint64_t t0 = now_ns();
                do {
                    ret = io_uring_wait_cqe(&pool.ring, &cqe);
                } while (ret == -EINTR);
                const uint64_t dt = now_ns() - t0;
                pool.stat_io_wait_ns += dt;
                if (pool.active_is_decode) {
                    pool.stat_dec_io_wait_ns += dt;
                }
                if (ret < 0 || cqe == nullptr) {
                    return false;
                }
            }
            const int req_id = (int) io_uring_cqe_get_data64(cqe);
            const ssize_t res = cqe->res;
            io_uring_cqe_seen(&pool.ring, cqe);
            out_slot = pool.reqs[req_id].slot;
            out_tidx = pool.reqs[req_id].t_idx;
            finish_req(pool, req_id, res);
            return true;
        }
#endif
        if (!pool.sync_pending_reqs.empty()) {
            const int req_id = pool.sync_pending_reqs.front();
            pool.sync_pending_reqs.erase(pool.sync_pending_reqs.begin());
            const uint64_t t0 = now_ns();
            io_req_meta & r = pool.reqs[req_id];
            out_slot = r.slot;
            out_tidx = r.t_idx;
            const bool ok = pread_full(r.fd, r.dst_buf, r.aligned_len, r.valid_end, r.aligned_offs, r.align);
            const uint64_t dt = now_ns() - t0;
            pool.stat_io_wait_ns += dt;
            if (pool.active_is_decode) {
                pool.stat_dec_io_wait_ns += dt;
            }
            finish_req(pool, req_id, ok ? (ssize_t) r.valid_end : -1);
            return true;
        }
        return false;
    }

    void queue_read(cache_pool & pool, int32_t l_idx, int32_t e, int32_t s, int32_t t_idx, int & queued_sqes) {
        const auto & tinfo = pool.layers[l_idx].tensors[t_idx];
        const backing_file & bf = *files[tinfo.file_idx];

        const uint64_t raw_offs     = tinfo.file_offset + (uint64_t) e * tinfo.expert_stride;
        const uint64_t aligned_offs = raw_offs & ~(uint64_t) (bf.align - 1);
        const size_t   skew         = (size_t) (raw_offs - aligned_offs);
        const size_t   valid_end    = skew + tinfo.expert_stride;
        size_t         aligned_len  = align_up(valid_end, bf.align);
        if (aligned_offs + aligned_len > bf.size) {
            // Keep aligned_len >= valid_end; O_DIRECT short-reads cleanly at EOF
            aligned_len = align_up(std::min<size_t>(aligned_len, (size_t) (bf.size - aligned_offs)), bf.align);
            if (aligned_len < valid_end) {
                aligned_len = align_up(valid_end, bf.align);
            }
        }
        GGML_ASSERT(aligned_len <= pool.sub_cap[t_idx]);

        pool.skew[(size_t) s * GGML_CPU_MOE_MAX_TENSORS + t_idx] = (uint16_t) skew;

        int req_id = alloc_req_slot(pool);
        while (req_id < 0) {
#if defined(__linux__) && defined(GGML_USE_IO_URING)
            if (pool.use_uring && queued_sqes > 0) {
                io_uring_submit(&pool.ring);
                queued_sqes = 0;
            }
#endif
            int32_t ds, dt;
            if (!wait_one_cqe(pool, ds, dt)) {
                break;
            }
            req_id = alloc_req_slot(pool);
        }
        GGML_ASSERT(req_id >= 0);

        io_req_meta & r = pool.reqs[req_id];
        r.slot         = s;
        r.t_idx        = t_idx;
        r.fd           = bf.fd;
        r.dst_buf      = pool.slot_buf(s, t_idx);
        r.aligned_offs = aligned_offs;
        r.aligned_len  = aligned_len;
        r.valid_end    = valid_end;
        r.align        = bf.align;
        r.active       = true;
        r.is_decode    = pool.active_is_decode;

        pool.inflight_mask[s] |= (uint8_t) (1u << t_idx);
        pool.n_inflight_reqs++;

#if defined(__linux__) && defined(GGML_USE_IO_URING)
        if (pool.use_uring) {
            struct io_uring_sqe * sqe = io_uring_get_sqe(&pool.ring);
            if (sqe == nullptr) {
                io_uring_submit(&pool.ring);
                queued_sqes = 0;
                sqe = io_uring_get_sqe(&pool.ring);
            }
            if (sqe != nullptr) {
                io_uring_prep_read(sqe, bf.fd, r.dst_buf, (unsigned) aligned_len, aligned_offs);
                io_uring_sqe_set_data64(sqe, (uint64_t) req_id);
                queued_sqes++;
                return;
            }
        }
#endif
        pool.sync_pending_reqs.push_back(req_id);
    }

    void drain_all(cache_pool & pool) {
#if defined(__linux__) && defined(GGML_USE_IO_URING)
        if (pool.use_uring) {
            io_uring_submit(&pool.ring);
        }
#endif
        while (pool.n_inflight_reqs > 0) {
            int32_t ds, dt;
            if (!wait_one_cqe(pool, ds, dt)) {
                break;
            }
        }
    }
};

// Global fast registry of active CPU MoE caches
static std::atomic<int32_t>                         g_active_caches{0};
static std::mutex                                   g_reg_mutex;
static std::unordered_map<const void *, tensor_binding> g_bindings;

static bool lookup_binding(const void * ptr, tensor_binding & out) {
    if (g_active_caches.load(std::memory_order_acquire) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_reg_mutex);
    auto it = g_bindings.find(ptr);
    if (it == g_bindings.end()) {
        return false;
    }
    out = it->second;
    return true;
}

} // namespace

extern "C" {

bool ggml_cpu_moe_cache_active(void) {
    return g_active_caches.load(std::memory_order_acquire) > 0;
}

void * ggml_cpu_moe_cache_create(
        const ggml_cpu_moe_layer_desc * layers,
        int32_t                         n_layers,
        size_t                          budget_bytes,
        int32_t                         auto_mode) {
#if !defined(__linux__)
    (void) layers; (void) n_layers; (void) budget_bytes; (void) auto_mode;
    return nullptr;
#else
    if (!layers || n_layers <= 0) {
        return nullptr;
    }
    if (budget_bytes == 0 && auto_mode == 0) {
        return nullptr;
    }

    size_t total_expert_bytes = 0;
    for (int32_t i = 0; i < n_layers; ++i) {
        for (int32_t t = 0; t < layers[i].n_tensors; ++t) {
            total_expert_bytes += layers[i].tensors[t].expert_stride * (size_t) layers[i].tensors[t].n_experts;
        }
    }
    if (total_expert_bytes == 0) {
        return nullptr;
    }

    // Release any pre-existing OS page cache for mmap'd expert ranges BEFORE querying MemAvailable
    // or allocating RAM slabs, so Linux doesn't double-cache or spike PSI into systemd-oomd.
    {
        long ps = sysconf(_SC_PAGESIZE);
        const size_t pg = (ps > 0 && ((size_t) ps & ((size_t) ps - 1)) == 0) ? std::max<size_t>(kMinAlign, (size_t) ps) : kMinAlign;
        for (int32_t i = 0; i < n_layers; ++i) {
            for (int32_t t = 0; t < layers[i].n_tensors; ++t) {
                if (layers[i].tensors[t].data && layers[i].tensors[t].expert_stride > 0 && layers[i].tensors[t].n_experts > 0) {
                    const uintptr_t addr = (uintptr_t) layers[i].tensors[t].data;
                    const size_t len     = layers[i].tensors[t].expert_stride * (size_t) layers[i].tensors[t].n_experts;
                    const uintptr_t beg  = addr & ~(pg - 1);
                    const uintptr_t end  = align_up(addr + len, pg);
                    (void) madvise((void *) beg, end - beg, MADV_DONTNEED);
                }
            }
        }
    }

    const size_t mem_avail = query_mem_available_bytes();
    const size_t oom_headroom = 2304ull * 1024 * 1024;
    if (auto_mode != 0 && budget_bytes == 0) {
        if (mem_avail == 0 || (double) total_expert_bytes <= 0.85 * (double) mem_avail) {
            GGML_LOG_INFO("cpu_moe_cache: auto mode skipped (%.2f GiB experts fit in %.2f GiB MemAvailable)\n",
                total_expert_bytes / 1073741824.0, mem_avail / 1073741824.0);
            return nullptr;
        }
        budget_bytes = (mem_avail > oom_headroom + 512ull * 1024 * 1024) ? (mem_avail - oom_headroom) : (512ull * 1024 * 1024);
    } else if (mem_avail > oom_headroom + 512ull * 1024 * 1024 && budget_bytes > mem_avail - oom_headroom) {
        const size_t safe_cap = mem_avail - oom_headroom;
        GGML_LOG_WARN("cpu_moe_cache: clamping requested %.2f GiB budget to %.2f GiB (MemAvailable=%.2f GiB, keeping %.2f GiB OOM headroom)\n",
            budget_bytes / 1073741824.0, safe_cap / 1073741824.0, mem_avail / 1073741824.0, oom_headroom / 1073741824.0);
        budget_bytes = safe_cap;
    }

    // Clamp budget to total expert bytes (plus ~2% alignment padding)
    const size_t max_useful = total_expert_bytes + (total_expert_bytes / 32) + 64ull * 1024 * 1024;
    if (budget_bytes > max_useful) {
        budget_bytes = max_useful;
    }

    auto cache = std::make_unique<cpu_moe_cache_impl>();

    // Group layers with identical (n_tensors, n_experts, expert_stride[]) into pools
    for (int32_t i = 0; i < n_layers; ++i) {
        const auto & ld = layers[i];
        if (ld.n_tensors <= 0 || ld.n_tensors > GGML_CPU_MOE_MAX_TENSORS) {
            continue;
        }
        const int32_t ne = ld.tensors[0].n_experts;
        if (ne <= 0 || ne > GGML_CPU_MOE_MAX_ACTIVE) {
            continue;
        }

        pool_layer pl;
        pl.phys_layer  = ld.phys_layer;
        pl.loop_weight = ld.loop_weight >= 1.0f ? ld.loop_weight : 1.0f;
        pl.n_experts   = ne;

        bool ok = true;
        for (int32_t t = 0; t < ld.n_tensors; ++t) {
            if (ld.tensors[t].n_experts != ne || ld.tensors[t].expert_stride == 0 || !ld.tensors[t].file_path) {
                ok = false;
                break;
            }
            const int32_t fidx = cache->find_or_open_file(ld.tensors[t].file_path, ld.tensors[t].file_size);
            if (fidx < 0) {
                ok = false;
                break;
            }
            pl.tensors[t] = {
                ld.tensors[t].data,
                fidx,
                ld.tensors[t].file_offset,
                ld.tensors[t].expert_stride
            };
        }
        if (!ok) {
            continue;
        }

        cache_pool * target = nullptr;
        for (auto & p : cache->pools) {
            if (p->n_tensors == ld.n_tensors && p->n_experts == ne) {
                bool match = true;
                for (int32_t t = 0; t < ld.n_tensors; ++t) {
                    if (p->expert_stride[t] != ld.tensors[t].expert_stride) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    target = p.get();
                    break;
                }
            }
        }
        if (!target) {
            auto p = std::make_unique<cache_pool>();
            p->n_tensors = ld.n_tensors;
            p->n_experts = ne;
            p->align     = cache->files[pl.tensors[0].file_idx]->align;
            size_t off   = 0;
            for (int32_t t = 0; t < ld.n_tensors; ++t) {
                p->expert_stride[t] = ld.tensors[t].expert_stride;
                p->sub_offset[t]    = off;
                p->sub_cap[t]       = align_up(ld.tensors[t].expert_stride, p->align) + p->align;
                off                += p->sub_cap[t];
            }
            p->slot_stride = off;
            target = p.get();
            cache->pools.push_back(std::move(p));
        }
        target->layers.push_back(pl);
    }

    if (cache->pools.empty()) {
        return nullptr;
    }

    const size_t n_pools = cache->pools.size();
    std::vector<int32_t> pool_slots(n_pools, 0);
    std::vector<int32_t> pool_max(n_pools, 0);
    std::vector<size_t>  pool_loop_bytes(n_pools, 0);
    std::vector<size_t>  pool_outer_bytes(n_pools, 0);
    size_t rem_budget = budget_bytes;

    const int32_t min_floor = (budget_bytes >= 256ull * 1024 * 1024) ? 16 : 8;
    for (size_t ip = 0; ip < n_pools; ++ip) {
        const cache_pool & p = *cache->pools[ip];
        pool_max[ip] = (int32_t) p.layers.size() * p.n_experts;
        const int32_t floor_ns = std::min(pool_max[ip], min_floor);
        pool_slots[ip] = floor_ns;
        const size_t floor_bytes = (size_t) floor_ns * p.slot_stride;
        rem_budget = (rem_budget > floor_bytes) ? (rem_budget - floor_bytes) : 0;
        for (const auto & l : p.layers) {
            const size_t lb = (size_t) l.n_experts * p.slot_stride;
            if (l.loop_weight > 1.0f) {
                pool_loop_bytes[ip] += lb;
            } else {
                pool_outer_bytes[ip] += lb;
            }
        }
    }

    size_t total_loop_need = 0;
    for (size_t ip = 0; ip < n_pools; ++ip) {
        const cache_pool & p = *cache->pools[ip];
        const size_t cur_b = (size_t) pool_slots[ip] * p.slot_stride;
        total_loop_need += (pool_loop_bytes[ip] > cur_b) ? (pool_loop_bytes[ip] - cur_b) : 0;
    }
    if (rem_budget > 0 && total_loop_need > 0) {
        const size_t give_loop = std::min(rem_budget, total_loop_need);
        size_t spent = 0;
        for (size_t ip = 0; ip < n_pools; ++ip) {
            const cache_pool & p = *cache->pools[ip];
            const size_t cur_b = (size_t) pool_slots[ip] * p.slot_stride;
            const size_t need = (pool_loop_bytes[ip] > cur_b) ? (pool_loop_bytes[ip] - cur_b) : 0;
            if (need == 0) {
                continue;
            }
            const size_t share = (size_t) ((double) give_loop * ((double) need / (double) total_loop_need));
            int32_t add = (int32_t) (share / p.slot_stride);
            add = std::min(add, pool_max[ip] - pool_slots[ip]);
            pool_slots[ip] += add;
            spent += (size_t) add * p.slot_stride;
        }
        rem_budget = (rem_budget > spent) ? (rem_budget - spent) : 0;
    }

    size_t total_outer_bytes = 0;
    for (size_t ip = 0; ip < n_pools; ++ip) {
        total_outer_bytes += pool_outer_bytes[ip];
    }
    if (rem_budget > 0 && total_outer_bytes > 0) {
        for (size_t ip = 0; ip < n_pools; ++ip) {
            const cache_pool & p = *cache->pools[ip];
            if (pool_outer_bytes[ip] == 0) {
                continue;
            }
            const size_t share = (size_t) ((double) rem_budget * ((double) pool_outer_bytes[ip] / (double) total_outer_bytes));
            int32_t add = (int32_t) (share / p.slot_stride);
            add = std::min(add, pool_max[ip] - pool_slots[ip]);
            pool_slots[ip] += add;
        }
    }

    const char * thp_env = getenv("INKLING_MOE_THP");
    const bool use_thp = (thp_env != nullptr && thp_env[0] != '\0' && thp_env[0] != '0');
    size_t total_allocated = 0;
    for (size_t ip = 0; ip < n_pools; ++ip) {
        cache_pool & p = *cache->pools[ip];
        const int32_t max_slots = pool_max[ip];
        p.n_slots   = pool_slots[ip];
        p.slab_size = (size_t) p.n_slots * p.slot_stride;

        const size_t slab_align = use_thp ? std::max<size_t>(p.align, 2ull * 1024 * 1024) : p.align;
        void * raw = nullptr;
        if (posix_memalign(&raw, slab_align, p.slab_size) != 0 || raw == nullptr) {
            GGML_LOG_WARN("cpu_moe_cache: failed to allocate %.2f MiB slab for pool %zu\n",
                p.slab_size / 1048576.0, ip);
            return nullptr;
        }
        p.slab = (uint8_t *) raw;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (use_thp) {
            madvise(p.slab, p.slab_size, MADV_HUGEPAGE);
        }
#endif

        std::vector<float> boosts(p.layers.size());
        for (size_t il = 0; il < p.layers.size(); ++il) {
            boosts[il] = p.layers[il].loop_weight;
        }
        p.lru.init((int32_t) p.layers.size(), p.n_experts, p.n_slots, boosts);
        p.ready_mask.assign(p.n_slots, 0);
        p.inflight_mask.assign(p.n_slots, 0);
        p.pinned.assign(p.n_slots, 0);
        p.pending_miss.assign(p.n_slots, 0);
        p.pending_expert.assign(p.n_slots, -1);
        p.skew.assign((size_t) p.n_slots * GGML_CPU_MOE_MAX_TENSORS, 0);

#if defined(__linux__) && defined(GGML_USE_IO_URING)
        if (io_uring_queue_init(cache_pool::kRingDepth, &p.ring, 0) == 0) {
            p.use_uring = true;
        } else {
            p.use_uring = false;
            GGML_LOG_WARN("cpu_moe_cache: io_uring_queue_init failed (errno=%d), falling back to O_DIRECT pread\n", errno);
        }
#endif
        total_allocated += p.slab_size;

        int n_looped = 0;
        for (const auto & l : p.layers) {
            if (l.loop_weight > 1.0f) {
                n_looped++;
            }
        }
        GGML_LOG_INFO("cpu_moe_cache: pool %zu: %zu layers (%d looped), %d/%d expert slots (%.1f%%, %.2f MiB, %.2f MiB/slot, %s + %s)\n",
            ip, p.layers.size(), n_looped, p.n_slots, max_slots,
            100.0 * p.n_slots / max_slots, p.slab_size / 1048576.0, p.slot_stride / 1048576.0,
            p.use_uring ? "io_uring" : "pread",
            cache->files[p.layers[0].tensors[0].file_idx]->direct_io ? "O_DIRECT" : "buffered");
    }

    // Register all tensor data pointers in global lookup map
    {
        std::lock_guard<std::mutex> lk(g_reg_mutex);
        for (size_t ip = 0; ip < cache->pools.size(); ++ip) {
            const cache_pool & p = *cache->pools[ip];
            for (size_t il = 0; il < p.layers.size(); ++il) {
                for (int32_t t = 0; t < p.n_tensors; ++t) {
                    const void * ptr = p.layers[il].tensors[t].data;
                    g_bindings[ptr] = { cache.get(), (int32_t) ip, (int32_t) il, t };
                    cache->registered_ptrs.push_back(ptr);
                }
            }
        }
        g_active_caches.fetch_add(1, std::memory_order_release);
    }

        GGML_LOG_INFO("cpu_moe_cache: active, total RAM slab = %.2f GiB (MemAvailable was %.2f GiB, experts = %.2f GiB, thp=%d)\n",
            total_allocated / 1073741824.0, mem_avail / 1073741824.0, total_expert_bytes / 1073741824.0, use_thp ? 1 : 0);

    return cache.release();
#endif
}

void ggml_cpu_moe_cache_destroy(void * handle) {
    if (!handle) {
        return;
    }
    auto * cache = static_cast<cpu_moe_cache_impl *>(handle);

    {
        std::lock_guard<std::mutex> lk(g_reg_mutex);
        for (const void * ptr : cache->registered_ptrs) {
            auto it = g_bindings.find(ptr);
            if (it != g_bindings.end() && it->second.cache == cache) {
                g_bindings.erase(it);
            }
        }
        g_active_caches.fetch_sub(1, std::memory_order_release);
    }

    uint64_t hits = 0, misses = 0, lhits = 0, lmisses = 0, paired = 0, dbytes = 0, wait_ns = 0;
    uint64_t d_calls = 0, d_active = 0, d_hits = 0, d_misses = 0, d_lhits = 0, d_lmisses = 0, d_dbytes = 0, d_wait_ns = 0;
    for (auto & p : cache->pools) {
        std::lock_guard<std::mutex> lk(p->op_mutex);
        cache->drain_all(*p);
        hits      += p->stat_hits;
        misses    += p->stat_misses;
        lhits     += p->stat_loop_hits;
        lmisses   += p->stat_loop_misses;
        paired    += p->stat_paired_hits;
        dbytes    += p->stat_direct_bytes;
        wait_ns   += p->stat_io_wait_ns;
        d_calls   += p->stat_dec_calls;
        d_active  += p->stat_dec_active_exps;
        d_hits    += p->stat_dec_hits;
        d_misses  += p->stat_dec_misses;
        d_lhits   += p->stat_dec_loop_hits;
        d_lmisses += p->stat_dec_loop_misses;
        d_dbytes  += p->stat_dec_direct_bytes;
        d_wait_ns += p->stat_dec_io_wait_ns;
    }
    if (hits + misses > 0) {
        const double total_hr = 100.0 * (double) hits / (double) (hits + misses);
        const double loop_hr  = (lhits + lmisses > 0) ? (100.0 * (double) lhits / (double) (lhits + lmisses)) : 0.0;
        const double wait_s   = (double) wait_ns * 1e-9;
        GGML_LOG_INFO("cpu_moe_cache stats: hits=%llu misses=%llu (hit_rate=%.1f%%, looped_core=%.1f%%, paired_down_hits=%llu), O_DIRECT=%.2f GB, wait=%.2fs (eff=%.2f GB/s)\n",
            (unsigned long long) hits, (unsigned long long) misses, total_hr, loop_hr,
            (unsigned long long) paired, dbytes / 1e9, wait_s,
            wait_s > 1e-6 ? (dbytes / 1e9 / wait_s) : 0.0);
    }
    if (d_hits + d_misses > 0) {
        const double dec_hr   = 100.0 * (double) d_hits / (double) (d_hits + d_misses);
        const double dec_lhr  = (d_lhits + d_lmisses > 0) ? (100.0 * (double) d_lhits / (double) (d_lhits + d_lmisses)) : 0.0;
        const double dec_ws   = (double) d_wait_ns * 1e-9;
        const double avg_exps = d_calls > 0 ? (double) d_active / (double) d_calls : 0.0;
        GGML_LOG_INFO("cpu_moe_cache decode: calls=%llu avg_exps=%.1f hits=%llu misses=%llu (hit_rate=%.1f%%, looped_core=%.1f%% [%llu misses]), O_DIRECT=%.2f GB, wait=%.2fs (eff=%.2f GB/s)\n",
            (unsigned long long) d_calls, avg_exps, (unsigned long long) d_hits, (unsigned long long) d_misses,
            dec_hr, dec_lhr, (unsigned long long) d_lmisses, d_dbytes / 1e9, dec_ws,
            dec_ws > 1e-6 ? (d_dbytes / 1e9 / dec_ws) : 0.0);
        for (size_t ip = 0; ip < cache->pools.size(); ++ip) {
            const auto & p = *cache->pools[ip];
            if (p.stat_dec_hits + p.stat_dec_misses == 0) {
                continue;
            }
            const double phr = 100.0 * (double) p.stat_dec_hits / (double) (p.stat_dec_hits + p.stat_dec_misses);
            const double pws = (double) p.stat_dec_io_wait_ns * 1e-9;
            GGML_LOG_INFO("cpu_moe_cache decode pool %zu: hits=%llu misses=%llu (hit_rate=%.1f%%), O_DIRECT=%.2f GB, wait=%.2fs (eff=%.2f GB/s)\n",
                ip, (unsigned long long) p.stat_dec_hits, (unsigned long long) p.stat_dec_misses, phr,
                p.stat_dec_direct_bytes / 1e9, pws,
                pws > 1e-6 ? (p.stat_dec_direct_bytes / 1e9 / pws) : 0.0);
        }
#if defined(__linux__)
        if (FILE * f = fopen("/proc/self/status", "r")) {
            char line[256];
            unsigned long long thp_kb = 0, rss_kb = 0;
            while (fgets(line, sizeof(line), f)) {
                unsigned long long v = 0;
                if (sscanf(line, "AnonHugePages: %llu kB", &v) == 1) {
                    thp_kb = v;
                } else if (sscanf(line, "VmRSS: %llu kB", &v) == 1) {
                    rss_kb = v;
                }
            }
            fclose(f);
            GGML_LOG_INFO("cpu_moe_cache mem: VmRSS=%.2f GiB AnonHugePages=%.2f GiB\n",
                rss_kb / 1048576.0, thp_kb / 1048576.0);
        }
#endif
    }
    inkling_prof_dump();

    delete cache;
}

ggml_cpu_moe_plan * ggml_cpu_moe_cache_begin(
        const void *    src0_data,
        const int64_t * matrix_row_counts,
        int32_t         n_experts) {
    tensor_binding b;
    if (!lookup_binding(src0_data, b)) {
        return nullptr;
    }
    cpu_moe_cache_impl & cache = *b.cache;
    cache_pool & pool = *cache.pools[b.pool_id];

    pool.op_mutex.lock();

    int32_t active[GGML_CPU_MOE_MAX_ACTIVE];
    int32_t n_active = 0;
    int64_t total_rows = 0;
    for (int32_t e = 0; e < n_experts && e < GGML_CPU_MOE_MAX_ACTIVE; ++e) {
        if (matrix_row_counts[e] > 0) {
            active[n_active++] = e;
            total_rows += matrix_row_counts[e];
        }
    }
    if (n_active == 0 || n_active > pool.n_slots) {
        pool.active_valid = false;
        pool.op_mutex.unlock();
        return nullptr;
    }

    const bool is_decode = (total_rows <= 64);
    pool.active_is_decode = is_decode;
    if (is_decode && b.tensor_idx == 0) {
        pool.stat_dec_calls++;
        pool.stat_dec_active_exps += (uint64_t) n_active;
    }

    // Reap any paired prefetches that already finished during preceding ops
    cache.drain_completed_nonblock(pool);

    const int32_t l_idx = b.layer_idx;
    const int32_t t_idx = b.tensor_idx;
    const bool    is_looped = pool.layers[l_idx].loop_weight > 1.0f;

    ggml_cpu_moe_plan & plan = pool.active_plan;
    plan.cache      = &cache;
    plan.pool_id    = b.pool_id;
    plan.layer_idx  = l_idx;
    plan.tensor_idx = t_idx;
    plan.n_hits     = 0;
    plan.n_misses   = 0;

    pool.pinned_slots_list.clear();

    for (int32_t i = 0; i < n_active; ++i) {
        const int32_t e   = active[i];
        const int32_t key = pool.lru.make_key(l_idx, e);
        if (t_idx == 0) {
            pool.lru.touch(l_idx, e, (float) matrix_row_counts[e]);
        }
        const int32_t s = pool.lru.slot_of[key];
        if (s >= 0) {
            if (!pool.pinned[s]) {
                pool.pinned[s] = 1;
                pool.pinned_slots_list.push_back(s);
            }
        }
    }

    // Pass 2: partition hits vs misses; queue current tensor_idx reads FIRST (lowest latency),
    // then pipeline paired sibling tensors (e.g. ffn_down_exps) in the same io_uring submission!
    int queued_sqes = 0;
    struct paired_job { int32_t e; int32_t s; };
    paired_job paired_jobs[GGML_CPU_MOE_MAX_ACTIVE];
    int32_t n_paired_jobs = 0;

    for (int32_t i = 0; i < n_active; ++i) {
        const int32_t e   = active[i];
        const int32_t key = pool.lru.make_key(l_idx, e);
        int32_t s         = pool.lru.slot_of[key];

        if (s >= 0) {
            if (pool.ready_mask[s] & (1u << t_idx)) {
                plan.hits[plan.n_hits++] = { e, pool.slot_data(s, t_idx) };
                pool.stat_hits++;
                if (is_looped) { pool.stat_loop_hits++; }
                if (t_idx > 0) { pool.stat_paired_hits++; }
                if (is_decode) {
                    pool.stat_dec_hits++;
                    if (is_looped) { pool.stat_dec_loop_hits++; }
                }
            } else {
                if (!(pool.inflight_mask[s] & (1u << t_idx))) {
                    cache.queue_read(pool, l_idx, e, s, t_idx, queued_sqes);
                }
                pool.pending_miss[s]   = 1;
                pool.pending_expert[s] = e;
                plan.n_misses++;
                if (t_idx == 0) {
                    pool.stat_misses++;
                    if (is_looped) { pool.stat_loop_misses++; }
                    if (is_decode) {
                        pool.stat_dec_misses++;
                        if (is_looped) { pool.stat_dec_loop_misses++; }
                    }
                } else {
                    pool.stat_paired_hits++;
                }
            }
        } else {
            // Cache miss: choose ClassLRU victim (drain an in-flight read if all unpinned slots are busy)
            s = pool.lru.pick_victim(pool.pinned, pool.inflight_mask);
            while (s < 0 && pool.n_inflight_reqs > 0) {
#if defined(__linux__) && defined(GGML_USE_IO_URING)
                if (pool.use_uring && queued_sqes > 0) {
                    io_uring_submit(&pool.ring);
                    queued_sqes = 0;
                }
#endif
                int32_t ds, dt;
                if (!cache.wait_one_cqe(pool, ds, dt)) {
                    break;
                }
                s = pool.lru.pick_victim(pool.pinned, pool.inflight_mask);
            }
            GGML_ASSERT(s >= 0);

            // Evict previous occupant
            const int32_t old_key = pool.lru.key_of[s];
            if (old_key >= 0) {
                pool.lru.slot_of[old_key] = -1;
            }
            pool.lru.key_of[s]    = key;
            pool.lru.slot_of[key] = s;
            pool.lru.move_mru(s, ram_class_lru::class_of_crf(pool.lru.crf[key]));

            pool.ready_mask[s]    = 0;
            pool.inflight_mask[s] = 0;
            pool.pinned[s]        = 1;
            pool.pinned_slots_list.push_back(s);

            // Queue current tensor read immediately; defer paired sibling tensors until after all current reads
            cache.queue_read(pool, l_idx, e, s, t_idx, queued_sqes);
            if (pool.n_tensors > 1) {
                paired_jobs[n_paired_jobs++] = { e, s };
            }

            pool.pending_miss[s]   = 1;
            pool.pending_expert[s] = e;
            plan.n_misses++;
            pool.stat_misses++;
            if (is_looped) { pool.stat_loop_misses++; }
            if (is_decode) {
                pool.stat_dec_misses++;
                if (is_looped) { pool.stat_dec_loop_misses++; }
            }
        }
    }

    for (int32_t j = 0; j < n_paired_jobs; ++j) {
        for (int32_t pt = 0; pt < pool.n_tensors; ++pt) {
            if (pt != t_idx) {
                cache.queue_read(pool, l_idx, paired_jobs[j].e, paired_jobs[j].s, pt, queued_sqes);
            }
        }
    }

#if defined(__linux__) && defined(GGML_USE_IO_URING)
    if (pool.use_uring && queued_sqes > 0) {
        io_uring_submit(&pool.ring);
    }
#endif

    if (t_idx == 0) {
        pool.lru.clock[l_idx]++;
    }

    pool.n_ready.store(0, std::memory_order_relaxed);
    pool.active_valid = true;
    return &pool.active_plan;
}

ggml_cpu_moe_plan * ggml_cpu_moe_cache_get_plan(const void * src0_data) {
    tensor_binding b;
    if (!lookup_binding(src0_data, b)) {
        return nullptr;
    }
    cache_pool & pool = *b.cache->pools[b.pool_id];
    return pool.active_valid ? &pool.active_plan : nullptr;
}

ggml_cpu_moe_exec_item ggml_cpu_moe_cache_acquire_miss(
        ggml_cpu_moe_plan * plan,
        int32_t             miss_idx,
        int                 ith) {
    auto * cache = static_cast<cpu_moe_cache_impl *>(plan->cache);
    cache_pool & pool = *cache->pools[plan->pool_id];

    if (ith == 0) {
        // Reap CQEs until one belonging to plan->tensor_idx's pending misses completes
        ggml_cpu_moe_exec_item item = { -1, nullptr };
        // First check if a pending miss was already marked ready by an earlier CQE drain
        for (int32_t s : pool.pinned_slots_list) {
            if (pool.pending_miss[s] && (pool.ready_mask[s] & (1u << plan->tensor_idx))) {
                pool.pending_miss[s] = 0;
                item = { pool.pending_expert[s], pool.slot_data(s, plan->tensor_idx) };
                break;
            }
        }
        while (item.expert_id < 0) {
            int32_t ds = -1, dt = -1;
            const bool ok = cache->wait_one_cqe(pool, ds, dt);
            GGML_ASSERT(ok);
            if (dt == plan->tensor_idx && ds >= 0 && pool.pending_miss[ds]) {
                pool.pending_miss[ds] = 0;
                item = { pool.pending_expert[ds], pool.slot_data(ds, plan->tensor_idx) };
            }
        }
        plan->ready[miss_idx] = item;
        {
            std::lock_guard<std::mutex> lk(pool.cv_mutex);
            pool.n_ready.store(miss_idx + 1, std::memory_order_release);
        }
        pool.cv_ready.notify_all();
        return item;
    }

    // Worker threads: lock-free fast path if I/O already finished during Phase A hits;
    // otherwise futex-sleep at 0% CPU so Linux dm-crypt gets full Tiger Lake turbo!
    if (pool.n_ready.load(std::memory_order_acquire) <= miss_idx) {
        std::unique_lock<std::mutex> lk(pool.cv_mutex);
        pool.cv_ready.wait(lk, [&] {
            return pool.n_ready.load(std::memory_order_acquire) > miss_idx;
        });
    }
    return plan->ready[miss_idx];
}

void ggml_cpu_moe_cache_end(ggml_cpu_moe_plan * plan) {
    auto * cache = static_cast<cpu_moe_cache_impl *>(plan->cache);
    cache_pool & pool = *cache->pools[plan->pool_id];

    for (int32_t s : pool.pinned_slots_list) {
        pool.pinned[s]       = 0;
        pool.pending_miss[s] = 0;
    }
    pool.pinned_slots_list.clear();
    pool.active_valid = false;
    pool.op_mutex.unlock();
}

} // extern "C"
