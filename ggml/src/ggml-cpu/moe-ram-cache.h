#pragma once

#include "ggml-cpu.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_CPU_MOE_MAX_ACTIVE  512

typedef struct ggml_cpu_moe_exec_item {
    int32_t      expert_id;
    const char * data_ptr;
} ggml_cpu_moe_exec_item;

typedef struct ggml_cpu_moe_plan {
    void *                 cache;
    int32_t                pool_id;
    int32_t                layer_idx;
    int32_t                tensor_idx;
    int32_t                n_hits;
    int32_t                n_misses;
    ggml_cpu_moe_exec_item hits[GGML_CPU_MOE_MAX_ACTIVE];
    ggml_cpu_moe_exec_item ready[GGML_CPU_MOE_MAX_ACTIVE];
} ggml_cpu_moe_plan;

// Create a RAM-tier ClassLRU + io_uring O_DIRECT expert cache for CPU-resident mmap MoE tensors.
// budget_bytes == 0 && auto_mode == 0 disables caching and returns NULL.
// auto_mode != 0 automatically sizes to (MemAvailable - 2560 MiB) when host experts exceed 85% of MemAvailable.
void * ggml_cpu_moe_cache_create(
    const ggml_cpu_moe_layer_desc * layers,
    int32_t                         n_layers,
    size_t                          budget_bytes,
    int32_t                         auto_mode);

void ggml_cpu_moe_cache_destroy(void * handle);

// Fast lock-free check used on the hot path of ggml_compute_forward_mul_mat_id.
bool ggml_cpu_moe_cache_active(void);

// Called by thread 0 BEFORE barrier 1 in ggml_compute_forward_mul_mat_id.
// Returns non-NULL plan pointer if src0_data is managed by a CPU MoE RAM cache.
ggml_cpu_moe_plan * ggml_cpu_moe_cache_begin(
    const void *    src0_data,
    const int64_t * matrix_row_counts,
    int32_t         n_experts);

// Called by ALL threads AFTER barrier 1 to fetch the active plan for src0_data (or NULL).
ggml_cpu_moe_plan * ggml_cpu_moe_cache_get_plan(const void * src0_data);

// Called by ALL threads for miss_idx in [0, plan->n_misses).
// Thread 0 reaps the next completed io_uring/pread read for plan->tensor_idx and wakes worker threads.
// Worker threads sleep via futex (0% CPU) only if I/O is still in flight, keeping dm-crypt cores cool.
ggml_cpu_moe_exec_item ggml_cpu_moe_cache_acquire_miss(
    ggml_cpu_moe_plan * plan,
    int32_t             miss_idx,
    int                 ith);

// Called by thread 0 AFTER the final barrier to unpin active slots and release the pool lock.
void ggml_cpu_moe_cache_end(ggml_cpu_moe_plan * plan);

#ifdef __cplusplus
}
#endif
