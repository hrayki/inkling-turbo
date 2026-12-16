#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

GGML_API bool     inkling_prof_enabled(void);
GGML_API uint64_t inkling_prof_now_ns(void);
GGML_API void     inkling_prof_set_phase(bool is_target, bool is_decode);
GGML_API void     inkling_prof_record_cpu_node(const struct ggml_tensor * node, uint64_t dt_ns);
GGML_API void     inkling_prof_dump(void);

#ifdef __cplusplus
}
#endif
