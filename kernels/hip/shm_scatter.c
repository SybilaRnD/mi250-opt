/* Wave 16 GIL-free scatter copy helper for ROCm pinned bounce -> /dev/shm KV offload. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

void shm_scatter_copy(
    const uint64_t *src_ptrs,
    const uint64_t *dst_ptrs,
    const uint64_t *sizes,
    int64_t num_ops
) {
    for (int64_t i = 0; i < num_ops; ++i) {
        size_t sz = (size_t)sizes[i];
        if (sz > 0) {
            memcpy((void *)(uintptr_t)dst_ptrs[i],
                   (const void *)(uintptr_t)src_ptrs[i],
                   sz);
        }
    }
}
