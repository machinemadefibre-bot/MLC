#ifndef MLC_NATIVE_DEVICE_H
#define MLC_NATIVE_DEVICE_H

#include "internal.h"
#include <stdlib.h>

typedef struct mlc_device mlc_device;
typedef struct {
    size_t (*count)(void);
    int (*query)(size_t index, mlc_device_info *info);
    int (*open)(mlc_device *d);
    void (*close)(mlc_device *d);
    int (*product)(mlc_device *d, mlc_workspace *w, size_t id, mlc_node n, int reverse);
} mlc_device_driver;

struct mlc_device {
    const mlc_device_driver *driver;
    void *state;
    mlc_device_info info;
    mlc_device_stats stats;
    char error[512];
};

extern const mlc_device_driver mlc_opencl_driver;
extern const mlc_device_driver mlc_npu_driver;
static inline void mlc_device_destroy(mlc_device *d) {
    if (d) {
        d->driver->close(d);
        free(d);
    }
}
int mlc_device_fail(mlc_device *d, int code, const char *operation);
size_t mlc_product_offset(const mlc_view *view, const mlc_view *output, size_t batch);
#ifdef MLC_TORCH_GRAPH_VALUES
void mlc_round_matrix(mlc_dtype type, const float *src, float *dst, size_t count);
#endif

#endif
