#include "device.h"
#include <stdio.h>
#include <string.h>

static const mlc_device_driver *driver(unsigned backend) {
#ifdef MLC_ENABLE_OPENCL
    if (backend == MLC_OPENCL) return &mlc_opencl_driver;
#endif
#ifdef MLC_ENABLE_NPU
    if (backend == MLC_NPU) return &mlc_npu_driver;
#endif
    (void)backend;
    return NULL;
}

size_t mlc_device_count(unsigned backend) {
    if (backend == MLC_CPU) return 1;
    const mlc_device_driver *api = driver(backend);
    return api ? api->count() : 0;
}

int mlc_device_query(unsigned backend, size_t index, mlc_device_info *info) {
    if (!info) return MLC_INVALID;
    *info = (mlc_device_info){.backend = backend, .index = index};
    if (backend == MLC_CPU && !index) {
        memcpy(info->name, "CPU", sizeof "CPU");
        return MLC_OK;
    }
    const mlc_device_driver *api = driver(backend);
    return api ? api->query(index, info) : MLC_INVALID;
}

int mlc_device_fail(mlc_device *d, int code, const char *operation) {
    snprintf(d->error, sizeof d->error, "%s (%d)", operation, code);
    return MLC_DEVICE_ERROR;
}

int mlc_workspace_set_device(mlc_workspace *w, unsigned backend, size_t index) {
    if (!w) return MLC_INVALID;
    w->device_error[0] = 0;
    mlc_device *old = w->device, *next = NULL;
    if (old && old->info.backend == backend && old->info.index == index) return MLC_OK;
    if (backend == MLC_CPU && !index) {
        if (!old) return MLC_OK;
    } else {
        mlc_device_info info;
        int rc = mlc_device_query(backend, index, &info);
        if (rc) {
            snprintf(w->device_error, sizeof w->device_error,
                     "Device %u index %zu unavailable", backend, index);
            return rc;
        }
        next = calloc(1, sizeof *next);
        if (!next) return MLC_SHORT;
        next->driver = driver(backend);
        next->info = info;
        rc = next->driver->open(next);
        if (rc) {
            memcpy(w->device_error, next->error, sizeof w->device_error);
            mlc_device_destroy(next);
            return rc;
        }
    }
    mlc_device_destroy(old);
    w->device = next;
    w->phase = EMPTY;
    return MLC_OK;
}

int mlc_workspace_device(const mlc_workspace *w, mlc_device_info *info, mlc_device_stats *stats) {
    if (!w) return MLC_INVALID;
    const mlc_device *d = w->device;
    if (stats) *stats = d ? d->stats : (mlc_device_stats){0};
    if (info) {
        if (!d) return mlc_device_query(MLC_CPU, 0, info);
        *info = d->info;
    }
    return MLC_OK;
}

const char *mlc_workspace_device_error(const mlc_workspace *w) {
    return w ? w->device_error : NULL;
}
