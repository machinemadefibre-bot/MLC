#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "mlc_native.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <windows.h>
#include <wchar.h>
#else
#include <unistd.h>
#endif

/* A safetensors file. Node IDs survive the round trip, including shared
 * inputs and parameters. Disk rows never depend on struct padding or ABI. */
#define GRAPH "mlc.graph.v1"
#define PARAM "mlc.param.%zu"
_Static_assert(sizeof(float) == 4, "F32 requires four-byte floats");

static int write_le(FILE *file, const void *data, size_t width, size_t count) {
#if !defined(_WIN32) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
    const uint16_t one = 1;
    if (!*(const unsigned char *)&one) {
        const unsigned char *p = data;
        unsigned char buf[4096];
        while (count) {
            size_t n = count < sizeof buf / width ? count : sizeof buf / width;
            for (size_t i = 0; i < n * width; ++i) buf[i] = p[i ^ (width - 1)];
            if (fwrite(buf, width, n, file) != n) return MLC_SHORT;
            p += n * width;
            count -= n;
        }
        return MLC_OK;
    }
#endif
    return fwrite(data, width, count, file) == count ? MLC_OK : MLC_SHORT;
}

static int write_model(FILE *file, const mlc_native *model) {
    size_t count;
    const mlc_node *nodes = mlc_native_nodes(model, &count);
    if (count > SIZE_MAX / 32) return MLC_OVERFLOW;
    size_t offset = count * 32;
    /* Reserve the prefix. Stream the header and payload without a second
     * model-sized allocation, then fill in the little-endian length. */
    if (fprintf(file, "        {\"" GRAPH "\":{\"dtype\":\"U64\","
                "\"shape\":[%zu,4],\"data_offsets\":[0,%zu]}", count, offset) < 0)
        return MLC_SHORT;
    for (size_t i = 0; i < count; ++i) {
        if (nodes[i].op != MLC_PARAMETER) continue;
        const mlc_view *v = mlc_native_tensor(model, i);
        if (v->count > (SIZE_MAX - offset) / 4) return MLC_OVERFLOW;
        size_t end = offset + 4 * v->count;
        if (fprintf(file, ",\"" PARAM "\":{\"dtype\":\"F32\","
                    "\"shape\":[%zu,%zu,%zu],\"data_offsets\":[%zu,%zu]}",
                    i, v->shape[0], v->shape[1], v->shape[2], offset, end) < 0)
            return MLC_SHORT;
        offset = end;
    }
#ifdef _WIN32
    int64_t pos = _ftelli64(file);
#else
    int64_t pos = ftell(file);
#endif
    if (pos < 0) return MLC_SHORT;
    size_t tail = 8 - (size_t)(pos % 8);
    uint64_t header = (uint64_t)pos + tail - 8;
    if (fwrite("}       ", 1, tail, file) != tail) return MLC_SHORT;
    for (size_t i = 0; i < count; ++i) {
        const mlc_node *n = &nodes[i];
        uint64_t row[] = {n->op, n->a, n->b, n->c};
        if (write_le(file, row, 8, 4)) return MLC_SHORT;
    }
    for (size_t i = 0; i < count; ++i) {
        if (nodes[i].op != MLC_PARAMETER) continue;
        const mlc_view *v = mlc_native_tensor(model, i);
        if (write_le(file, v->data, 4, v->count)) return MLC_SHORT;
    }
    if (fseek(file, 0, SEEK_SET)) return MLC_SHORT;
    return write_le(file, &header, 8, 1);
}

static int finish(FILE *file, const mlc_native *model) {
    int rc = write_model(file, model);
    int failed = ferror(file);
    if (fclose(file) || failed) return MLC_SHORT;
    return rc;
}

int mlc_native_save(const mlc_native *model, const char *path) {
    if (!model || !path || !*path) return MLC_INVALID;
    int rc = MLC_SHORT;
    /* Create exclusively next to the destination. Only a completely
     * written and closed file can replace the previous model. */
#ifdef _WIN32
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (!n || (size_t)n > (SIZE_MAX / sizeof(wchar_t) - 32) / 2) return MLC_INVALID;
    wchar_t *dest = malloc((2 * (size_t)n + 32) * sizeof *dest);
    if (!dest) return MLC_SHORT;
    wchar_t *temp = dest + n;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, dest, n)) {
        memcpy(temp, dest, (size_t)n * sizeof *dest);
        LARGE_INTEGER ticks;
        QueryPerformanceCounter(&ticks);
        swprintf(temp + n - 1, 32, L".%08lx.%016llx.tmp",
                 GetCurrentProcessId(), (unsigned long long)ticks.QuadPart);
        FILE *file = _wfopen(temp, L"wbx");
        if (file) {
            rc = finish(file, model);
            if (!rc && !MoveFileExW(temp, dest, MOVEFILE_REPLACE_EXISTING)) rc = MLC_SHORT;
            if (rc) DeleteFileW(temp);
        }
    }
    free(dest);
#else
    size_t n = strlen(path);
    if (n > SIZE_MAX - sizeof ".XXXXXX") return MLC_OVERFLOW;
    char *temp = malloc(n + sizeof ".XXXXXX");
    if (!temp) return MLC_SHORT;
    memcpy(temp, path, n);
    memcpy(temp + n, ".XXXXXX", sizeof ".XXXXXX");
    int fd = mkstemp(temp);
    if (fd >= 0) {
        FILE *file = fdopen(fd, "wb");
        if (file) rc = finish(file, model);
        else close(fd);
        if (!rc && rename(temp, path)) rc = MLC_SHORT;
        if (rc) unlink(temp);
    }
    free(temp);
#endif
    return rc;
}

static const mlc_weight *parameter(const mlc_weights *weights, size_t id) {
    char name[sizeof "mlc.param." + 3 * sizeof(size_t)];
    snprintf(name, sizeof name, PARAM, id);
    return mlc_weights_find(weights, name);
}

static int decode(const mlc_weights *weights, const uint64_t *rows,
                  mlc_node *nodes, size_t count, mlc_native **out) {
    size_t tensors = 1;
    /* Check the actual stored parameters before allocating based on shapes
     * from the graph. Graph semantics are validated by the same constructor
     * used for native definitions. */
    for (size_t i = 0; i < count; ++i) {
        const uint64_t *r = rows + 4 * i;
#if SIZE_MAX < UINT64_MAX
        if ((r[0] | r[1] | r[2] | r[3]) > SIZE_MAX) return MLC_OVERFLOW;
#endif
        nodes[i] = (mlc_node){(size_t)r[0], (size_t)r[1], (size_t)r[2], (size_t)r[3]};
        if (nodes[i].op != MLC_PARAMETER) continue;
        ++tensors;
        const mlc_weight *w = parameter(weights, i);
        if (!w || w->dtype != MLC_F32 || w->rank != 3 ||
            w->shape[0] != r[1] || w->shape[1] != r[2] || w->shape[2] != r[3])
            return MLC_INVALID;
    }
    if (tensors != mlc_weights_count(weights)) return MLC_INVALID;
    int rc = mlc_native_create(nodes, count, out);
    if (rc) return rc;
    for (size_t i = 0; i < count; ++i) {
        if (nodes[i].op != MLC_PARAMETER) continue;
        const mlc_view *v = mlc_native_tensor(*out, i);
        rc = mlc_weight_copy(parameter(weights, i), v->data, v->count * sizeof(float));
        if (rc) {
            mlc_native_free(*out);
            *out = NULL;
            return rc;
        }
    }
    return MLC_OK;
}

static int read_model(const mlc_weights *weights, mlc_native **out) {
    const mlc_weight *g = mlc_weights_find(weights, GRAPH);
    if (!g || g->dtype != MLC_U64 || g->rank != 2 || g->shape[1] != 4 ||
        !g->shape[0]) return MLC_INVALID;
    size_t count = g->shape[0];
    /* mlc_weights_load already checked the product count * 4 * sizeof(U64). */
    uint64_t *rows = malloc(g->count * sizeof *rows);
    mlc_node *nodes = calloc(count, sizeof *nodes);
    int rc = MLC_SHORT;
    if (rows && nodes) {
        rc = mlc_weight_copy(g, rows, g->count * sizeof *rows);
        if (!rc) rc = decode(weights, rows, nodes, count, out);
    }
    free(nodes);
    free(rows);
    return rc;
}

int mlc_native_load(const char *path, mlc_native **out) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    mlc_weights *weights;
    int rc = mlc_weights_load(path, &weights);
    if (rc) return rc;
    rc = read_model(weights, out);
    mlc_weights_close(weights);
    return rc;
}
