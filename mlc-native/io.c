#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "internal.h"
#include <limits.h>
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
#define ATTRS "mlc.attrs.v1"
#define PARAM "mlc.param.%zu"
#define OPTIMIZER "mlc.adamw.v1"
#define CONFIG "mlc.adamw.config"
#define EXECUTION "mlc.execution.v1"
#define MOMENTS "mlc.adamw.moments"
_Static_assert(sizeof(float) == 4, "F32 requires four-byte floats");
_Static_assert(sizeof(double) == 8, "F64 requires eight-byte doubles");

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

static int write_size(FILE *file, size_t value) {
    uint64_t word = value;
    return write_le(file, &word, 8, 1);
}

static int write_model(FILE *file, const mlc_native *model, const mlc_workspace *work) {
    size_t count;
    const mlc_node *nodes = mlc_native_nodes(model, &count);
    if (count > SIZE_MAX / 32) return MLC_OVERFLOW;
    size_t offset = count * 32;
    /* Reserve the prefix. Stream the header and payload without a second
     * model-sized allocation, then fill in the little-endian length. */
    if (fprintf(file, "        {\"" GRAPH "\":{\"dtype\":\"U64\","
                "\"shape\":[%zu,4],\"data_offsets\":[0,%zu]}", count, offset) < 0)
        return MLC_SHORT;
    if (model->attr_words) {
        size_t words = count + model->attr_words;
        if (words > (SIZE_MAX-offset)/8) return MLC_OVERFLOW;
        if (fprintf(file, ",\"" ATTRS "\":{\"dtype\":\"U64\","
                    "\"shape\":[%zu],\"data_offsets\":[%zu,%zu]}",
                    words,offset,offset+8*words) < 0) return MLC_SHORT;
        offset += 8*words;
    }
    for (size_t i = 0; i < count; ++i) {
        if (nodes[i].op != MLC_PARAMETER && nodes[i].op != MLC_CONSTANT &&
            nodes[i].op != MLC_INDEX_CONSTANT) continue;
        const mlc_view *v = mlc_native_tensor(model, i);
        size_t bytes = v->indices ? 8 : 4;
        if (v->count > (SIZE_MAX - offset) / bytes) return MLC_OVERFLOW;
        size_t end = offset + bytes * v->count;
        if (fprintf(file, ",\"" PARAM "\":{\"dtype\":\"%s\",\"shape\":[",i,
                    v->indices ? "I64" : "F32") < 0)
            return MLC_SHORT;
        for (size_t j = 0; j < v->rank; ++j)
            if (fprintf(file,"%s%zu",j ? "," : "",v->dims[j]) < 0) return MLC_SHORT;
        if (fprintf(file,"],\"data_offsets\":[%zu,%zu]}",offset,end) < 0) return MLC_SHORT;
        offset = end;
    }
    int execution = work && (work->mode != MLC_AS_EXPORTED || work->seed || work->frame);
    if (execution) {
        if (offset > SIZE_MAX - 24) return MLC_OVERFLOW;
        if (fprintf(file,",\"" EXECUTION "\":{\"dtype\":\"U64\",\"shape\":[3],"
                    "\"data_offsets\":[%zu,%zu]}",offset,offset+24) < 0) return MLC_SHORT;
        offset += 24;
    }
    if (work) {
        /* Keep F32 checkpoints byte-compatible. Mixed execution adds one
         * U64 precision field after the original four metadata values. */
        size_t fields = model->symbols > 1 ? 4 + model->symbols :
                        work->precision == MLC_F32 ? 4 : 5;
        if (fields > (SIZE_MAX-40)/8) return MLC_OVERFLOW;
        size_t header_bytes = fields * 8 + 40;
        if (offset > SIZE_MAX - header_bytes ||
            work->parameters > (SIZE_MAX - offset - header_bytes) / 8)
            return MLC_OVERFLOW;
        size_t cfg = offset + fields * 8, moments = cfg + 40;
        if (fprintf(file,
            ",\"" OPTIMIZER "\":{\"dtype\":\"U64\",\"shape\":[%zu],\"data_offsets\":[%zu,%zu]}"
            ",\"" CONFIG "\":{\"dtype\":\"F64\",\"shape\":[5],\"data_offsets\":[%zu,%zu]}"
            ",\"" MOMENTS "\":{\"dtype\":\"F32\",\"shape\":[2,%zu],\"data_offsets\":[%zu,%zu]}",
            fields, offset, cfg, cfg, moments, work->parameters, moments,
            moments + 8 * work->parameters) < 0) return MLC_SHORT;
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
    if (model->attr_words) {
        for (size_t i = 0; i < count; ++i) {
            mlc_attr a = model->attrs[i];
            if (write_size(file,a.count)) return MLC_SHORT;
            for (size_t j = 0; j < a.count; ++j)
                if (write_size(file,a.values[j])) return MLC_SHORT;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (nodes[i].op != MLC_PARAMETER && nodes[i].op != MLC_CONSTANT &&
            nodes[i].op != MLC_INDEX_CONSTANT) continue;
        const mlc_view *v = mlc_native_tensor(model, i);
        if (v->indices ? write_le(file,v->indices,8,v->count)
                       : write_le(file,v->data,4,v->count)) return MLC_SHORT;
    }
    if (execution) {
        uint64_t state[] = {work->mode,work->seed,work->frame};
        if (write_le(file,state,8,3)) return MLC_SHORT;
    }
    if (work) {
        mlc_adamw_config c = work->config;
        uint64_t meta[] = {work->output, work->batch, work->steps, c.flags, work->precision};
        double config[] = {c.lr, c.beta1, c.beta2, c.epsilon, c.decay};
        if (write_le(file, meta, 8, work->precision == MLC_F32 && model->symbols < 2 ? 4 : 5))
            return MLC_SHORT;
        for (size_t i = 1; i < model->symbols; ++i)
            if (write_size(file,work->dims[i])) return MLC_SHORT;
        if (write_le(file, config, 8, 5) ||
            write_le(file, work->first, 4, 2 * work->parameters)) return MLC_SHORT;
    }
    if (fseek(file, 0, SEEK_SET)) return MLC_SHORT;
    return write_le(file, &header, 8, 1);
}

static int finish(FILE *file, const mlc_native *model, const mlc_workspace *work) {
    int rc = write_model(file, model, work);
    int failed = ferror(file);
    if (fclose(file) || failed) return MLC_SHORT;
    return rc;
}

static int save(const mlc_native *model, const mlc_workspace *work, const char *path) {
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
            rc = finish(file, model, work);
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
        if (file) rc = finish(file, model, work);
        else close(fd);
        if (!rc && rename(temp, path)) rc = MLC_SHORT;
        if (rc) unlink(temp);
    }
    free(temp);
#endif
    return rc;
}

int mlc_native_save(const mlc_native *model, const char *path) {
    return save(model, NULL, path);
}

int mlc_checkpoint_save(const mlc_workspace *work, const char *path) {
    int rc = mlc_optimizer_validate(work);
    if (rc) return rc;
    return save(work->model, work, path);
}

static const mlc_weight *parameter(const mlc_weights *weights, size_t id) {
    char name[sizeof "mlc.param." + 3 * sizeof(size_t)];
    snprintf(name, sizeof name, PARAM, id);
    return mlc_weights_find(weights, name);
}

static int decode(const mlc_weights *weights, const uint64_t *rows,
                  mlc_node *nodes, const mlc_attr *attrs, size_t count, size_t tensors, mlc_native **out) {
    /* Check the actual stored parameters before allocating based on shapes
     * from the graph. Graph semantics are validated by the same constructor
     * used for native definitions. */
    for (size_t i = 0; i < count; ++i) {
        const uint64_t *r = rows + 4 * i;
#if SIZE_MAX < UINT64_MAX
        if ((r[0] | r[1] | r[2] | r[3]) > SIZE_MAX) return MLC_OVERFLOW;
#endif
        nodes[i] = (mlc_node){(size_t)r[0], (size_t)r[1], (size_t)r[2], (size_t)r[3]};
        if (nodes[i].op != MLC_PARAMETER && nodes[i].op != MLC_CONSTANT &&
            nodes[i].op != MLC_INDEX_CONSTANT) continue;
        ++tensors;
        const mlc_weight *w = parameter(weights, i);
        mlc_attr a = attrs ? attrs[i] : (mlc_attr){0};
        size_t rank = a.count ? a.count : 3;
        mlc_dtype dtype = nodes[i].op == MLC_INDEX_CONSTANT ? MLC_I64 : MLC_F32;
        if (!w || w->dtype != dtype || w->rank != rank || !w->count) return MLC_INVALID;
        for (size_t j = 0; j < rank; ++j)
            if (w->shape[j] != (a.count ? a.values[j] : r[1+j])) return MLC_INVALID;
    }
    if (tensors != mlc_weights_count(weights)) return MLC_INVALID;
    int rc = mlc_native_create_ex(nodes, attrs, count, out);
    if (rc) return rc;
    for (size_t i = 0; i < count; ++i) {
        if (nodes[i].op != MLC_PARAMETER && nodes[i].op != MLC_CONSTANT &&
            nodes[i].op != MLC_INDEX_CONSTANT) continue;
        const mlc_view *v = mlc_native_tensor(*out, i);
        rc = v->indices ? mlc_weight_copy(parameter(weights,i),v->indices,v->count*sizeof(int64_t))
                        : mlc_weight_copy(parameter(weights,i),v->data,v->count*sizeof(float));
        if (rc) return rc;
    }
    return MLC_OK;
}

/* Decode the optional variable-length node attribute stream separately
 * from the fixed four-column topology used by existing checkpoints. */
static int attributes(const mlc_weight *a, size_t count, mlc_attr *attrs, size_t *values) {
    uint64_t *raw = malloc(a->count*sizeof(uint64_t));
    if (!raw) return MLC_SHORT;
    int rc = mlc_weight_copy(a,raw,a->count*sizeof(uint64_t));
    if (!rc) for (size_t i = 0; i < a->count; ++i) {
        if (raw[i] > SIZE_MAX) { rc = MLC_OVERFLOW; break; }
        values[i] = (size_t)raw[i];
    }
    free(raw);
    if (rc) return rc;
    size_t pos = 0;
    for (size_t i = 0; i < count; ++i) {
        if (pos == a->count) return MLC_INVALID;
        size_t n = values[pos++];
        if (n > a->count - pos) return MLC_INVALID;
        attrs[i] = (mlc_attr){n, n ? values + pos : NULL};
        pos += n;
    }
    return pos == a->count ? MLC_OK : MLC_INVALID;
}

static int read_model(const mlc_weights *weights, size_t tensors, mlc_native **out) {
    const mlc_weight *g = mlc_weights_find(weights, GRAPH);
    if (!g || g->dtype != MLC_U64 || g->rank != 2 || g->shape[1] != 4 ||
        !g->shape[0]) return MLC_INVALID;
    size_t count = g->shape[0];
    const mlc_weight *a = mlc_weights_find(weights,ATTRS);
    if (a && (a->rank != 1 || a->dtype != MLC_U64 || a->count <= count)) return MLC_INVALID;
    /* mlc_weights_load already checked the product count * 4 * sizeof(U64). */
    uint64_t *rows = malloc(g->count * sizeof *rows);
    mlc_node *nodes = calloc(count, sizeof *nodes);
    mlc_attr *attrs = a ? calloc(count,sizeof *attrs) : NULL;
    size_t *values = a ? calloc(a->count,sizeof *values) : NULL;
    int rc = MLC_SHORT;
    if (rows && nodes && (!a || (attrs && values))) {
        rc = mlc_weight_copy(g, rows, g->count * sizeof *rows);
        if (!rc && a) rc = attributes(a,count,attrs,values);
        if (!rc) rc = decode(weights, rows, nodes, attrs, count, tensors+(a != NULL), out);
    }
    free(values);
    free(attrs);
    free(nodes);
    free(rows);
    return rc;
}

static int read_checkpoint(const mlc_weights *weights, mlc_native **model,
                           mlc_workspace **work) {
    const mlc_weight *meta = mlc_weights_find(weights, OPTIMIZER);
    if (!meta && !work) return read_model(weights, 1, model);
    const mlc_weight *config = mlc_weights_find(weights, CONFIG);
    const mlc_weight *moments = mlc_weights_find(weights, MOMENTS);
    if (!meta || meta->dtype != MLC_U64 || meta->rank != 1 ||
        meta->count < 4 ||
        !config || config->dtype != MLC_F64 || config->rank != 1 || config->count != 5 ||
        !moments || moments->dtype != MLC_F32 || moments->rank != 2 ||
        moments->shape[0] != 2 || !moments->shape[1]) return MLC_INVALID;
    const mlc_weight *execution = mlc_weights_find(weights,EXECUTION);
    uint64_t state[3] = {MLC_AS_EXPORTED,0,0};
    if (execution && (execution->dtype != MLC_U64 || execution->rank != 1 || execution->count != 3 ||
        mlc_weight_copy(execution,state,sizeof state) || state[0] > MLC_AS_EXPORTED)) return MLC_INVALID;
    int rc = read_model(weights, 4 + (execution != NULL), model);
    /* Inference does not materialize the optimizer or bind a batch. */
    if (rc) return rc;
    size_t symbols = (*model)->symbols;
    if (symbols > 1 ? meta->count != symbols + 4 : meta->count > 5) return MLC_INVALID;
    if (!work) return MLC_OK;
    uint64_t *raw = calloc(meta->count + 1,sizeof *raw);
    if (!raw) return MLC_SHORT;
    double c[5];
    rc = mlc_weight_copy(meta, raw, meta->count * sizeof *raw);
    if (!rc) rc = mlc_weight_copy(config, c, sizeof c);
    uint64_t fields[5] = {0};
    if (!rc) {
        memcpy(fields,raw,sizeof fields);
        if (fields[0] > SIZE_MAX || fields[1] > SIZE_MAX) rc = MLC_OVERFLOW;
        if (fields[3] > UINT_MAX || fields[4] > MLC_BF16) rc = MLC_INVALID;
    }
    if (!rc && symbols > 1) {
        size_t *dims = malloc(symbols*sizeof(size_t));
        if (!dims) rc = MLC_SHORT;
        if (!rc) {
            dims[0] = (size_t)fields[1];
            for (size_t j = 1; j < symbols; ++j) {
                if (raw[4+j] > SIZE_MAX) { rc = MLC_OVERFLOW; break; }
                dims[j] = (size_t)raw[4+j];
            }
            if (!rc) rc = mlc_workspace_create_dims(*model,(size_t)fields[0],1,dims,symbols,work);
        }
        free(dims);
    } else if (!rc)
        rc = mlc_workspace_create_batch(*model,(size_t)fields[0],1,(size_t)fields[1],work);
    free(raw);
    if (rc) return rc;
    mlc_workspace *w = *work;
    if (moments->shape[1] != w->parameters) return MLC_INVALID;
    rc = mlc_workspace_set_precision(w, (mlc_dtype)fields[4]);
    if (rc) return rc;
    rc = mlc_weight_copy(moments, w->first, 8 * w->parameters);
    if (rc) return rc;
    w->mode = (unsigned)state[0];
    w->seed = state[1];
    w->frame = state[2];
    w->steps = fields[2];
    w->config = (mlc_adamw_config){c[0], c[1], c[2], c[3], c[4], (unsigned)fields[3]};
    return mlc_optimizer_validate(w);
}

static int load(const char *path, mlc_native **model, mlc_workspace **work) {
    mlc_weights *weights;
    int rc = mlc_weights_load(path, &weights);
    if (rc) return rc;
    rc = read_checkpoint(weights, model, work);
    mlc_weights_close(weights);
    if (rc) {
        if (work) {
            mlc_workspace_free(*work);
            *work = NULL;
        }
        mlc_native_free(*model);
        *model = NULL;
    }
    return rc;
}

int mlc_native_load(const char *path, mlc_native **out) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    return load(path, out, NULL);
}

int mlc_checkpoint_load(const char *path, mlc_native **model, mlc_workspace **work) {
    if (model) *model = NULL;
    if (work) *work = NULL;
    if (!model || !work) return MLC_INVALID;
    return load(path, model, work);
}
