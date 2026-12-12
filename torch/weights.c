#include "weights_internal.h"
#include "weights_json.h"
#include <stdio.h>
#include <math.h>
#if defined(_WIN32)
#include <windows.h>
#endif

struct mlc_weights {
    uint8_t *owned;
    mw_bytes graph;
    mlc_weight *items;
    mlc_weight **by_name;
    size_t count, capacity;
};

size_t mlc_dtype_size(mlc_dtype type) {
    static const uint8_t sizes[] = {4,2,2,8,1,2,4,8,1,2,4,8,1};
    return (unsigned)type < sizeof sizes ? sizes[type] : 0;
}

size_t mlc_weights_count(const mlc_weights *w) { return w ? w->count : 0; }

const mlc_weight *mlc_weights_at(const mlc_weights *w, size_t i) {
    return i < mlc_weights_count(w) ? w->items+i : NULL;
}

const uint8_t *mlc_weights_graph(const mlc_weights *w, size_t *length) {
    if (length) *length = w ? w->graph.n : 0;
    return w ? w->graph.p : NULL;
}

const mlc_weight *mlc_weights_find(const mlc_weights *w, const char *name) {
    if (!name) return NULL;
    size_t lo = 0, hi = mlc_weights_count(w);
    while (lo < hi) {
        size_t mid = lo + (hi-lo)/2;
        mlc_weight *item = w->by_name[mid];
        int cmp = strcmp(name,item->name);
        if (!cmp) return item;
        if (cmp < 0) hi = mid;
        else lo = mid+1;
    }
    return NULL;
}

void mlc_weights_close(mlc_weights *w) {
    if (!w) return;
    for (size_t i = 0; i < w->count; ++i) free((void *)w->items[i].shape);
    free(w->items);
    free(w->by_name);
    free(w->owned);
    free(w);
}

mlc_weight *mw_add(mlc_weights *w, const char *name, size_t rank, size_t **axes) {
    if (w->count == w->capacity) {
        if (w->capacity > SIZE_MAX/sizeof *w->items/2) return NULL;
        size_t n = w->capacity ? w->capacity*2 : 16;
        void *items = realloc(w->items,n*sizeof *w->items);
        if (!items) return NULL;
        w->items = items;
        w->capacity = n;
    }
    size_t bytes = strlen(name)+1;
    if (rank > (SIZE_MAX-bytes)/sizeof(size_t)/2) return NULL;
    size_t *p = malloc(2*rank*sizeof *p + bytes);
    if (!p) return NULL;
    *axes = p;
    mlc_weight *item = w->items + w->count++;
    *item = (mlc_weight){.name = memcpy(p+2*rank,name,bytes),
                         .rank = rank, .shape = p, .stride = p+rank};
    return item;
}

static int by_name(const void *a, const void *b) {
    return strcmp((*(mlc_weight *const *)a)->name, (*(mlc_weight *const *)b)->name);
}

static int by_storage(const void *a, const void *b) {
    const mlc_weight *x = *(mlc_weight *const *)a, *y = *(mlc_weight *const *)b;
    if (x->storage != y->storage) return x->storage < y->storage ? -1 : 1;
    return (x->storage_bytes > y->storage_bytes) - (x->storage_bytes < y->storage_bytes);
}

static int gather(const mlc_weight *t, void *output, size_t capacity, size_t *bytes) {
    size_t width = mlc_dtype_size(t->dtype);
    if (!width || t->offset > SIZE_MAX/width || (!t->storage && t->storage_bytes))
        return MLC_INVALID;
    return mlc_tensor_gather(t->storage,t->storage_bytes,t->offset*width,
                             t->shape,t->stride,t->rank,width,output,capacity,bytes);
}

static int finalize(mlc_weights *w, mw_bytes flat) {
    if (!w->count) return flat.n ? MLC_INVALID : MLC_OK;
    w->by_name = malloc(w->count * sizeof *w->by_name);
    if (!w->by_name) return MLC_SHORT;
    for (size_t i = 0; i < w->count; ++i) {
        mlc_weight *t = w->items+i;
        size_t bytes;
        int rc = gather(t,NULL,0,&bytes);
        if (rc < 0) return rc;
        if (flat.p && bytes != t->storage_bytes) return MLC_INVALID;
        t->count = bytes / mlc_dtype_size(t->dtype);
        w->by_name[i] = t;
    }
    /* A safetensors data section is a partition, independent of key order. */
    if (flat.p) {
        qsort(w->by_name,w->count,sizeof *w->by_name,by_storage);
        const uint8_t *p = flat.p;
        for (size_t i = 0; i < w->count; ++i) {
            if (w->by_name[i]->storage != p) return MLC_INVALID;
            p += w->by_name[i]->storage_bytes;
        }
        if (p != flat.p + flat.n) return MLC_INVALID;
    }
    qsort(w->by_name,w->count,sizeof *w->by_name,by_name);
    for (size_t i = 1; i < w->count; ++i)
        if (!by_name(&w->by_name[i-1],&w->by_name[i])) return MLC_INVALID;
    return MLC_OK;
}

static int string_is(const mlc_json *v, const char *text) {
    return v && v->kind == MLC_JSON_STRING && !strcmp(v->text,text);
}

static int json_type(const mlc_json *v, int exported, mlc_dtype *type) {
    static const char *const names[] = {"F32","F16","BF16","F64","I8","I16","I32","I64",
                                        "U8","U16","U32","U64","BOOL"};
    /* ScalarType tags in the torch.export schema. */
    static const uint8_t tags[] = {7,6,13,8,2,3,4,5,1,28,34,35,12};
    size_t id = 0;
    if (exported && !mlc_json_size(v,&id)) return 0;
    for (size_t i = 0; i < sizeof tags; ++i)
        if (exported ? id == tags[i] : string_is(v,names[i])) {
            *type = (mlc_dtype)i;
            return 1;
        }
    return 0;
}

static int as_int(const mlc_json *v, size_t *x) {
    return mlc_json_size(mlc_json_get(v,"as_int"),x);
}

static int tensor(mlc_weights *w, const mlc_json *v, mw_bytes flat,
                  const mw_archive *zip, const char *dir) {
    const mlc_json *meta = zip ? mlc_json_get(v,"tensor_meta") : v;
    const mlc_json *dims = mlc_json_get(meta,zip ? "sizes":"shape");
    if (!dims || dims->kind != MLC_JSON_ARRAY) return 0;
    size_t *axes;
    mlc_weight *t = mw_add(w,v->key,dims->count,&axes);
    if (!t || !json_type(mlc_json_get(meta,"dtype"),zip != NULL,&t->dtype)) return 0;
    size_t *stride = axes + t->rank;
    if (zip) {
        const mlc_json *path = mlc_json_get(v,"path_name");
        const mlc_json *steps = mlc_json_get(meta,"strides");
        const mlc_json *pickled = mlc_json_get(v,"use_pickle");
        if (pickled && (pickled->kind != MLC_JSON_BOOL || strcmp(pickled->text,"false")))
            return 0;
        if (!path || path->kind != MLC_JSON_STRING ||
            !steps || steps->kind != MLC_JSON_ARRAY || steps->count != t->rank ||
            !as_int(mlc_json_get(meta,"storage_offset"),&t->offset)) return 0;
        for (size_t i = 0; i < t->rank; ++i)
            if (!as_int(dims->index[i],axes+i) || !as_int(steps->index[i],stride+i)) return 0;
        flat = mw_find(zip,dir,path->text);
        t->big_endian = zip->big;
    } else {
        const mlc_json *range = mlc_json_get(v,"data_offsets");
        size_t start, stop;
        if (!range || range->count != 2 || !mlc_json_size(mlc_json_at(range,0),&start) ||
            !mlc_json_size(mlc_json_at(range,1),&stop) || stop < start || stop > flat.n)
            return 0;
        flat = (mw_bytes){flat.p+start,stop-start};
        size_t step = 1;
        for (size_t i = t->rank; i--;) {
            if (!mlc_json_size(dims->index[i],axes+i)) return 0;
            stride[i] = step;
            if (axes[i]) {
                if (step > SIZE_MAX/axes[i]) return 0;
                step *= axes[i];
            }
        }
    }
    t->storage = flat.p;
    t->storage_bytes = flat.n;
    return flat.p != NULL;
}

static int read_config(mlc_weights *w, mw_bytes json, mw_bytes flat,
                       const mw_archive *zip, const char *dir) {
    mlc_json *root = mlc_json_parse(json.p,json.n);
    const mlc_json *obj = zip ? mlc_json_get(root,"config") : root;
    int ok = obj && obj->kind == MLC_JSON_OBJECT;
    if (ok) {
        for (const mlc_json *v = obj->child; v && ok; v = v->next) {
            if (!zip && !strcmp(v->key,"__metadata__")) {
                ok = v->kind == MLC_JSON_OBJECT;
                for (const mlc_json *m = v->child; m; m = m->next)
                    if (m->kind != MLC_JSON_STRING) ok = 0;
            } else ok = tensor(w,v,flat,zip,dir);
        }
    }
    mlc_json_free(root);
    return ok;
}

static int read_pickle(mlc_weights *w, mw_bytes bytes) {
    mw_archive inner = {0};
    int ok = mw_zip(&inner,bytes) && mw_pickle(w,&inner,mw_find(&inner,"","data.pkl"));
    free(inner.files);
    return ok;
}

static int read_zip(mlc_weights *w, const mw_archive *z) {
    mw_bytes data = mw_find(z,"","data.pkl");
    if (data.p) return mw_pickle(w,z,data);
    w->graph = mw_find(z,"models/","model.json");
    if (w->graph.p) {
        mw_bytes weights = mw_find(z,"data/weights/","model_weights_config.json");
        mw_bytes constants = mw_find(z,"data/constants/","model_constants_config.json");
        if (!read_config(w,weights,(mw_bytes){0},z,"data/weights/")) return 0;
        return !constants.p || read_config(w,constants,(mw_bytes){0},z,"data/constants/");
    }
    w->graph = mw_find(z,"","serialized_exported_program.json");
    if (!w->graph.p || !read_pickle(w,mw_find(z,"","serialized_state_dict.pt"))) return 0;
    data = mw_find(z,"","serialized_constants.pt");
    return !data.p || read_pickle(w,data);
}

int mlc_weights_open(const void *bytes, size_t length, mlc_weights **out) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    if (!bytes || length < 8 || length > PTRDIFF_MAX) return MLC_INVALID;
    mlc_weights *w = calloc(1,sizeof *w);
    if (!w) return MLC_SHORT;
    mw_bytes flat = {0};
    const uint8_t *p = bytes;
    int ok = 0;
    if (mw_le(p,4) == 0x04034b50) {
        mw_archive z = {0};
        ok = mw_zip(&z,(mw_bytes){p,length}) && read_zip(w,&z);
        free(z.files);
    } else {
        uint64_t header = mw_le(p,8);
        if (header && header <= length-8 && p[8] == '{') {
            flat = (mw_bytes){p+8+header,length-8-(size_t)header};
            ok = read_config(w,(mw_bytes){p+8,(size_t)header},flat,NULL,NULL);
        }
    }
    int rc = ok ? finalize(w,flat) : MLC_INVALID;
    if (rc) mlc_weights_close(w);
    else *out = w;
    return rc;
}

static FILE *open_file(const char *path) {
#if defined(_WIN32)
    int n = MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path,-1,NULL,0);
    if (n <= 0) return NULL;
    wchar_t *wide = malloc((size_t)n * sizeof *wide);
    if (!wide) return NULL;
    FILE *file = NULL;
    if (MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path,-1,wide,n))
        file = _wfopen(wide,L"rb");
    free(wide);
    return file;
#else
    return fopen(path,"rb");
#endif
}

int mlc_weights_load(const char *path, mlc_weights **out) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    if (!path) return MLC_INVALID;
    FILE *file = open_file(path);
    if (!file) return MLC_INVALID;
#ifdef _WIN32
    int64_t n = _fseeki64(file,0,SEEK_END) ? -1 : _ftelli64(file);
#else
    int64_t n = fseek(file,0,SEEK_END) ? -1 : ftell(file);
#endif
    rewind(file);
    uint8_t *buf = n > 0 && (uint64_t)n <= PTRDIFF_MAX ? malloc((size_t)n) : NULL;
    int complete = buf && fread(buf,1,(size_t)n,file) == (size_t)n;
    fclose(file);
    int rc = complete ? mlc_weights_open(buf,(size_t)n,out) : MLC_SHORT;
    if (rc) free(buf);
    else (*out)->owned = buf;
    return rc;
}

static int swap_needed(const mlc_weight *t) {
    const uint16_t word = 1;
    return t->big_endian != (*(const uint8_t *)&word == 0);
}

int mlc_weight_copy(const mlc_weight *t, void *output, size_t capacity) {
    if (!t || (!output && t->count)) return MLC_INVALID;
    size_t bytes;
    int rc = gather(t,output,capacity,&bytes);
    if (rc < 0) return rc;
    if (!output) return bytes ? MLC_INVALID : MLC_OK;
    size_t n = mlc_dtype_size(t->dtype);
    if (n > 1 && swap_needed(t)) {
        for (size_t i = 0; i < bytes; i += n) {
            uint8_t *p = (uint8_t *)output+i;
            for (size_t j = 0; j < n/2; ++j) {
                uint8_t x = p[j];
                p[j] = p[n-j-1];
                p[n-j-1] = x;
            }
        }
    }
    return MLC_OK;
}

static float half_to_float(uint16_t h) {
    unsigned exp = (h >> 10) & 31, frac = h & 1023;
    if (!exp) return (h & 0x8000 ? -(float)frac : (float)frac) * 0x1p-24f;
    uint32_t bits = ((uint32_t)(h & 0x8000) << 16) |
                    ((uint32_t)(exp == 31 ? 255 : exp+112) << 23) | (frac << 13);
    float f;
    memcpy(&f,&bits,4);
    return f;
}

static float convert(mlc_dtype type, const uint8_t *p, size_t n, int swap) {
    union {
        uint8_t b[8]; int8_t i8; int16_t i16; int32_t i32; int64_t i64;
        uint16_t u16; uint32_t u32; uint64_t u64; double f64;
    } x;
    if (swap) for (size_t i = 0; i < n; ++i) x.b[i] = p[n-1-i];
    else memcpy(x.b,p,n);
    switch (type) {
    case MLC_F16: return half_to_float(x.u16);
    case MLC_BF16: {
        uint32_t bits = (uint32_t)x.u16 << 16;
        float f;
        memcpy(&f,&bits,4);
        return f;
    }
    case MLC_F64: return (float)x.f64;
    case MLC_I8:  return (float)x.i8;
    case MLC_I16: return (float)x.i16;
    case MLC_I32: return (float)x.i32;
    case MLC_I64: return (float)x.i64;
    case MLC_U16: return (float)x.u16;
    case MLC_U32: return (float)x.u32;
    case MLC_U64: return (float)x.u64;
    case MLC_BOOL: return x.b[0] != 0;
    default: return x.b[0];
    }
}

int mlc_weight_f32(const mlc_weight *t, float *output, size_t capacity) {
    if (!t || (!output && t->count)) return MLC_INVALID;
    if (capacity < t->count || t->count > SIZE_MAX/sizeof(float)) return MLC_SHORT;
    if (t->dtype == MLC_F32) return mlc_weight_copy(t,output,t->count*sizeof(float));
    size_t bytes, width = mlc_dtype_size(t->dtype);
    int layout = gather(t,NULL,0,&bytes);
    if (layout < 0 || bytes/width != t->count) return MLC_INVALID;
    int swap = swap_needed(t);
    for (size_t i = 0; i < t->count; ++i) {
        size_t pos = i;
        if (layout == MLC_STRIDED) {
            pos = 0;
            size_t j = i;
            for (size_t d = t->rank; d--;) {
                pos += j % t->shape[d] * t->stride[d];
                j /= t->shape[d];
            }
        }
        output[i] = convert(t->dtype,t->storage+(t->offset+pos)*width,width,swap);
    }
    return MLC_OK;
}
