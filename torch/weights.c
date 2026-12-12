#if (defined(__unix__) || defined(__APPLE__)) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L
#endif
#include "weights_internal.h"
#include "weights_json.h"
#include "../src/internal.h"
#include <stdio.h>
#include <math.h>
#if defined(MLC_SSE2) && defined(__GNUC__) && !defined(__clang__)
#include <immintrin.h>
#define MW_F16C 1
#endif
#if defined(_WIN32)
#include <windows.h>
#include <io.h>
#include <share.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#define MW_POSIX_MAP 1
#endif

struct mlc_weights {
    uint8_t *owned;
    size_t mapped_bytes;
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

static void release_bytes(uint8_t *bytes, size_t mapped) {
#ifdef _WIN32
    if (mapped) { UnmapViewOfFile(bytes); return; }
#elif defined(MW_POSIX_MAP)
    if (mapped) { munmap(bytes,mapped); return; }
#else
    (void)mapped;
#endif
    free(bytes);
}

void mlc_weights_close(mlc_weights *w) {
    if (!w) return;
    for (size_t i = 0; i < w->count; ++i) free((void *)w->items[i].shape);
    free(w->items);
    free(w->by_name);
    release_bytes(w->owned,w->mapped_bytes);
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
        file = _wfsopen(wide,L"rb",_SH_DENYNO);
    free(wide);
    return file;
#else
    return fopen(path,"rb");
#endif
}

static uint8_t *map_file(FILE *file, size_t length) {
#ifdef _WIN32
    HANDLE h = (HANDLE)_get_osfhandle(_fileno(file));
    HANDLE section = CreateFileMappingW(h,NULL,PAGE_READONLY,0,0,NULL);
    if (!section) return NULL;
    void *p = MapViewOfFile(section,FILE_MAP_READ,0,0,length);
    CloseHandle(section);
    return p;
#elif defined(MW_POSIX_MAP)
    void *p = mmap(NULL,length,PROT_READ,MAP_PRIVATE,fileno(file),0);
    return p == MAP_FAILED ? NULL : p;
#else
    (void)file; (void)length;
    return NULL;
#endif
}

static int from_file(const char *path, mlc_weights **out, int map) {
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
    size_t length = n > 0 && (uint64_t)n <= PTRDIFF_MAX ? (size_t)n : 0;
    uint8_t *buf = map && length ? map_file(file,length) : NULL;
    size_t mapped = buf ? length : 0;
    if (!buf && length) {
        rewind(file);
        buf = malloc(length);
        if (buf && fread(buf,1,length,file) != length) {
            free(buf);
            buf = NULL;
        }
    }
    fclose(file);
    if (!buf) return MLC_SHORT;
    int rc = mlc_weights_open(buf,length,out);
    if (rc) release_bytes(buf,mapped);
    else {
        (*out)->owned = buf;
        (*out)->mapped_bytes = mapped;
    }
    return rc;
}

int mlc_weights_load(const char *path, mlc_weights **out) {
    return from_file(path,out,0);
}

int mlc_weights_map(const char *path, mlc_weights **out) {
    return from_file(path,out,1);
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

static uint32_t widen_half(uint32_t h) {
    uint32_t mag = h & 0x7fffu;
    uint32_t bits = (mag << 13) + (112u << 23);
    if (mag < 0x400u) {
        float tiny = (float)mag * 0x1p-24f;
        memcpy(&bits,&tiny,4);
    } else if (mag >= 0x7c00u) bits |= 0x7f800000u;
    return bits | ((h & 0x8000u) << 16);
}

/* Add half an ulp minus one plus the retained low bit. For half
 * subnormals the hidden one participates, and the cut moves by 1..11
 * bits. Handle overflow before that shift or any narrowing cast. */
static uint16_t narrow_half(uint32_t x) {
    uint32_t sign = (x >> 16) & 0x8000u, a = x & 0x7fffffffu;
    if (a >= 0x47800000u) {
        uint32_t payload = (a >> 13) & 0x3ffu;
        return (uint16_t)(sign | 0x7c00u | (a > 0x7f800000u ? payload + !payload : 0u));
    }
    if (a < 0x38800000u) {
        if (a <= 0x33000000u) return (uint16_t)sign;
        unsigned shift = 126u - (a >> 23);
        uint32_t frac = (a & 0x7fffffu) | 0x800000u;
        frac += (1u << (shift-1)) - 1u + ((frac >> shift) & 1u);
        return (uint16_t)(sign | (frac >> shift));
    }
    a -= 112u << 23;
    return (uint16_t)(sign | ((a + 0xfffu + ((a >> 13) & 1u)) >> 13));
}

static uint16_t narrow_bfloat(uint32_t x) {
    uint32_t hi = x >> 16;
    if ((x & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)(hi | !(hi & 0x7fu));
    return (uint16_t)((x + 0x7fffu + (hi & 1u)) >> 16);
}

static void expand_scalar(mlc_dtype type, const uint8_t *src, float *restrict dst,
                          size_t n, int swap) {
    for (size_t i = 0; i < n; ++i) {
        uint16_t h;
        memcpy(&h,src + 2*i,2);
        if (swap) h = (uint16_t)((h >> 8) | (h << 8));
        uint32_t bits = type == MLC_BF16 ? (uint32_t)h << 16 : widen_half(h);
        memcpy(dst+i,&bits,4);
    }
}

#ifdef MW_F16C
/* F16C quiets signaling NaNs. Convert blocks containing NaNs with the
 * bit-preserving path. Neither the old-CPU path nor its caller needs AVX. */
__attribute__((target("avx,f16c")))
static size_t expand_f16c(const uint8_t *src, float *dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h;
        memcpy(&h,src + 2*i,16);
        __m128i mag = _mm_and_si128(h,_mm_set1_epi16(0x7fff));
        if (_mm_movemask_epi8(_mm_cmpgt_epi16(mag,_mm_set1_epi16(0x7c00))))
            expand_scalar(MLC_F16,src + 2*i,dst+i,8,0);
        else _mm256_storeu_ps(dst+i,_mm256_cvtph_ps(h));
    }
    return i;
}

__attribute__((target("avx,f16c")))
static size_t pack_f16c(const float *src, uint8_t *dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(src+i);
        __m256 mag = _mm256_andnot_ps(_mm256_set1_ps(-0.f),x);
        if (_mm256_movemask_ps(_mm256_cmp_ps(mag,_mm256_set1_ps(65504.f),_CMP_NLE_UQ))) {
            for (size_t j = i; j < i+8; ++j) {
                uint32_t bits;
                memcpy(&bits,src+j,4);
                uint16_t h = narrow_half(bits);
                memcpy(dst + 2*j,&h,2);
            }
        } else {
            __m128i h = _mm256_cvtps_ph(x,_MM_FROUND_TO_NEAREST_INT);
            memcpy(dst + 2*i,&h,16);
        }
    }
    return i;
}
#endif

static void expand16(mlc_dtype type, const uint8_t *src, float *dst, size_t n, int swap) {
    size_t i = 0;
#ifdef MW_F16C
    if (type == MLC_F16 && !swap && n >= 8 && __builtin_cpu_supports("f16c"))
        i = expand_f16c(src,dst,n);
#endif
    if (i < n) expand_scalar(type,src + 2*i,dst+i,n-i,swap);
}

static int check16(mlc_dtype type, const void *half, const float *full, size_t n) {
    if (type != MLC_F16 && type != MLC_BF16) return MLC_INVALID;
    if (n > SIZE_MAX / sizeof(float)) return MLC_OVERFLOW;
    const mlc_span spans[] = {{half,2*n},{full,MLC_BYTES(n)}};
    return MLC_CHECK(spans,1);
}

int mlc_f16_to_f32(mlc_dtype type, const void *src, float *dst, size_t count) {
    int rc = check16(type,src,dst,count);
    if (!rc) expand16(type,src,dst,count,0);
    return rc;
}

int mlc_f32_to_f16(mlc_dtype type, const float *src, void *dst, size_t count) {
    int rc = check16(type,dst,src,count);
    if (rc) return rc;
    uint8_t *out = dst;
    size_t i = 0;
#ifdef MW_F16C
    if (type == MLC_F16 && count >= 8 && __builtin_cpu_supports("f16c"))
        i = pack_f16c(src,out,count);
#endif
    for (; i < count; ++i) {
        uint32_t bits;
        memcpy(&bits,src+i,4);
        uint16_t h = type == MLC_BF16 ? narrow_bfloat(bits) : narrow_half(bits);
        memcpy(out + 2*i,&h,2);
    }
    return MLC_OK;
}

/* Put the bytes at the start of a word and take the trailing bytes
 * after reversal. This works for both host byte orders and short reads. */
static inline void reversed(void *out, const uint8_t *src, size_t n) {
    uint64_t word = 0;
    memcpy(&word,src,n);
#if defined(_MSC_VER)
    word = _byteswap_uint64(word);
#elif defined(__GNUC__)
    word = __builtin_bswap64(word);
#else
    uint8_t *p = (uint8_t *)&word;
    for (size_t j = 0; j < n; ++j) p[sizeof word-1-j] = src[j];
#endif
    memcpy(out,(uint8_t *)&word + sizeof word - n,n);
}

/* Dispatch once per contiguous run. A fixed-width memcpy accepts unaligned
 * storage and lets the compiler lower native and reversed reads directly. */
static void convert(mlc_dtype type, const uint8_t *p, float *out, size_t n, int swap) {
#define READ_AS(T) do { \
    for (size_t i = 0; i < n; ++i) { \
        T x; \
        const uint8_t *src = p + i*sizeof x; \
        if (swap) reversed(&x,src,sizeof x); \
        else memcpy(&x,src,sizeof x); \
        out[i] = (float)x; \
    } \
} while (0)
    switch (type) {
    case MLC_F64: READ_AS(double); break;
    case MLC_I8:  READ_AS(int8_t); break;
    case MLC_I16: READ_AS(int16_t); break;
    case MLC_I32: READ_AS(int32_t); break;
    case MLC_I64: READ_AS(int64_t); break;
    case MLC_U16: READ_AS(uint16_t); break;
    case MLC_U32: READ_AS(uint32_t); break;
    case MLC_U64: READ_AS(uint64_t); break;
    case MLC_BOOL:
        for (size_t i = 0; i < n; ++i) out[i] = p[i] ? 1.f : 0.f;
        break;
    default: READ_AS(uint8_t); break;
    }
#undef READ_AS
}

int mlc_weight_f32(const mlc_weight *t, float *output, size_t capacity) {
    if (!t || (!output && t->count)) return MLC_INVALID;
    if (capacity < t->count || t->count > SIZE_MAX/sizeof(float)) return MLC_SHORT;
    if (t->dtype == MLC_F32) return mlc_weight_copy(t,output,t->count*sizeof(float));
    size_t bytes, width = mlc_dtype_size(t->dtype);
    int layout = gather(t,NULL,0,&bytes);
    if (layout < 0 || bytes/width != t->count) return MLC_INVALID;
    if (!t->count) return MLC_OK;
    const mlc_span spans[] = {{output,MLC_BYTES(t->count)},{t->storage,t->storage_bytes},
        {t,sizeof *t},{t->shape,t->rank*sizeof(size_t)},{t->stride,t->rank*sizeof(size_t)}};
    int rc = MLC_CHECK(spans,1);
    if (rc) return rc;
    int swap = width > 1 && swap_needed(t);
    /* Resolve outer indices once per contiguous run, including transposed
     * and broadcast views. gather has already checked all extent products. */
    size_t outer = t->rank, run = 1;
    while (outer && (t->shape[outer-1] == 1 || t->stride[outer-1] == run))
        run *= t->shape[--outer];
    for (size_t i = 0; i < t->count; i += run) {
        size_t pos = t->offset, j = i/run;
        for (size_t d = outer; d--;) {
            pos += j % t->shape[d] * t->stride[d];
            j /= t->shape[d];
        }
        const uint8_t *p = t->storage + pos*width;
        if (t->dtype == MLC_F16 || t->dtype == MLC_BF16)
            expand16(t->dtype,p,output+i,run,swap);
        else convert(t->dtype,p,output+i,run,swap);
    }
    return MLC_OK;
}
