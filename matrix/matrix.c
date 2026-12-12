#include "kernel.h"
#include <stdint.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32) && defined(MLC_MATRIX_THREADS)
# define WIN32_LEAN_AND_MEAN
# include <windows.h>
#elif defined(MLC_MATRIX_THREADS)
# include <pthread.h>
# include <unistd.h>
#endif
#if defined(MLC_MATRIX_SSE2)
# ifdef _MSC_VER
#  include <intrin.h>
# else
#  include <cpuid.h>
#  include <stdatomic.h>
# endif
#endif

enum { SCALAR = 1, SSE2, AVX2 };
enum { ROW_BLOCK = 192 };
typedef struct {
    const char *name;
    mlc_rows *single, *real;
    unsigned vector_bytes;
} kernels;
static const kernels backends[] = {
#ifdef MLC_MATRIX_NEON
    { "neon", mlc_neon_f32, mlc_neon_f64, 16 },
#else
    { "scalar", mlc_scalar_f32, mlc_scalar_f64, 0 },
#endif
#ifdef MLC_MATRIX_SSE2
    { "sse2", mlc_sse2_f32, mlc_sse2_f64, 16 },
#endif
#ifdef MLC_MATRIX_AVX2
    { "avx2+fma", mlc_avx2_f32, mlc_avx2_f64, 32 },
#endif
};

#ifdef MLC_MATRIX_SSE2
static int detect(void) {
# ifdef _MSC_VER
    int cpu[4];
    __cpuid(cpu, 0);
    int last = cpu[0];
    __cpuid(cpu, 1);
    unsigned c = (unsigned)cpu[2], d = (unsigned)cpu[3];
# else
    unsigned a, b, c, d;
    unsigned last = __get_cpuid_max(0, NULL);
    __cpuid(1, a, b, c, d);
# endif
# ifdef MLC_MATRIX_AVX2
    /* Test AVX, OSXSAVE and FMA before reading XCR0. The OS must
       preserve both XMM and YMM state across thread switches. */
    const unsigned required = (1u<<28) | (1u<<27) | (1u<<12);
    if (last >= 7 && (c & required) == required) {
#  ifdef _MSC_VER
        unsigned xcr = (unsigned)_xgetbv(0);
        __cpuidex(cpu, 7, 0);
        unsigned bits = (unsigned)cpu[1];
#  else
        unsigned xcr, xcr_dummy;
        __asm__ volatile("xgetbv" : "=a"(xcr), "=d"(b) : "c"(0));
        __cpuid_count(7, 0, a, b, c, xcr_dummy);
        unsigned bits = b;
#  endif
        if ((xcr & 6u) == 6u && (bits & (1u<<5))) return AVX2;
    }
# else
    (void)c;
    (void)last;
# endif
# if defined(__x86_64__) || defined(_M_X64)
    (void)d;
    return SSE2;
# else
    return (d & (1u<<26)) ? SSE2 : SCALAR;
# endif
}
#endif

static const kernels *backend(void) {
#if !defined(MLC_MATRIX_SSE2)
    return backends;
#elif defined(_MSC_VER)
    static volatile long id;
    long value = _InterlockedCompareExchange(&id, 0, 0);
    if (!value) {
        value = detect();
        _InterlockedExchange(&id, value);
    }
    return backends + value - 1;
#else
    static atomic_int id;
    int value = atomic_load_explicit(&id, memory_order_relaxed);
    if (!value) {
        value = detect();
        atomic_store_explicit(&id, value, memory_order_relaxed);
    }
    return backends + value - 1;
#endif
}

const char *mlc_matrix_isa(void) { return backend()->name; }

#ifdef MLC_MATRIX_THREADS
typedef struct {
    const mlc_product *job;
    mlc_rows *run;
    size_t row_step, col_step, columns, length;
# ifdef _WIN32
    DECLSPEC_ALIGN(8) volatile LONG64 next;
# else
    size_t next;
# endif
} queue;

/* Each output tile has one writer, including all partial K products.
   Dynamic claiming keeps heterogeneous cores from delaying the last tile. */
static void drain(queue *q) {
    for (;;) {
# ifdef _WIN32
        size_t index = (size_t)(InterlockedIncrement64(&q->next) - 1);
# else
        size_t index = __atomic_fetch_add(&q->next, 1, __ATOMIC_RELAXED);
# endif
        if (index >= q->length) return;
        const mlc_product *p = q->job;
        size_t i = index/q->columns * q->row_step;
        size_t j = index%q->columns * q->col_step;
        size_t im = i + q->row_step, jn = j + q->col_step;
        q->run(p, i, im<p->m ? im : p->m, j, jn<p->n ? jn : p->n);
    }
}

# ifdef _WIN32
static void CALLBACK work(PTP_CALLBACK_INSTANCE instance, void *context, PTP_WORK item) {
    (void)instance;
    (void)item;
    drain(context);
}
# else
static void *work(void *context) {
    drain(context);
    return NULL;
}
# endif

static void parallel(const mlc_product *p, mlc_rows *run, unsigned requested,
                     unsigned width, double work_size) {
# ifdef _WIN32
    unsigned count = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
# else
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    unsigned count = cpus > 0 ? (unsigned)cpus : 1;
# endif
    if (requested && requested < count) count = requested;
    /* Avoid paying for more wakeups than there are useful chunks. */
    if (work_size < 250000.0 * count) count = (unsigned)(work_size / 250000.0);
    if (count < 2) {
        run(p, 0, p->m, 0, p->n);
        return;
    }
    int across = p->n/width >= count || p->m < count;
    size_t unit = across ? width : 6;
    size_t extent = across ? p->n : p->m;
    size_t groups = (extent+unit-1)/unit;
    size_t step = unit * (1 + (groups-1) / (4u*count));
    size_t rs = across ? p->m : step, cs = across ? step : p->n;
    /* Bound both A and B working sets once the grid provides enough
       independent tiles for dynamic scheduling on heterogeneous cores. */
    size_t rows = (p->m+ROW_BLOCK-1)/ROW_BLOCK, columns = (p->n+127)/128;
    if (rows*columns >= 2u*count) {
        rs = ROW_BLOCK;
        cs = 128;
    }
    columns = (p->n+cs-1)/cs;
    queue q = { p, run, rs, cs, columns, ((p->m+rs-1)/rs)*columns, 0 };
    if (q.length < count) count = (unsigned)q.length;
# ifdef _WIN32
    PTP_WORK batch = CreateThreadpoolWork(work, &q, NULL);
    if (batch) {
        for (unsigned i = 1; i < count; ++i) SubmitThreadpoolWork(batch);
        drain(&q);
        WaitForThreadpoolWorkCallbacks(batch, TRUE);
        CloseThreadpoolWork(batch);
        return;
    }
# else
    pthread_t *ids = calloc(count-1, sizeof(*ids));
    if (ids) {
        unsigned i = 0;
        while (i+1 < count && !pthread_create(ids+i, NULL, work, &q)) ++i;
        drain(&q);
        while (i) pthread_join(ids[--i], NULL);
        free(ids);
        return;
    }
# endif
    drain(&q);
}
#endif

static int overlaps(const void *x, size_t xn, const void *y, size_t yn) {
    uintptr_t l = (uintptr_t)x, r = (uintptr_t)y;
    return l >= r ? l-r < yn : r-l < xn;
}

static int multiply(size_t m, size_t n, size_t k, const void *a, const void *b,
                    void *c, unsigned flags, unsigned threads, unsigned elem,
                    unsigned packed) {
    if (flags & ~7u) return MLC_MAT_INVALID;
    if (!m || !n) return MLC_MAT_OK;
    const size_t limit = SIZE_MAX / elem;
    /* Small dimensions fit pairwise even including the element size. */
    if ((m | n | k) > (limit >> (sizeof(size_t)*CHAR_BIT/2)) &&
        (m > limit/n || k > limit/(m > n ? m : n))) return MLC_MAT_OVERFLOW;
    if (!c || (k && (!a || !b))) return MLC_MAT_INVALID;
    if (!k) {
        if (!(flags & MLC_MAT_ADD)) memset(c, 0, m*n*elem);
        return MLC_MAT_OK;
    }
    if (overlaps(c,m*n*elem,a,m*k*elem) || overlaps(c,m*n*elem,b,n*k*elem))
        return MLC_MAT_INVALID;
    const kernels *set = backend();
    mlc_rows *run = elem == sizeof(float) ? set->single : set->real;
    mlc_product job = {
        m, n, k, flags & MLC_MAT_TRANS_A ? 1 : k,
        flags & MLC_MAT_TRANS_A ? m : 1, a, b, c,
        flags & MLC_MAT_TRANS_B, flags & MLC_MAT_ADD, packed
    };
#ifdef MLC_MATRIX_THREADS
    if (threads != 1) {
        double work_size = (double)(m*n)*(double)k*(elem/4u);
        if (work_size >= 1000000.0) {
            parallel(&job, run, threads, 64u/elem, work_size);
            return MLC_MAT_OK;
        }
    }
#else
    (void)threads;
#endif
    /* Reuse A across column panels before streaming the next row block. */
    size_t start = 0;
    if (m > ROW_BLOCK && n > 32 && m*k > 262144) {
        for (; m-start > ROW_BLOCK; start += ROW_BLOCK)
            run(&job, start, start+ROW_BLOCK, 0, n);
    }
    run(&job, start, m, 0, n);
    return MLC_MAT_OK;
}

struct mlc_matrix_pack {
    size_t n, k;
    unsigned elem, packed;
    void *data;
};

void mlc_pack_free(mlc_matrix_pack *b) { free(b); }

#define MAT_API(type, suffix) \
int mlc_matmul_##suffix(size_t m, size_t n, size_t k, const type *a, const type *b, \
                        type *c, unsigned flags, unsigned threads) { \
    return multiply(m,n,k,a,b,c,flags,threads,sizeof(type),0); \
} \
mlc_matrix_pack *mlc_pack_##suffix(size_t n, size_t k, const type *b, unsigned flags) { \
    if ((flags & ~2u) || (!b && k && n)) return NULL; \
    unsigned width = 2u*backend()->vector_bytes/sizeof(type); \
    const size_t group = width && width < n ? width : n; \
    size_t max_elems = (SIZE_MAX-sizeof(mlc_matrix_pack)-63)/sizeof(type); \
    if (n > max_elems) return NULL; \
    size_t pitch = group ? ((n+group-1)/group)*group : 0; \
    if (k && pitch > max_elems/k) return NULL; \
    mlc_matrix_pack *out = malloc(sizeof(*out)+63+pitch*k*sizeof(type)); \
    if (!out) return NULL; \
    type *dst = (type *)(((uintptr_t)(out+1)+63) & ~(uintptr_t)63); \
    out->n=n; out->k=k; out->elem=sizeof(type); out->packed=group<n; out->data=dst; \
    for (size_t j=0; j<n && k; j+=group) { \
        size_t used = n-j < group ? n-j : group; \
        for (size_t p=0; p<k; ++p) { \
            if (flags & MLC_MAT_TRANS_B) { \
                for (size_t col=0; col<used; ++col) dst[col]=b[(j+col)*k+p]; \
            } else memcpy(dst, b+p*n+j, used*sizeof(type)); \
            memset(dst+used, 0, (group-used)*sizeof(type)); \
            dst+=group; \
        } \
    } \
    return out; \
} \
int mlc_apply_##suffix(size_t m, const type *a, const mlc_matrix_pack *b, type *c, \
                       unsigned flags, unsigned threads) { \
    if (!b || b->elem != sizeof(type) || (flags & MLC_MAT_TRANS_B)) return MLC_MAT_INVALID; \
    return multiply(m,b->n,b->k,a,b->data,c,flags,threads,sizeof(type),b->packed); \
}

MAT_API(float, f32)
MAT_API(double, f64)
