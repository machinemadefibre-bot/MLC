#ifndef MLC_INTERNAL_H
#define MLC_INTERNAL_H
#include "mlc.h"
#include <math.h>
#include <string.h>
#if !defined(MLC_NO_SIMD) && !defined(_M_ARM64EC) && !defined(_M_ARM64) && \
    (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP>=2))
# define MLC_SSE2 1
# include <emmintrin.h>
#endif

/* The writable spans precede all read-only spans. Empty spans are ignored.
 * Compare unsigned address differences, never one-past addresses. */
typedef struct { const void *base; size_t bytes; } mlc_span;
#define MLC_CHECK(a, writes) mlc_check((a), sizeof(a)/sizeof(*(a)), (writes))
#define MLC_BYTES(n) ((n)*sizeof(float))

static inline int mlc_check(const mlc_span *a, size_t count, size_t writes) {
    for (size_t i=0;i<count;++i) {
        if (!a[i].bytes) continue;
        const uintptr_t x=(uintptr_t)a[i].base;
        if (!a[i].base) return MLC_INVALID;
        if (a[i].bytes-1>UINTPTR_MAX-x) return MLC_OVERFLOW;
        for (size_t j=0;j<i && j<writes;++j) {
            if (!a[j].bytes) continue;
            const uintptr_t y=(uintptr_t)a[j].base;
            if (x>=y ? x-y<a[j].bytes : y-x<a[i].bytes) return MLC_INVALID;
        }
    }
    return MLC_OK;
}

static inline float mlc_sigmoid(float x) { return 1.f/(1.f+expf(-x)); }

static inline void mlc_add(float *restrict dest, const float *src, float k, size_t n) {
    for (size_t i=0;i<n;++i) dest[i]+=src[i]*k;
}

static inline float mlc_dot(float z, const float *a, const float *b, size_t n) {
    for (size_t k=0;k<n;++k) z+=a[k]*b[k];
    return z;
}

static inline void mlc_mv(size_t rows, size_t cols, const float *w,
    const float *b, const float *x, float *restrict y, unsigned bias_last) {
    size_t i=0;
#ifdef MLC_SSE2
    /* Use independent output lanes to retain the summation order. */
    for (;i+4<=rows;i+=4) {
        const __m128 bias=b ? _mm_loadu_ps(b+i):_mm_setzero_ps();
        __m128 z=bias_last ? _mm_setzero_ps():bias;
        size_t j=0;
        for (;j+4<=cols;j+=4) {
            const float *p=w+i*cols+j;
            __m128 q=_mm_loadu_ps(p),r=_mm_loadu_ps(p+cols);
            __m128 s=_mm_loadu_ps(p+2*cols),t=_mm_loadu_ps(p+3*cols);
            _MM_TRANSPOSE4_PS(q,r,s,t);
            z=_mm_add_ps(z,_mm_mul_ps(q,_mm_set1_ps(x[j])));
            z=_mm_add_ps(z,_mm_mul_ps(r,_mm_set1_ps(x[j+1])));
            z=_mm_add_ps(z,_mm_mul_ps(s,_mm_set1_ps(x[j+2])));
            z=_mm_add_ps(z,_mm_mul_ps(t,_mm_set1_ps(x[j+3])));
        }
        for (;j<cols;++j) {
            const float *p=w+i*cols+j;
            const __m128 q=_mm_set_ps(p[3*cols],p[2*cols],p[cols],p[0]);
            z=_mm_add_ps(z,_mm_mul_ps(q,_mm_set1_ps(x[j])));
        }
        _mm_storeu_ps(y+i,bias_last ? _mm_add_ps(z,bias):z);
    }
#endif
    for (;i<rows;++i) {
        const float bias=b ? b[i]:0.f;
        float z=mlc_dot(bias_last ? 0.f:bias,w+i*cols,x,cols);
        y[i]=bias_last ? z+bias:z;
    }
}
#endif
