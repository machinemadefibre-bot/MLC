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
#if defined(MLC_SSE2) && defined(__GNUC__)
# include <immintrin.h>
# define MLC_AVX __attribute__((target("avx")))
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

#ifdef MLC_AVX
static inline MLC_AVX void mlc_transpose8(__m256 *q, const __m256 *p) {
    __m256 a=_mm256_unpacklo_ps(p[0],p[1]),b=_mm256_unpackhi_ps(p[0],p[1]);
    __m256 c=_mm256_unpacklo_ps(p[2],p[3]),d=_mm256_unpackhi_ps(p[2],p[3]);
    q[0]=_mm256_shuffle_ps(a,c,0x44);
    q[1]=_mm256_shuffle_ps(a,c,0xee);
    q[2]=_mm256_shuffle_ps(b,d,0x44);
    q[3]=_mm256_shuffle_ps(b,d,0xee);
}

static inline MLC_AVX void mlc_columns8(__m256 *q, const float *p, size_t stride) {
    __m256 rows[4];
    for (size_t i=0;i<4;++i)
        rows[i]=_mm256_loadu2_m128(p+(i+4)*stride,p+i*stride);
    mlc_transpose8(q,rows);
}

/* Transpose two independent 4x4 groups per register. A lane holds one
 * output row, so additions remain in input order on every ISA. */
static inline MLC_AVX size_t mlc_project8(size_t rows, size_t k, const float *w,
        const float *bias, const float *x, float *y, unsigned last) {
    size_t i=0;
    for (;i+8<=rows;i+=8) {
        __m256 b=bias ? _mm256_loadu_ps(bias+i) : _mm256_setzero_ps();
        __m256 z=last ? _mm256_setzero_ps():b;
        size_t j=0;
        for (;j+4<=k;j+=4) {
            __m256 q[4];
            mlc_columns8(q,w+i*k+j,k);
            for (size_t t=0;t<4;++t) z+=q[t]*x[j+t];
        }
        for (;j<k;++j) {
            const float *p=w+i*k+j;
            z+=_mm256_set_ps(p[7*k],p[6*k],p[5*k],p[4*k],p[3*k],p[2*k],p[k],p[0])*x[j];
        }
        if (last) z=_mm256_add_ps(z,b);
        _mm256_storeu_ps(y+i,z);
    }
    return i;
}
#endif

static inline void mlc_mv(size_t rows, size_t cols, const float *w,
    const float *b, const float *x, float *restrict y, unsigned bias_last) {
    size_t i=0;
#ifdef MLC_AVX
    if (rows>=8 && cols>=4 && __builtin_cpu_supports("avx"))
        i=mlc_project8(rows,cols,w,b,x,y,bias_last);
#endif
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
