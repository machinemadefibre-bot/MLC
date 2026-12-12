#include "kernel.h"
#include <emmintrin.h>
#include <string.h>

#define LANES 4
#define V __m128
#define LOAD _mm_loadu_ps
#define STORE _mm_storeu_ps
#define ZERO _mm_setzero_ps
#define BROADCAST _mm_load1_ps
#define PLUS _mm_add_ps
#define MADD(x,y,z) _mm_add_ps(_mm_mul_ps(x,y),z)
#define ENTRY mlc_sse2_f32
#define T float
#define FN(x) x##_f32

static inline float reduce_f32(__m128 v) {
    __m128 t = _mm_add_ps(v, _mm_movehl_ps(v,v));
    return _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t,t,1)));
}
static inline __m128 tail_f32(const float *p, size_t len) {
    if (len == 4) return _mm_loadu_ps(p);
    if (len == 1) return _mm_load_ss(p);
    __m128 t = _mm_setzero_ps();
    memcpy(&t,p,2*sizeof(float));
    if (len & 1u) t = _mm_movelh_ps(t,_mm_load_ss(p+2));
    return t;
}
static inline void put_tail_f32(float *p, size_t len, __m128 x) {
    if (len == 4) _mm_storeu_ps(p,x);
    else if (len == 1) _mm_store_ss(p,x);
    else {
        memcpy(p,&x,2*sizeof(float));
        if (len & 1u) _mm_store_ss(p+2,_mm_movehl_ps(x,x));
    }
}
#define TAIL tail_f32
#define PUT_TAIL put_tail_f32
#include "vector.h"

#define LANES 2
#define V __m128d
#define LOAD _mm_loadu_pd
#define STORE _mm_storeu_pd
#define ZERO _mm_setzero_pd
#define BROADCAST _mm_load1_pd
#define PLUS _mm_add_pd
#define MADD(x,y,z) _mm_add_pd(_mm_mul_pd(x,y),z)
#define ENTRY mlc_sse2_f64
#define T double
#define FN(x) x##_f64

static inline double reduce_f64(__m128d v) {
    return _mm_cvtsd_f64(_mm_add_sd(v, _mm_unpackhi_pd(v,v)));
}
static inline __m128d tail_f64(const double *p, size_t len) {
    return len == 2 ? _mm_loadu_pd(p) : _mm_load_sd(p);
}
static inline void put_tail_f64(double *p, size_t len, __m128d x) {
    if (len == 2) _mm_storeu_pd(p,x);
    else _mm_store_sd(p,x);
}
#define TAIL tail_f64
#define PUT_TAIL put_tail_f64
#include "vector.h"
