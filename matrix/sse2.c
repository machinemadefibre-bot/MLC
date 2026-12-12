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
#include "vector.h"
