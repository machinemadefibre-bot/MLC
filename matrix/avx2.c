#include "kernel.h"
#include <immintrin.h>
#include <string.h>

#define LANES 8
#define V __m256
#define LOAD _mm256_loadu_ps
#define STORE _mm256_storeu_ps
#define ZERO _mm256_setzero_ps
#define BROADCAST _mm256_broadcast_ss
#define PLUS _mm256_add_ps
#define MADD(x,y,z) _mm256_fmadd_ps(x,y,z)
#define ENTRY mlc_avx2_f32
#define T float
#define FN(x) x##_f32

static inline float reduce_f32(__m256 v) {
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v,1));
    t = _mm_add_ps(t, _mm_movehl_ps(t,t));
    return _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t,t,1)));
}
static inline __m256i mask_f32(size_t len) {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32((int)len), _mm256_setr_epi32(0,1,2,3,4,5,6,7));
}
#define TAIL(p,len) _mm256_maskload_ps(p,mask_f32(len))
#define PUT_TAIL(p,len,x) _mm256_maskstore_ps(p,mask_f32(len),x)
#include "vector.h"

#define LANES 4
#define V __m256d
#define LOAD _mm256_loadu_pd
#define STORE _mm256_storeu_pd
#define ZERO _mm256_setzero_pd
#define BROADCAST _mm256_broadcast_sd
#define PLUS _mm256_add_pd
#define MADD(x,y,z) _mm256_fmadd_pd(x,y,z)
#define ENTRY mlc_avx2_f64
#define T double
#define FN(x) x##_f64

static inline double reduce_f64(__m256d v) {
    __m128d t = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v,1));
    return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t,t)));
}
static inline __m256i mask_f64(size_t len) {
    return _mm256_cmpgt_epi64(_mm256_set1_epi64x((int)len), _mm256_setr_epi64x(0,1,2,3));
}
#define TAIL(p,len) _mm256_maskload_pd(p,mask_f64(len))
#define PUT_TAIL(p,len,x) _mm256_maskstore_pd(p,mask_f64(len),x)
#include "vector.h"
