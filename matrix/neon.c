#include "kernel.h"
#include <string.h>
#if defined(_MSC_VER) && !defined(__clang__)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif

#define LANES 4
#define V float32x4_t
#define LOAD vld1q_f32
#define STORE vst1q_f32
#define ZERO() vdupq_n_f32(0.0f)
#define BROADCAST vld1q_dup_f32
#define PLUS vaddq_f32
#define MADD(x,y,z) vfmaq_f32(z,x,y)
#define ENTRY mlc_neon_f32
#define T float
#define FN(x) x##_f32
#define reduce_f32 vaddvq_f32
#include "vector.h"

#define LANES 2
#define V float64x2_t
#define LOAD vld1q_f64
#define STORE vst1q_f64
#define ZERO() vdupq_n_f64(0.0)
#define BROADCAST vld1q_dup_f64
#define PLUS vaddq_f64
#define MADD(x,y,z) vfmaq_f64(z,x,y)
#define ENTRY mlc_neon_f64
#define T double
#define FN(x) x##_f64
#define reduce_f64 vaddvq_f64
#include "vector.h"
