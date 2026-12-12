#ifndef MLC_H
#define MLC_H

#include <stddef.h>
#include <stdint.h>

#define MLC_VERSION_MAJOR 1
#define MLC_VERSION_MINOR 2
#define MLC_VERSION_PATCH 0
#define MLC_VERSION "1.2.0"
#define MLC_ABI_VERSION 1

#if defined(_WIN32) && defined(MLC_SHARED)
# if defined(MLC_EXPORTS)
#  define MLC_API __declspec(dllexport)
# else
#  define MLC_API __declspec(dllimport)
# endif
#elif defined(__GNUC__) && defined(MLC_SHARED)
# define MLC_API __attribute__((visibility("default")))
#else
# define MLC_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Buffers are caller-owned, contiguous and borrowed only during the call.
 * Sizes are in elements unless specified. Each writable range must be
 * disjoint from other ranges unless an in-place operation is documented.
 * All matrices are row-major. No operation allocates or starts threads. */
enum {
    MLC_OK = 0, MLC_DENSE = 0, MLC_STRIDED = 1,
    MLC_OVERFLOW = -1, MLC_SHORT = -2, MLC_INVALID = -3, MLC_NUMERIC = -4
};

MLC_API unsigned mlc_abi_version(void);
MLC_API const char *mlc_version(void);

/* Shape and stride have rank entries. Strides count elements, width,
 * offset, length, capacity and required count bytes. A null output queries
 * the layout and size without reading input. Rank zero denotes a scalar. */
MLC_API int mlc_tensor_gather(const uint8_t *input, size_t length, size_t offset,
    const size_t *shape, const size_t *stride, size_t rank, size_t width,
    uint8_t *output, size_t capacity, size_t *required);

MLC_API int mlc_normalize(size_t n, float *x, const float *mean, const float *scale);

/* The default is linear with bias included in the accumulator from the
 * start. BIAS_LAST adds it after the dot product. SILU_ALT evaluates the
 * SiLU derivative as sigmoid(x) + y*(1-sigmoid(x)) for matching rounding
 * with models trained with that expression. It includes SiLU activation. */
enum { MLC_LINEAR = 0, MLC_SILU = 1, MLC_SILU_ALT = 2, MLC_BIAS_LAST = 4 };
typedef struct {
    size_t inputs, outputs;
    const float *weights, *bias; /* [outputs,inputs], optional [outputs] */
    unsigned flags;
} mlc_dense;

/* Optional slope receives the derivative with respect to preactivation. */
MLC_API int mlc_dense_forward(const mlc_dense *layer, const float *x,
    float *y, float *slope);

/* Add to any selected gradients. Null slope means dy is pre-scaled.
 * x is needed only if dw is requested. dx, dw and db may be null. */
MLC_API int mlc_dense_backward(const mlc_dense *layer, const float *x,
    const float *dy, const float *slope, float *dx, float *dw, float *db);

/* Reset, update, new gates. The reset gate includes the recurrent bias.
 * wi[3*state,inputs], wh[3*state,state], bi[3*state], bh[3*state]. */
typedef struct {
    size_t inputs, state;
    const float *wi, *wh, *bi, *bh;
} mlc_gru;

MLC_API int mlc_gru_trace_size(size_t steps, size_t state, size_t *elements);

/* x[steps,inputs]. Null initial means zeros. The last state floats of the
 * required trace hold the output. Capacity is a count of floats. */
MLC_API int mlc_gru_forward(const mlc_gru *layer, size_t steps, const float *x,
    const float *initial, float *trace, size_t capacity);

/* Consume trace, replace dh with the initial-state gradient and add to
 * dwi, dwh, dbi and dbh with the same shapes as the parameters.
 * dx[steps,inputs] is optional and receives additive gradients as well. */
MLC_API int mlc_gru_backward(const mlc_gru *layer, size_t steps, const float *x,
    float *trace, size_t capacity, float *dh, float *dwi, float *dwh,
    float *dbi, float *dbh, float *dx);

/* Unit-threshold Huber. Nonfinite targets are masked. loss is the sum,
 * gradient is divided by divisor and may overwrite prediction. */
MLC_API int mlc_huber(size_t n, const float *prediction, const float *target,
    float divisor, float *gradient, float *loss);

/* Weighted 1-cos(atan2(y[0], y[1])-target), target in radians.
 * The default uses double-precision unit vectors and squared chord length.
 * The f32 variant reproduces atan2f, sinf and 1-cosf rounding. For very
 * small angles that subtraction can round the loss to zero. */
MLC_API int mlc_angle_loss(const float y[2], float target, float weight,
    float gradient[2], float *loss);
MLC_API int mlc_angle_loss_f32(const float y[2], float target, float weight,
    float gradient[2], float *loss);

/* MIXED uses double arithmetic around float moments. LERP computes the
 * first moment as m += (g - m)*(1-beta1). Defaults to float arithmetic.
 * The two rounding modes are mutually exclusive. COMPLEMENTS lets callers
 * specify (1-beta1, 1-beta2) directly in the corresponding fields so their
 * exact representation is preserved when weighting the new gradient. */
enum { MLC_ADAMW_FLOAT = 0, MLC_ADAMW_MIXED = 1, MLC_ADAMW_LERP = 2,
       MLC_ADAMW_COMPLEMENTS = 4 };
typedef struct {
    double lr, beta1, beta2, epsilon, decay;
    unsigned flags;
} mlc_adamw_config;

/* step is the one-based update number. Pass maximum for AMSGrad, otherwise
 * null. gradient is read without modification. All arrays have n floats.
 * Failure leaves all arrays unchanged. After correcting the input or scale
 * retry with the same step. */
MLC_API int mlc_adamw(const mlc_adamw_config *config, double step,
    double grad_scale, size_t n, float *weights, float *first, float *second,
    float *maximum, const float *gradient);

#ifdef __cplusplus
}
#endif
#endif
