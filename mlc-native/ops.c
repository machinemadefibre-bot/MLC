#include "internal.h"
#include <mlc_matrix.h>
#include <math.h>
#include <string.h>

/* All kernels use [batch, rows, columns] with leading singleton axes for
 * matrices, vectors and scalars. Strides are measured in elements. */
static int broadcast(size_t a, size_t b, size_t *result) {
    if (a == b || b == 1) *result = a;
    else if (a == 1) *result = b;
    else if (!a || !b) *result = a + b;
    else return MLC_INVALID;
    return MLC_OK;
}

int mlc_infer_shape(mlc_view *v, size_t id, mlc_node n) {
    mlc_view *y = v + id;
    y->dtype = MLC_F32;
    y->device = MLC_CPU;
    if (n.op <= MLC_PARAMETER) {
        if (n.op == MLC_PARAMETER && !n.a) return MLC_INVALID;
        y->shape[0] = n.a;
        y->shape[1] = n.b;
        y->shape[2] = n.c;
    } else {
        const size_t *a = v[n.a].shape, *b = v[n.b].shape;
        if (n.op == MLC_MATMUL || n.op == MLC_AFFINE) {
            int affine = n.op == MLC_AFFINE;
            if (a[2] != b[affine ? 2 : 1]) return MLC_INVALID;
            if (broadcast(a[0], b[0], y->shape)) return MLC_INVALID;
            y->shape[1] = a[1];
            y->shape[2] = b[affine ? 1 : 2];
            if (affine) {
                const size_t bias[] = {1, 1, y->shape[2]};
                if (memcmp(bias, v[n.c].shape, sizeof bias)) return MLC_INVALID;
            }
        } else if (n.op == MLC_ADD || n.op == MLC_MUL || n.op == MLC_SUB) {
            for (unsigned j = 0; j < 3; ++j)
                if (broadcast(a[j], b[j], &y->shape[j])) return MLC_INVALID;
        } else if (n.op == MLC_MSE || n.op == MLC_SUM || n.op == MLC_MEAN) {
            if (n.op == MLC_MSE &&
                ((a[0] && b[0] && a[0] != b[0]) || a[1] != b[1] || a[2] != b[2]))
                return MLC_INVALID;
            y->shape[0] = y->shape[1] = y->shape[2] = 1;
        } else {
            memcpy(y->shape, a, sizeof y->shape);
        }
    }
    y->count = 1;
    for (unsigned j = 3; j-- > 0;) {
        if (j && !y->shape[j]) return MLC_INVALID;
        if (y->shape[j] > SIZE_MAX / sizeof(float) / y->count) return MLC_OVERFLOW;
        y->stride[j] = y->count;
        y->count *= y->shape[j];
    }
    return MLC_OK;
}

static size_t step(const mlc_view *t, unsigned axis) {
    return t->shape[axis] == 1 ? 0 : t->stride[axis];
}

/* A broadcasted input has zero step on its shared axes. Its adjoint
 * therefore reduces along exactly those axes, also for repeated operands. */
static void pointwise(mlc_view *a, mlc_view *b, mlc_view *y, size_t op, int rev) {
    const size_t ax = step(a, 2), bx = step(b, 2);
    size_t z = 0;
    for (size_t p = 0; p < y->shape[0]; ++p) {
        for (size_t r = 0; r < y->shape[1]; ++r) {
            size_t i = p * step(a, 0) + r * step(a, 1);
            size_t j = p * step(b, 0) + r * step(b, 1);
            for (size_t c = 0; c < y->shape[2]; ++c, ++z, i += ax, j += bx) {
                if (op == MLC_MUL) {
                    if (rev) {
                        a->grad[i] += y->grad[z] * b->data[j];
                        b->grad[j] += y->grad[z] * a->data[i];
                    } else y->data[z] = a->data[i] * b->data[j];
                } else if (rev) {
                    a->grad[i] += y->grad[z];
                    b->grad[j] += op == MLC_SUB ? -y->grad[z] : y->grad[z];
                } else y->data[z] = a->data[i] + (op == MLC_SUB ? -b->data[j] : b->data[j]);
            }
        }
    }
}

/* Each GEMM has valid flags, positive checked dimensions and a distinct
 * destination by construction. ADD preserves contributions from all uses
 * of the same matrix, including batch broadcasts. */
static void product(mlc_view *a, mlc_view *b, mlc_view *bias, mlc_view *y,
                    int rev, unsigned threads) {
    const size_t m = y->shape[1], n = y->shape[2], k = a->shape[2];
    for (size_t p = 0; p < y->shape[0]; ++p) {
        size_t i = p * step(a, 0), j = p * step(b, 0), z = p * y->stride[0];
        if (!rev) {
            mlc_matmul_f32(m, n, k, a->data + i, b->data + j, y->data + z,
                           bias ? MLC_MAT_TRANS_B : 0, threads);
        } else {
            const float *dy = y->grad + z;
            mlc_matmul_f32(m, k, n, dy, b->data + j, a->grad + i,
                           MLC_MAT_ADD | (bias ? 0 : MLC_MAT_TRANS_B), threads);
            if (bias)
                mlc_matmul_f32(n, k, m, dy, a->data + i, b->grad + j,
                               MLC_MAT_ADD | MLC_MAT_TRANS_A, threads);
            else
                mlc_matmul_f32(k, n, m, a->data + i, dy, b->grad + j,
                               MLC_MAT_ADD | MLC_MAT_TRANS_A, threads);
        }
    }
    if (bias) {
        for (size_t r = 0; r < y->count; r += n)
            for (size_t c = 0; c < n; ++c)
                if (rev) bias->grad[c] += y->grad[r + c];
                else y->data[r + c] += bias->data[c];
    }
}

static void reduce(mlc_view *a, mlc_view *b, mlc_view *y, size_t op, int rev) {
    const double divisor = op == MLC_SUM ? 1.0 : (double)a->count;
    const double scale = rev ? y->grad[0] / divisor : 0;
    double sum = 0;
    for (size_t i = 0; i < a->count; ++i) {
        if (op == MLC_MSE) {
            double diff = (double)a->data[i] - b->data[i];
            if (rev) {
                float grad = (float)(diff * (2.0 * scale));
                a->grad[i] += grad;
                b->grad[i] -= grad;
            } else sum += diff * diff;
        } else if (rev) a->grad[i] += (float)scale;
        else sum += a->data[i];
    }
    if (!rev) y->data[0] = (float)(sum / divisor);
}

void mlc_execute_cpu(mlc_view *v, size_t id, mlc_node n, int rev, unsigned threads) {
    if (n.op <= MLC_PARAMETER) return;
    mlc_view *a = v + n.a, *b = v + n.b, *y = v + id;
    if (n.op == MLC_MATMUL || n.op == MLC_AFFINE)
        product(a, b, n.op == MLC_AFFINE ? v + n.c : NULL, y, rev, threads);
    else if (n.op == MLC_ADD || n.op == MLC_MUL || n.op == MLC_SUB)
        pointwise(a, b, y, n.op, rev);
    else if (n.op == MLC_MSE || n.op == MLC_SUM || n.op == MLC_MEAN)
        reduce(a, b, y, n.op, rev);
    else if (n.op == MLC_TANH) {
        for (size_t i = 0; i < y->count; ++i)
            if (rev) a->grad[i] += y->grad[i] * (1 - y->data[i] * y->data[i]);
            else y->data[i] = tanhf(a->data[i]);
    } else {
        for (size_t i = 0; i < y->count; ++i) {
            float s = 1 / (1 + expf(-a->data[i]));
            if (rev) a->grad[i] += y->grad[i] * (s + y->data[i] * (1 - s));
            else y->data[i] = a->data[i] * s;
        }
    }
}
