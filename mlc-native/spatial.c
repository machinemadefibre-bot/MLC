#include "internal.h"
#include <mlc_matrix.h>
#include <math.h>
#include <string.h>

/* An axis is measured in padded coordinates until clipping.  Keep the
 * kernel span and the padded image representable independently, even for
 * a ceil-mode last window that extends beyond the image. */
typedef struct {
    size_t input, output, kernel, stride, pad, dilation;
} axis;

static int extent(size_t input, size_t *out, const size_t *p, int pool, int ceil_mode) {
    size_t kernel = p[0], stride = p[2], pad = p[4], dilation = p[6];
    if (!kernel || !stride || !dilation || (pool && pad > kernel / 2))
        return MLC_INVALID;
    if (input > PTRDIFF_MAX || pad > (PTRDIFF_MAX - input) / 2 ||
        kernel - 1 > (PTRDIFF_MAX - 1) / dilation)
        return MLC_OVERFLOW;
    if (!input) {
        *out = 0;
        return MLC_OK;
    }
    size_t padded = input + 2*pad, span = 1 + (kernel - 1)*dilation;
    if (padded < span) {
        if (!ceil_mode || span - padded >= stride) return MLC_INVALID;
        *out = 1;
    } else {
        size_t diff = padded - span;
        *out = 1 + diff / stride;
        if (ceil_mode && diff % stride && *out <= (input + pad - 1) / stride)
            ++*out;
    }
    return MLC_OK;
}

int mlc_spatial_shape(mlc_view *v, size_t id, mlc_node n, mlc_attr attr) {
    const mlc_view *x = v + n.a;
    const size_t *p = attr.values;
    int conv = n.op == MLC_CONV2D, adaptive = n.op == MLC_ADAPTIVE_AVG_POOL2D;
    if (!p || attr.count != (adaptive ? 2u : 12u) ||
        (x->rank != 3 && x->rank != 4) || v[id].rank != x->rank)
        return MLC_INVALID;
    size_t channel = x->rank - 3;
    size_t *shape = v[id].dims;
    memcpy(shape, x->dims, (channel + 1)*sizeof(size_t));
    if (!adaptive) {
        if (!p[8] || p[9] > 1 || p[10] > 1 || (!conv && p[8] != 1) ||
            (conv && p[9]) || (n.op != MLC_AVG_POOL2D && p[11]) ||
            (n.op == MLC_AVG_POOL2D && (p[6] != 1 || p[7] != 1)))
            return MLC_INVALID;
        if (conv) {
            const size_t *w = v[n.b].dims;
            size_t groups = p[8], channels = shape[channel];
            if (v[n.b].rank != 4 || channels % groups || w[0] % groups ||
                (channels && w[1] && channels / groups != w[1]) ||
                (w[2] && w[2] != p[0]) || (w[3] && w[3] != p[1]))
                return MLC_INVALID;
            shape[channel] = w[0];
        }
    }
    for (size_t i = 0; i < 2; ++i) {
        size_t d = channel + 1 + i, input = x->dims[d];
        if (adaptive) {
            if (!p[i]) return MLC_INVALID;
            if (input > SIZE_MAX / p[i]) return MLC_OVERFLOW;
            shape[d] = p[i];
        } else {
            int status = extent(input, shape + d, p + i, !conv, (int)p[9]);
            if (status) return status;
        }
    }
    return MLC_OK;
}

/* Smallest index j for which start + j*step >= bound. */
static size_t skip(size_t start, size_t step, size_t bound) {
    return start >= bound ? 0 : 1 + (bound - start - 1) / step;
}

typedef struct { size_t first, count, padded; } window;

static window region(axis a, size_t pos) {
    if (!a.kernel) {
        size_t first = pos*a.input/a.output;
        size_t last = 1 + ((pos + 1)*a.input - 1)/a.output;
        return (window){first, last - first, last - first};
    }
    size_t start = pos*a.stride, remaining = a.input + 2*a.pad - start;
    size_t lo = skip(start, a.dilation, a.pad);
    size_t hi = skip(start, a.dilation, a.input + a.pad);
    if (hi > a.kernel) hi = a.kernel;
    size_t first = lo < hi ? start + lo*a.dilation - a.pad : 0;
    return (window){first, hi > lo ? hi - lo : 0, remaining < a.kernel ? remaining : a.kernel};
}

/* Scan one tap across contiguous output columns. The bounded row tile
 * avoids materializing an image of indices. Recompute winners in reverse,
 * retaining the first tied maximum and the last NaN. */
static void max_pool(mlc_view *x, mlc_view *y, axis h, axis w, int reverse) {
    enum { TILE = 128 };
    size_t winner[TILE];
    size_t plane = h.input*w.input, out = 0;
    for (size_t base = 0; base < x->count; base += plane) {
        for (size_t i = 0; i < h.output; ++i) {
            window rows = region(h, i);
            for (size_t col = 0; col < w.output; col += TILE) {
                size_t width = w.output - col < TILE ? w.output - col : TILE;
                float *best = y->data + out;
                if (reverse) memset(winner, 0xff, width*sizeof(size_t));
                else for (size_t j = 0; j < width; ++j) best[j] = -INFINITY;
                for (size_t r = 0; r < rows.count; ++r) {
                    for (size_t k = 0; k < w.kernel; ++k) {
                        size_t left = col*w.stride + k*w.dilation;
                        size_t lo = skip(left, w.stride, w.pad);
                        size_t hi = skip(left, w.stride, w.input + w.pad);
                        if (hi > width) hi = width;
                        if (lo >= hi) continue;
                        size_t offset = base + (rows.first + r*h.dilation)*w.input +
                                        (left + lo*w.stride - w.pad);
                        const float *src = x->data + offset;
                        for (size_t j = lo; j < hi; ++j) {
                            size_t u = (j - lo)*w.stride;
                            float a = src[u];
                            if (reverse) {
                                int take = ((a == best[j]) & (winner[j] == SIZE_MAX)) | (isnan(a) != 0);
                                winner[j] = take ? offset + u : winner[j];
                            } else {
                                best[j] = a > best[j] || isnan(a) ? a : best[j];
                            }
                        }
                    }
                }
                if (reverse) for (size_t j = 0; j < width; ++j)
                    if (winner[j] != SIZE_MAX) x->grad[winner[j]] += y->grad[out + j];
                out += width;
            }
        }
    }
}

static void avg_pool(mlc_view *x, mlc_view *y, axis h, axis w,
                     size_t divisor, int include_pad, int reverse) {
    size_t plane = h.input*w.input, out = 0;
    for (size_t base = 0; base < x->count; base += plane) {
        for (size_t i = 0; i < h.output; ++i) {
            window rows = region(h, i);
            for (size_t j = 0; j < w.output; ++j, ++out) {
                window cols = region(w, j);
                size_t first = base + rows.first*w.input + cols.first;
                float scale = divisor ? (float)divisor : include_pad ?
                    (float)rows.padded * (float)cols.padded : (float)rows.count * (float)cols.count;
                if (!reverse) {
                    float sum = 0;
                    for (size_t r = 0; r < rows.count; ++r) {
                        const float *src = x->data + first + r*w.input;
                        for (size_t c = 0; c < cols.count; ++c) sum += src[c];
                    }
                    y->data[out] = sum / scale;
                } else {
                    float g = y->grad[out] / scale;
                    for (size_t r = 0; r < rows.count; ++r) {
                        float *dst = x->grad + first + r*w.input;
                        for (size_t c = 0; c < cols.count; ++c) dst[c] += g;
                    }
                }
            }
        }
    }
}

static int pointwise(const size_t *p) {
    return p[0] == 1 && p[1] == 1 && p[2] == 1 && p[3] == 1 && !p[4] && !p[5];
}

size_t mlc_spatial_scratch(const mlc_view *v, size_t id, mlc_node n, mlc_attr attr) {
    if (n.op != MLC_CONV2D || pointwise(attr.values)) return 0;
    size_t rows = v[n.b].dims[0];
    if (rows <= attr.values[8] || !v[id].count) return 0;
    size_t depth = v[n.b].count / rows, pixels = v[id].strides[v[id].rank - 3];
    return depth <= PTRDIFF_MAX / sizeof(float) / pixels ? depth*pixels : 0;
}

/* Traverse a kernel tap over its rectangle of valid output positions.
 * Reuse the same offsets for im2col and its transpose. When the group
 * has a single filter, avoid a full copy by applying each tap directly. */
enum tap_op { LOWER, FOLD, APPLY, ADJOINT };

static void taps(axis h, axis w, size_t depth, float *image, float *grid,
                 enum tap_op op, const float *weight, const float *input, float *dw) {
    size_t pixels = h.output*w.output, area = h.kernel*w.kernel;
    if (op == LOWER) memset(grid, 0, depth*pixels*sizeof(float));
    if (op == APPLY) memset(grid, 0, pixels*sizeof(float));
    for (size_t k = 0; k < depth; ++k) {
        size_t top = (k % area / w.kernel)*h.dilation, left = (k % w.kernel)*w.dilation;
        size_t r0 = skip(top, h.stride, h.pad), r1 = skip(top, h.stride, h.input + h.pad);
        size_t c0 = skip(left, w.stride, w.pad), c1 = skip(left, w.stride, w.input + w.pad);
        if (r1 > h.output) r1 = h.output;
        if (c1 > w.output) c1 = w.output;
        if (c0 >= c1 || r0 >= r1) continue;
        size_t count = c1 - c0;
        size_t origin = (k / area)*h.input*w.input + (left + c0*w.stride - w.pad);
        size_t panel = op == LOWER || op == FOLD ? k*pixels : 0;
        float dot = 0;
        for (size_t r = r0; r < r1; ++r) {
            size_t offset = origin + (top + r*h.stride - h.pad)*w.input;
            float *im = image + offset, *row = grid + panel + r*w.output + c0;
            if (op == LOWER) {
                if (w.stride == 1) memcpy(row, im, count*sizeof(float));
                else for (size_t j = 0; j < count; ++j) row[j] = im[j*w.stride];
            } else if (op == FOLD) {
                for (size_t j = 0; j < count; ++j) im[j*w.stride] += row[j];
            } else if (op == APPLY) {
                for (size_t j = 0; j < count; ++j) row[j] += im[j*w.stride]*weight[k];
            } else {
                for (size_t j = 0; j < count; ++j) {
                    dot += input[offset + j*w.stride]*row[j];
                    im[j*w.stride] += weight[k]*row[j];
                }
            }
        }
        if (op == ADJOINT) dw[k] += dot;
    }
}

static void convolution(mlc_view *x, mlc_view *b, mlc_view *y, axis h, axis w,
                        size_t groups, int direct, int reverse, unsigned threads, float *columns) {
    size_t pixels = h.output*w.output, rows = b->dims[0]/groups, depth = b->strides[0];
    size_t in = b->dims[1]*h.input*w.input, out = rows*pixels;
    for (size_t g = 0; g < y->count/out; ++g) {
        size_t ix = g*in, iw = (g%groups)*rows*depth, iy = g*out;
        float *input = x->data + ix, *weight = b->data + iw;
        if (!direct && !columns) {
            for (size_t r = 0; r < rows; ++r) {
                if (reverse)
                    taps(h, w, depth, x->grad + ix, y->grad + iy + r*pixels,
                         ADJOINT, weight + r*depth, input, b->grad + iw + r*depth);
                else
                    taps(h, w, depth, input, y->data + iy + r*pixels,
                         APPLY, weight + r*depth, NULL, NULL);
            }
            continue;
        }
        float *panel = direct ? input : columns;
        if (!direct) taps(h, w, depth, input, panel, LOWER, NULL, NULL, NULL);
        if (!reverse) {
            mlc_matmul_f32(rows, pixels, depth, weight, panel, y->data + iy, 0, threads);
        } else {
            /* Y = W P, dW += dY P^T. The panel is now dead, reuse it for
             * dP = W^T dY. For a 1x1 identity mapping dP accumulates into dX. */
            const float *dy = y->grad + iy;
            mlc_matmul_f32(rows, depth, pixels, dy, panel, b->grad + iw,
                           MLC_MAT_TRANS_B | MLC_MAT_ADD, threads);
            mlc_matmul_f32(depth, pixels, rows, weight, dy, direct ? x->grad + ix : panel,
                           MLC_MAT_TRANS_A | (direct ? MLC_MAT_ADD : 0), threads);
            if (!direct) taps(h, w, depth, x->grad + ix, panel, FOLD, NULL, NULL, NULL);
        }
    }
}

void mlc_spatial_execute(mlc_view *v, size_t id, mlc_node n, mlc_attr attr,
                         int reverse, unsigned threads, float *scratch) {
    mlc_view *x = v + n.a, *y = v + id;
    const size_t *p = attr.values;
    int adaptive = n.op == MLC_ADAPTIVE_AVG_POOL2D;
    axis d[2];
    for (size_t i = 0; i < 2; ++i) {
        size_t k = x->rank - 2 + i;
        d[i] = (axis){x->dims[k], y->dims[k], adaptive ? 0 : p[i],
                      adaptive ? 1 : p[i+2], adaptive ? 0 : p[i+4], adaptive ? 1 : p[i+6]};
    }
    if (n.op == MLC_CONV2D)
        convolution(x, v + n.b, y, d[0], d[1], p[8], pointwise(p), reverse, threads,
                    mlc_spatial_scratch(v, id, n, attr) ? scratch : NULL);
    else if (n.op == MLC_MAX_POOL2D)
        max_pool(x, y, d[0], d[1], reverse);
    else
        avg_pool(x, y, d[0], d[1], adaptive ? 0 : p[11],
                 !adaptive && p[10], reverse);
}
