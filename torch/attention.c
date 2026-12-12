#include "attention.h"
#include "mlc_matrix.h"
#include <math.h>
#include <string.h>

/* Tile only the query axis. Each softmax sees every visible key, while
 * scratch is independent of batch, heads and the number of query tiles. */
enum { TILE = 64 };

static size_t extent(mlc_attention_tensor x, size_t from_end) {
    return x.rank < from_end ? 1 : x.dims[x.rank - from_end];
}

static int mismatch(size_t a, size_t b) {
    return a && b && a != b;
}

static int broadcast(size_t *d, size_t x) {
    if (x == 1) return 1;
    if (*d != 1 && mismatch(*d, x)) return 0;
    if (*d == 1 || x) *d = x;
    return 1;
}

int mlc_attention_shape(const mlc_attention *a, size_t *dims, size_t *scratch) {
    if (!a || !dims || !scratch || mlc_dropout_mode(a->dropout) == MLC_BAD_PROBABILITY)
        return MLC_INVALID;
    const mlc_attention_tensor inputs[] = {a->q, a->k, a->v, a->mask};
    size_t rank = a->y.rank, max_rank = 0;
    int dynamic = 0;
    if (rank > SIZE_MAX / sizeof(size_t)) return MLC_OVERFLOW;
    for (size_t i = 0; i < 4; ++i) {
        mlc_attention_tensor x = inputs[i];
        if (x.rank > rank || (x.rank && !x.dims) || (i < 3 && x.rank < 2))
            return MLC_INVALID;
        if (i < 3 && x.rank > max_rank) max_rank = x.rank;
        /* Scratch is indexed by query and key positions, independently
         * of the Q/K contraction width. A zero-width inner product is
         * defined by the matrix kernel and leaves mask handling intact. */
        size_t axes = x.rank - (i < 2);
        for (size_t j = 0; j < axes; ++j) dynamic |= x.dims[j] == 0;
    }
    size_t l = extent(a->q, 2), s = extent(a->k, 2);
    if (rank != max_rank || mismatch(extent(a->q, 1), extent(a->k, 1)) ||
        mismatch(s, extent(a->v, 2))) return MLC_INVALID;
    if (!s) s = extent(a->v, 2);
    dims[rank-1] = extent(a->v, 1);
    dims[rank-2] = l;
    for (size_t axis = 3; axis <= rank; ++axis) {
        size_t q = extent(a->q, axis), k = extent(a->k, axis), v = extent(a->v, axis);
        if (axis == 3 && a->gqa) {
            size_t heads = k ? k : v;
            if (mismatch(k, v) || (heads && q % heads)) return MLC_INVALID;
        } else if (!broadcast(&q, k) || !broadcast(&q, v)) return MLC_INVALID;
        dims[rank-axis] = q;
    }
    for (size_t axis = 1; axis <= a->mask.rank; ++axis) {
        size_t x = extent(a->mask, axis);
        if (x != 1 && mismatch(x, axis == 1 ? s : dims[rank-axis])) return MLC_INVALID;
    }
    *scratch = 0;
    if (dynamic || extent(a->q,1) != extent(a->k,1)) return MLC_OK;
    const size_t limit = SIZE_MAX / sizeof(float);
    size_t rows = 1;
    for (size_t i = 0; i < rank-1; ++i) {
        if (dims[i] > limit / rows) return MLC_OVERFLOW;
        rows *= dims[i];
    }
    if (dims[rank-1] > limit / rows || s > SIZE_MAX / rows) return MLC_OVERFLOW;
    for (size_t i = 0; i < 4; ++i) {
        size_t n = 1;
        for (size_t j = 0; j < inputs[i].rank; ++j) {
            if (inputs[i].dims[j] > limit / n) return MLC_OVERFLOW;
            n *= inputs[i].dims[j];
        }
    }
    size_t tiles = l < TILE ? l : TILE;
    size_t keys = a->causal && s > l ? l : s;
    if (keys > limit / (2 * tiles)) return MLC_OVERFLOW;
    *scratch = 2 * tiles * keys;
    return MLC_OK;
}

/* Convert a flattened output batch/head index to a dense input offset.
 * A singleton repeats across the entire axis. In GQA consecutive query
 * heads share one key/value head, with no replicated K or V storage. */
static size_t offset(mlc_attention_tensor x, mlc_attention_tensor y, size_t batch) {
    size_t step = extent(x, 1) * extent(x, 2), base = 0;
    for (size_t axis = 3; axis <= x.rank; ++axis) {
        size_t n = extent(x, axis), width = extent(y, axis);
        if (n > 1) base += ((batch % width) / (width / n)) * step;
        batch /= width;
        step *= n;
    }
    return base;
}

static void normalize(float *p, size_t cols, size_t active, float scale,
                      const float *mask, size_t stride, int boolean) {
    for (size_t j = 0; j < active; ++j) p[j] *= scale;
    if (mask) {
        if (boolean) {
            for (size_t j = 0; j < active; ++j) if (!mask[j*stride]) p[j] = -INFINITY;
        } else {
            for (size_t j = 0; j < active; ++j) p[j] += mask[j*stride];
        }
    }
    float peak = p[0];
    for (size_t j = 1; j < active; ++j) if (p[j] > peak) peak = p[j];
    if (peak == -INFINITY) {
        memset(p, 0, cols * sizeof *p);
        return;
    }
    double sum = 0;
    for (size_t j = 0; j < active; ++j) {
        p[j] = expf(p[j] - peak);
        sum += p[j];
    }
    float inv = (float)(1.0 / sum);
    for (size_t j = 0; j < active; ++j) p[j] *= inv;
    memset(p + active, 0, (cols-active) * sizeof *p);
}

/* Logical indices keep dropout independent of tiling, causal trimming
 * and which derivative buffers the graph actually requests. */
static void dropout(const mlc_attention *a, const float *src, float *dst,
                    size_t first, size_t rows, size_t cols, size_t s) {
    float gain = 1.0f / (1.0f - a->dropout);
    for (size_t i = 0; i < rows; ++i) {
        size_t index = (first+i)*s;
        for (size_t j = 0; j < cols; ++j)
            dst[j] = mlc_dropout_keep(a->key, index+j, a->dropout) ? src[j]*gain : 0;
        src += cols;
        dst += cols;
    }
}

void mlc_attention_run(const mlc_attention *descriptor, float *scratch, int reverse, unsigned threads) {
    /* A destination can overlap the descriptor. Keep one set of arguments
     * across all tiles, including recomputation in the reverse pass. */
    const mlc_attention call = *descriptor;
    const mlc_attention *a = &call;
    const size_t l = extent(a->q, 2), s = extent(a->k, 2);
    const size_t d = extent(a->q, 1), w = extent(a->v, 1);
    const size_t ms = extent(a->mask, 1) > 1;
    const size_t mr = extent(a->mask, 2) > 1 ? extent(a->mask, 1) : 0;
    const float scale = a->has_scale ? a->scale : 1.0f / sqrtf((float)(d ? d : 1));
    size_t batches = 1;
    for (size_t i = 0; i < a->y.rank-2; ++i) batches *= a->y.dims[i];
    int mode = mlc_dropout_mode(a->dropout);
    if (mode == MLC_FULL_DROPOUT) {
        if (!reverse) memset(a->y.data, 0, batches*l*w*sizeof(float));
        return;
    }
    for (size_t b = 0; b < batches; ++b) {
        size_t qb = offset(a->q, a->y, b), kb = offset(a->k, a->y, b);
        size_t vb = offset(a->v, a->y, b), mb = offset(a->mask, a->y, b);
        const float *k = a->k.data + kb, *v = a->v.data + vb;
        float *dm = a->mask.grad && !a->boolean ? a->mask.grad + mb : NULL;
        for (size_t t = 0; t < l; t += TILE) {
            size_t rows = l-t < TILE ? l-t : TILE;
            size_t cols = a->causal && t+rows < s ? t+rows : s;
            size_t first = b*l+t;
            const float *q = a->q.data + qb + t*d;
            float *p = scratch, *dp = p + rows*cols;
            mlc_matmul_f32(rows, cols, d, q, k, p, MLC_MAT_TRANS_B, threads);
            for (size_t i = 0; i < rows; ++i) {
                size_t n = a->causal && t+i+1 < cols ? t+i+1 : cols;
                const float *m = a->mask.rank ? a->mask.data + mb + (t+i)*mr : NULL;
                normalize(p+i*cols, cols, n, scale, m, ms, a->boolean);
            }
            if (!reverse) {
                if (mode == MLC_RANDOM_DROPOUT) dropout(a, p, p, first, rows, cols, s);
                mlc_matmul_f32(rows, w, cols, p, v, a->y.data + first*w, 0, threads);
                continue;
            }
            const float *dy = a->y.grad + first*w;
            if (a->v.grad) {
                if (mode == MLC_RANDOM_DROPOUT) dropout(a, p, dp, first, rows, cols, s);
                mlc_matmul_f32(cols, w, rows, mode == MLC_RANDOM_DROPOUT ? dp : p, dy, a->v.grad + vb,
                               MLC_MAT_TRANS_A | MLC_MAT_ADD, threads);
            }
            if (!a->q.grad && !a->k.grad && !dm) continue;
            mlc_matmul_f32(rows, cols, w, dy, v, dp, MLC_MAT_TRANS_B, threads);
            if (mode == MLC_RANDOM_DROPOUT) dropout(a, dp, dp, first, rows, cols, s);
            /* Apply the softmax Jacobian without materializing it. The
             * additive mask receives dScore before the QK scale factor. */
            for (size_t i = 0; i < rows; ++i) {
                float *r = p+i*cols, *dr = dp+i*cols;
                double dot = 0;
                for (size_t j = 0; j < cols; ++j) dot += (double)r[j]*dr[j];
                for (size_t j = 0; j < cols; ++j) dr[j] = r[j]*(dr[j] - (float)dot);
                if (dm)
                    for (size_t j = 0; j < cols; ++j) dm[(t+i)*mr + j*ms] += dr[j];
                for (size_t j = 0; j < cols; ++j) dr[j] *= scale;
            }
            if (a->q.grad)
                mlc_matmul_f32(rows, d, cols, dp, k, a->q.grad + qb + t*d, MLC_MAT_ADD, threads);
            if (a->k.grad)
                mlc_matmul_f32(cols, d, rows, dp, q, a->k.grad + kb,
                               MLC_MAT_TRANS_A | MLC_MAT_ADD, threads);
        }
    }
}
