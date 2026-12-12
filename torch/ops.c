#include "graph_internal.h"
#include "mlc_matrix.h"
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Each supported overload is named explicitly. In particular, training
 * variants with mutable state cannot silently turn into inference nodes. */
enum operation {
    COPY, DROPOUT, RELU, LEAKY, GELU, GELU_TANH, SIGMOID, SILU, TANH, NEG, ABS,
    EXP, LOG, SQRT, RSQRT, ADD, SUB, MUL, DIV, POW,
    LINEAR, MATMUL, MM, BMM, TRANSPOSE, REVERSE, PERMUTE, SELECT, CAT,
    SUM, MEAN, LAYER_NORM, BATCH_NORM, SOFTMAX, LOG_SOFTMAX,
    CONV, MAX_POOL, AVG_POOL, ADAPTIVE_AVG
};
static const struct { const char *target; unsigned op; } operators[] = {
    {"clone.default",COPY}, {"detach.default",COPY}, {"alias.default",COPY},
    {"lift_fresh_copy.default",COPY}, {"contiguous.default",COPY},
    {"reshape.default",COPY}, {"view.default",COPY}, {"flatten.using_ints",COPY},
    {"squeeze.default",COPY}, {"squeeze.dim",COPY}, {"unsqueeze.default",COPY},
    {"dropout.default",DROPOUT}, {"relu.default",RELU}, {"leaky_relu.default",LEAKY},
    {"gelu.default",GELU}, {"sigmoid.default",SIGMOID}, {"silu.default",SILU},
    {"tanh.default",TANH}, {"neg.default",NEG}, {"abs.default",ABS}, {"exp.default",EXP},
    {"log.default",LOG}, {"sqrt.default",SQRT}, {"rsqrt.default",RSQRT},
    {"add.Tensor",ADD}, {"add.Scalar",ADD}, {"sub.Tensor",SUB}, {"sub.Scalar",SUB},
    {"mul.Tensor",MUL}, {"mul.Scalar",MUL}, {"div.Tensor",DIV}, {"div.Scalar",DIV},
    {"pow.Tensor_Scalar",POW}, {"pow.Tensor_Tensor",POW},
    {"linear.default",LINEAR}, {"matmul.default",MATMUL}, {"mm.default",MM}, {"bmm.default",BMM},
    {"transpose.int",TRANSPOSE}, {"t.default",REVERSE}, {"numpy_T.default",REVERSE},
    {"permute.default",PERMUTE}, {"select.int",SELECT}, {"cat.default",CAT},
    {"sum.default",SUM}, {"sum.dim_IntList",SUM}, {"mean.default",MEAN}, {"mean.dim",MEAN},
    {"layer_norm.default",LAYER_NORM}, {"batch_norm.default",BATCH_NORM},
    {"softmax.int",SOFTMAX}, {"log_softmax.int",LOG_SOFTMAX},
    {"conv2d.default",CONV}, {"max_pool2d.default",MAX_POOL}, {"avg_pool2d.default",AVG_POOL},
    {"adaptive_avg_pool2d.default",ADAPTIVE_AVG}
};

static const mlc_json *arg(const mlc_json *inputs, const char *name) {
    for (const mlc_json *p = inputs->child; p; p = p->next) {
        const char *key = mg_string(mlc_json_get(p, "name"));
        if (key && !strcmp(key, name)) return mlc_json_get(p, "arg");
    }
    return NULL;
}

static const mlc_tensor *tensor(const mlc_graph *g, const mlc_json *a) {
    const mlc_json *t = mlc_json_get(a, "as_tensor");
    return mg_lookup(g, mg_string(mlc_json_get(t, "name")));
}

static int optional(const mlc_graph *g, const mlc_json *a, const mlc_tensor **t) {
    if (!a || mlc_json_get(a, "as_none")) return 1;
    *t = tensor(g, a);
    return *t != NULL;
}

static float number(const mlc_json *a, float fallback) {
    if (!a) return fallback;
    const mlc_json *n = mlc_json_get(a, "as_float");
    if (!n) n = mlc_json_get(a, "as_int");
    if (!n || n->kind != MLC_JSON_NUMBER) return NAN;
    char *end;
    float x = strtof(n->text, &end);
    return *end ? NAN : x;
}

static int flag(const mlc_json *a, int fallback) {
    if (!a) return fallback;
    const mlc_json *v = mlc_json_get(a, "as_bool");
    if (!v || v->kind != MLC_JSON_BOOL) return -1;
    return v->text[0] == 't';
}

/* A negative axis counts from the end. Return width for an invalid index. */
static size_t index_of(const mlc_json *n, size_t width) {
    if (!n || n->kind != MLC_JSON_NUMBER) return width;
    char *end;
    errno = 0;
    long long i = strtoll(n->text, &end, 10);
    if (*end || errno || i < -(long long)width || i >= (long long)width) return width;
    return (size_t)(i < 0 ? (long long)width + i : i);
}

static size_t axis(const mlc_json *a, size_t width) {
    return index_of(mlc_json_get(a, "as_int"), width);
}

static size_t product(const mlc_tensor *x, size_t start, size_t end) {
    size_t v = 1;
    for (size_t i = start; i < end; ++i) v *= x->shape[i];
    return v;
}

static int same(const mlc_tensor *t, size_t rank, const size_t *shape) {
    return t->rank == rank && !memcmp(t->shape, shape, rank * sizeof(size_t));
}

static int affine(const mlc_tensor *t, size_t rank, const size_t *shape) {
    return !t || same(t, rank, shape);
}

/* Each plan maps a flat output position to a flat operand position.
 * Leading absent axes and singleton axes are represented by a zero step. */
static size_t position(size_t pos, const size_t *shape, const size_t *map, size_t rank) {
    size_t result = 0;
    while (rank) {
        --rank;
        result += pos % shape[rank] * map[rank];
        pos /= shape[rank];
    }
    return result;
}

static int broadcast(mg_step *s, size_t left, size_t right) {
    size_t rank = left > right ? left : right;
    s->batch = rank;
    s->map = calloc(2 * rank + 1, sizeof(size_t));
    if (!s->map) return 0;
    size_t a = 1, b = 1;
    for (size_t i = rank; i--;) {
        size_t u = left ? s->x->shape[--left] : 1;
        size_t v = right ? s->w->shape[--right] : 1;
        if (u != 1 && v != 1 && u != v) return 0;
        if (s->y->shape[i] != (u == 1 ? v : u)) return 0;
        if (u != 1) s->map[i] = a;
        if (v != 1) s->map[i + rank] = b;
        a *= u;
        b *= v;
    }
    return 1;
}

static int binary(mg_step *s, const mlc_graph *g, const mlc_json *args) {
    const mlc_json *other = arg(args, s->op == POW ? "exponent" : "other");
    s->w = tensor(g, other);
    s->alpha = number(arg(args, "alpha"), 1);
    if (!isfinite(s->alpha)) return 0;
    if (!s->w) {
        s->scalar = number(other, NAN);
        return isfinite(s->scalar) && same(s->x, s->y->rank, s->y->shape);
    }
    size_t a = s->x->rank, b = s->w->rank;
    return s->y->rank == (a > b ? a : b) && broadcast(s, a, b);
}

static int matmul(mg_step *s) {
    const mlc_tensor *x = s->x, *w = s->w, *y = s->y;
    size_t a = x->rank, b = w->rank;
    if (!a || !b) return 0;
    s->k = x->shape[a - 1];
    if (s->op == LINEAR) {
        if (b != 2 || w->shape[1] != s->k || a != y->rank) return 0;
        s->m = product(x, 0, a - 1);
        s->n = w->shape[0];
        return affine(s->bias, 1, &s->n) && y->shape[a - 1] == s->n &&
               !memcmp(x->shape, y->shape, (a - 1) * sizeof(size_t));
    }
    if (s->op == MM && (a != 2 || b != 2)) return 0;
    if (s->op == BMM && (a != 3 || b != 3 || x->shape[0] != w->shape[0])) return 0;
    size_t left = a > 1 ? a - 2 : 0;
    size_t right = b > 1 ? b - 2 : 0;
    size_t rank = left > right ? left : right;
    if (s->k != w->shape[right] || y->rank != rank + (a > 1) + (b > 1)) return 0;
    s->m = a > 1 ? x->shape[left] : 1;
    s->n = b > 1 ? w->shape[b - 1] : 1;
    if (a > 1 && y->shape[rank] != s->m) return 0;
    if (b > 1 && y->shape[y->rank - 1] != s->n) return 0;
    if (!broadcast(s, left, right)) return 0;
    if (!right) {
        s->m *= product(x, 0, left);
        s->batch = 0;
    }
    return 1;
}

static int order(mg_step *s, const mlc_json *args) {
    const mlc_tensor *x = s->x, *y = s->y;
    size_t r = x->rank, u = 0, v = 0;
    const mlc_json *dims = mlc_json_get(arg(args, "dims"), "as_ints");
    if (s->op == SELECT) {
        u = axis(arg(args, "dim"), r);
        if (u == r || y->rank != r - 1) return 0;
        size_t index = axis(arg(args, "index"), x->shape[u]);
        if (index == x->shape[u]) return 0;
        s->offset = index * product(x, u + 1, r);
    } else if (r != y->rank) return 0;
    if (s->op == TRANSPOSE) {
        u = axis(arg(args, "dim0"), r);
        v = axis(arg(args, "dim1"), r);
        if (u == r || v == r) return 0;
    }
    if (s->op == PERMUTE && (!dims || dims->count != r)) return 0;
    s->map = calloc(2 * r + 1, sizeof(size_t));
    if (!s->map) return 0;
    for (size_t i = 0; i < y->rank; ++i) {
        size_t j = i;
        if (s->op == REVERSE) j = r - 1 - i;
        if (s->op == TRANSPOSE) j = i == u ? v : i == v ? u : i;
        if (s->op == SELECT) j = i + (i >= u);
        if (s->op == PERMUTE) j = index_of(mlc_json_at(dims, i), r);
        if (j == r || s->map[r + j] || y->shape[i] != x->shape[j]) return 0;
        s->map[r + j] = 1;
        s->map[i] = product(x, j + 1, r);
    }
    return 1;
}

static int concatenate(mg_step *s, const mlc_graph *g, const mlc_json *args) {
    const mlc_json *tensors = mlc_json_get(arg(args, "tensors"), "as_tensors");
    const mlc_json *dim = arg(args, "dim");
    const mlc_tensor *y = s->y;
    size_t d = dim ? axis(dim, y->rank) : 0;
    if (d == y->rank || !tensors || !tensors->count) return 0;
    s->parts = calloc(tensors->count, sizeof *s->parts);
    if (!s->parts) return 0;
    s->m = product(y, 0, d);
    s->n = tensors->count;
    s->k = product(y, d + 1, y->rank);
    s->batch = d;
    size_t left = y->shape[d];
    for (size_t i = 0; i < s->n; ++i) {
        const mlc_json *entry = mlc_json_at(tensors, i);
        const mlc_tensor *x = mg_lookup(g, mg_string(mlc_json_get(entry, "name")));
        if (!x || x->rank != y->rank || x->shape[d] > left) return 0;
        for (size_t j = 0; j < y->rank; ++j)
            if (j != d && x->shape[j] != y->shape[j]) return 0;
        left -= x->shape[d];
        s->parts[i] = x;
    }
    return left == 0;
}

static int reduction(mg_step *s, const mlc_json *args) {
    const mlc_tensor *x = s->x, *y = s->y;
    const mlc_json *dim = arg(args, "dim");
    const mlc_json *dims = mlc_json_get(dim, "as_ints");
    int keep = flag(arg(args, "keepdim"), 0);
    if (keep < 0 || (dim && !dims && !mlc_json_get(dim, "as_none"))) return 0;
    s->map = calloc(x->rank + 1, sizeof(size_t));
    if (!s->map) return 0;
    if (dims) for (size_t i = 0; i < dims->count; ++i) {
        size_t d = index_of(mlc_json_at(dims, i), x->rank);
        if (d == x->rank || s->map[d]) return 0;
        s->map[d] = 1;
    }
    size_t j = y->rank, step = 1;
    s->n = 1;
    for (size_t i = x->rank; i--;) {
        int reduce = !dims || !dims->count || s->map[i];
        if ((!reduce || keep) && (!j || y->shape[--j] != (reduce ? 1 : x->shape[i]))) return 0;
        if (reduce) {
            s->n *= x->shape[i];
            s->map[i] = 0;
        } else {
            s->map[i] = step;
            step *= x->shape[i];
        }
    }
    return j == 0;
}

static int norm(mg_step *s, const mlc_graph *g, const mlc_json *args) {
    const mlc_tensor *x = s->x;
    s->alpha = number(arg(args, "eps"), 1e-5f);
    if (!isfinite(s->alpha)) return 0;
    if (s->op == LAYER_NORM) {
        const mlc_json *dims = mlc_json_get(arg(args, "normalized_shape"), "as_ints");
        if (!dims || !dims->count || dims->count > x->rank) return 0;
        size_t first = x->rank - dims->count;
        for (size_t i = 0; i < dims->count; ++i) {
            size_t d;
            if (!mlc_json_size(mlc_json_at(dims, i), &d) || d != x->shape[first + i]) return 0;
        }
        s->n = product(x, first, x->rank);
        return affine(s->w, dims->count, x->shape + first) &&
               affine(s->bias, dims->count, x->shape + first);
    }
    if (x->rank < 2 || flag(arg(args, "training"), 1)) return 0;
    s->mean = tensor(g, arg(args, "running_mean"));
    s->var = tensor(g, arg(args, "running_var"));
    s->n = x->shape[1];
    s->k = product(x, 2, x->rank);
    return s->mean && s->var && same(s->mean, 1, &s->n) && same(s->var, 1, &s->n) &&
           affine(s->w, 1, &s->n) && affine(s->bias, 1, &s->n);
}

static size_t pair(const mlc_json *a, size_t d, size_t fallback) {
    if (!a) return fallback;
    const mlc_json *v = mlc_json_get(a, "as_ints");
    if (!v || v->count > 2) return SIZE_MAX;
    if (!v->count) return fallback;
    size_t result;
    return mlc_json_size(mlc_json_at(v, v->count == 1 ? 0 : d), &result) ? result : SIZE_MAX;
}

/* Check padded extent before subtracting the effective kernel. The last
 * ceil-mode window must start before the right padding begins. */
static int spatial(mg_step *s, const mlc_json *args) {
    const mlc_tensor *x = s->x, *y = s->y, *w = s->w;
    if ((x->rank != 3 && x->rank != 4) || x->rank != y->rank) return 0;
    size_t c = x->rank - 3;
    if (c && x->shape[0] != y->shape[0]) return 0;
    s->m = x->shape[c];
    s->n = y->shape[c];
    if (s->op == CONV) {
        const mlc_json *groups = arg(args, "groups");
        s->k = 1;
        if (groups && !mlc_json_size(mlc_json_get(groups, "as_int"), &s->k)) return 0;
        if (!s->k || s->m % s->k || s->n % s->k || w->rank != 4 ||
            w->shape[0] != s->n || w->shape[1] != s->m / s->k || !affine(s->bias, 1, &s->n))
            return 0;
    } else if (s->m != s->n) return 0;
    int ceil_mode = flag(arg(args, "ceil_mode"), 0);
    s->include_pad = flag(arg(args, "count_include_pad"), 1);
    if (ceil_mode < 0 || s->include_pad < 0) return 0;
    const mlc_json *div = arg(args, "divisor_override");
    if (div && !mlc_json_get(div, "as_none") &&
        (!mlc_json_size(mlc_json_get(div, "as_int"), &s->offset) || !s->offset)) return 0;
    for (size_t i = 0; i < 2; ++i) {
        mg_axis *d = s->axis + i;
        d->input = x->shape[c + 1 + i];
        d->output = y->shape[c + 1 + i];
        if (!d->input || !d->output) return 0;
        if (s->op == ADAPTIVE_AVG) {
            if (d->input > SIZE_MAX / d->output ||
                pair(arg(args, "output_size"), i, 0) != d->output) return 0;
            continue;
        }
        d->kernel = s->op == CONV ? w->shape[2 + i] : pair(arg(args, "kernel_size"), i, 0);
        d->stride = pair(arg(args, "stride"), i, s->op == CONV ? 1 : d->kernel);
        d->pad = pair(arg(args, "padding"), i, 0);
        d->dilation = pair(arg(args, "dilation"), i, 1);
        if (!d->kernel || !d->stride || !d->dilation || d->stride == SIZE_MAX ||
            d->dilation == SIZE_MAX || d->pad > (PTRDIFF_MAX - d->input) / 2 ||
            (d->kernel - 1) > (PTRDIFF_MAX - 1) / d->dilation) return 0;
        size_t padded = d->input + 2 * d->pad, span = 1 + (d->kernel - 1) * d->dilation;
        if (s->op != CONV && d->pad > d->kernel / 2) return 0;
        size_t extent;
        if (padded < span) {
            if (!ceil_mode || span - padded >= d->stride) return 0;
            extent = 1;
        } else {
            size_t range = padded - span;
            extent = range / d->stride + 1;
            if (ceil_mode && range % d->stride && extent <= (d->input + d->pad - 1) / d->stride)
                ++extent;
        }
        if (extent != d->output) return 0;
    }
    if (s->op == CONV && y->count && s->n / s->k > 1) {
        const mg_axis *a = s->axis, *b = a + 1;
        size_t depth = s->w->count / s->n, pixels = a->output * b->output;
        if (a->kernel == 1 && b->kernel == 1 && a->stride == 1 && b->stride == 1 &&
            !a->pad && !b->pad) s->batch = depth;
        else if (depth <= PTRDIFF_MAX / sizeof(float) / pixels) {
            s->columns = depth * pixels;
            s->batch = depth;
        }
    }
    return 1;
}

static int prepare(mg_step *s, const mlc_graph *g, const mlc_json *args) {
    const mlc_tensor *x = s->x, *y = s->y;
    if (s->op >= ADD && s->op <= POW) return binary(s, g, args);
    if (s->op >= LINEAR && s->op <= BMM) return s->w && matmul(s);
    if (s->op >= TRANSPOSE && s->op <= SELECT) return order(s, args);
    if (s->op == SUM || s->op == MEAN) return reduction(s, args);
    if (s->op >= CONV) return (s->op != CONV || s->w) && spatial(s, args);
    if (s->op == COPY) return x->count == y->count;
    if (!same(x, y->rank, y->shape)) return 0;
    switch (s->op) {
    case DROPOUT: return flag(arg(args, "train"), 1) == 0;
    case GELU: {
        const mlc_json *a = arg(args, "approximate");
        if (!a) return 1;
        const char *style = mg_string(mlc_json_get(a, "as_string"));
        if (!style) return 0;
        if (!strcmp(style, "tanh")) s->op = GELU_TANH;
        else if (strcmp(style, "none")) return 0;
        return 1;
    }
    case LEAKY:
        s->alpha = number(arg(args, "negative_slope"), 0.01f);
        return isfinite(s->alpha);
    case LAYER_NORM: case BATCH_NORM: return norm(s, g, args);
    case SOFTMAX: case LOG_SOFTMAX: {
        size_t d = axis(arg(args, "dim"), x->rank);
        if (d == x->rank) return 0;
        s->n = x->shape[d];
        s->k = product(x, d + 1, x->rank);
        return 1;
    }
    default: return 1;
    }
}

const char *mg_prepare(mg_step *s, const mlc_graph *g, const char *target, const mlc_json *args) {
    static const char prefix[] = "torch.ops.aten.";
    if (strncmp(target, prefix, sizeof prefix - 1)) return "unsupported operator namespace";
    target += sizeof prefix - 1;
    for (size_t i = 0; i < sizeof operators / sizeof *operators; ++i) {
        if (strcmp(target, operators[i].target)) continue;
        s->op = operators[i].op;
        if (s->op == CAT) return concatenate(s, g, args) ? NULL : "invalid concatenation";
        const mlc_json *first = arg(args, "self");
        s->x = tensor(g, first ? first : arg(args, "input"));
        if (!s->x) return "missing tensor input";
        if (s->op == LINEAR || s->op == CONV || s->op == BATCH_NORM || s->op == LAYER_NORM) {
            if (!optional(g, arg(args, "weight"), &s->w) ||
                !optional(g, arg(args, "bias"), &s->bias)) return "unknown weight or bias";
        } else if (s->op >= MATMUL && s->op <= BMM) {
            s->w = tensor(g, arg(args, s->op == MATMUL ? "other" : "mat2"));
        }
        return prepare(s, g, args) ? NULL : "unsupported arguments or inconsistent shape";
    }
    return "unsupported ATen operator";
}

static float unary(const mg_step *s, float a) {
    switch (s->op) {
    case LEAKY: return a < 0 ? a * s->alpha : a;
    case GELU: return 0.5f * a * (1 + erff(0.7071067811865475f * a));
    case GELU_TANH: return 0.5f * a * (1 + tanhf(0.7978845608028654f * (a + 0.044715f*a*a*a)));
    case SIGMOID: return 1 / (1 + expf(-a));
    case SILU: return a / (1 + expf(-a));
    case TANH: return tanhf(a);
    case NEG: return -a;
    case ABS: return fabsf(a);
    case EXP: return expf(a);
    case LOG: return logf(a);
    case SQRT: return sqrtf(a);
    default: return 1 / sqrtf(a);
    }
}

static float combine(const mg_step *s, float a, float b) {
    switch (s->op) {
    case ADD: return a + s->alpha * b;
    case SUB: return a - s->alpha * b;
    case MUL: return a * b;
    case DIV: return a / b;
    default: return powf(a, b);
    }
}

static void elementwise(const mg_step *s) {
    const mlc_tensor *x = s->x, *w = s->w, *y = s->y;
    for (size_t i = 0; i < y->count; ++i) {
        size_t left = x->count == y->count ? i : position(i, y->shape, s->map, y->rank);
        float b = s->scalar;
        if (w) {
            size_t right = w->count == y->count ? i : position(i, y->shape, s->map + y->rank, y->rank);
            b = w->data[right];
        }
        y->data[i] = combine(s, x->data[left], b);
    }
}

static void multiply(const mg_step *s, unsigned threads) {
    const mlc_tensor *y = s->y;
    size_t m = s->m, n = s->n, k = s->k;
    for (size_t i = 0; i < y->count / (m * n); ++i) {
        size_t a = position(i, y->shape, s->map, s->batch);
        size_t b = s->batch ? position(i, y->shape, s->map + s->batch, s->batch) : 0;
        /* All extents and disjoint output storage were checked when binding. */
        mlc_matmul_f32(m, n, k, s->x->data + a*m*k, s->w->data + b*k*n,
                       y->data + i*m*n, s->op == LINEAR ? MLC_MAT_TRANS_B : 0, threads);
    }
    if (s->bias)
        for (size_t i = 0; i < y->count; ++i) y->data[i] += s->bias->data[i % n];
}

static void normalize(const mg_step *s) {
    const float *x = s->x->data;
    float *y = s->y->data;
    if (s->op == BATCH_NORM) {
        for (size_t i = 0; i < s->y->count; i += s->k) {
            size_t c = (i / s->k) % s->n;
            float mean = s->mean->data[c];
            float scale = (s->w ? s->w->data[c] : 1) / sqrtf(s->var->data[c] + s->alpha);
            float shift = s->bias ? s->bias->data[c] : 0;
            for (size_t j = i; j < i + s->k; ++j) y[j] = (x[j] - mean) * scale + shift;
        }
        return;
    }
    for (size_t i = 0; i < s->y->count; i += s->n) {
        double mean = 0, variance = 0;
        for (size_t j = 0; j < s->n; ++j) mean += x[i + j];
        mean /= s->n;
        for (size_t j = 0; j < s->n; ++j) {
            double d = x[i + j] - mean;
            variance += d*d;
        }
        double inverse = 1 / sqrt(variance / s->n + s->alpha);
        for (size_t j = 0; j < s->n; ++j) {
            float z = (float)((x[i + j] - mean) * inverse);
            if (s->w) z *= s->w->data[j];
            if (s->bias) z += s->bias->data[j];
            y[i + j] = z;
        }
    }
}

static void softmax(const mg_step *s) {
    const float *x = s->x->data;
    float *y = s->y->data;
    size_t block = s->n * s->k;
    for (size_t i = 0; i < s->y->count; i += block) {
        for (size_t j = i; j < i + s->k; ++j) {
            float peak = -INFINITY;
            for (size_t k = j; k < j + block; k += s->k)
                if (x[k] > peak) peak = x[k];
            double sum = 0;
            for (size_t k = j; k < j + block; k += s->k) {
                y[k] = expf(x[k] - peak);
                sum += y[k];
            }
            if (s->op == SOFTMAX) {
                for (size_t k = j; k < j + block; k += s->k) y[k] /= (float)sum;
            } else {
                float shift = (float)log(sum);
                for (size_t k = j; k < j + block; k += s->k) y[k] = (x[k] - peak) - shift;
            }
        }
    }
}

typedef struct { size_t start, kernel, count, padded, step; } window;

static window region(const mg_axis *d, size_t pos) {
    if (!d->kernel) {
        size_t first = pos * d->input / d->output;
        size_t end = 1 + ((pos + 1) * d->input - 1) / d->output;
        return (window){first, 0, end - first, end - first, 1};
    }
    size_t start = pos * d->stride;
    size_t first = start >= d->pad ? 0 : 1 + (d->pad - start - 1) / d->dilation;
    size_t end = start >= d->input + d->pad ? 0 : 1 + (d->input + d->pad - start - 1) / d->dilation;
    if (end > d->kernel) end = d->kernel;
    size_t padded = d->input + 2*d->pad - start;
    return (window){start + first*d->dilation - d->pad, first, end > first ? end - first : 0,
                    padded < d->kernel ? padded : d->kernel, d->dilation};
}

static float convolve(const mg_step *s, size_t batch, size_t channel, window h, window w) {
    const mg_axis *a = s->axis, *b = a + 1;
    size_t channels = s->m / s->k;
    size_t first = batch*s->m + channel / (s->n / s->k) * channels;
    float sum = 0;
    for (size_t i = 0; i < channels; ++i) {
        const float *x = s->x->data + (first + i)*a->input*b->input;
        const float *k = s->w->data + (channel*channels + i)*a->kernel*b->kernel;
        for (size_t r = 0; r < h.count; ++r)
            for (size_t c = 0; c < w.count; ++c)
                sum += x[(h.start + r*h.step)*b->input + w.start + c*w.step] *
                       k[(h.kernel + r)*b->kernel + w.kernel + c];
    }
    return s->bias ? sum + s->bias->data[channel] : sum;
}

static float pool(const mg_step *s, const float *x, window h, window w) {
    float result = s->op == MAX_POOL ? -INFINITY : 0;
    for (size_t r = 0; r < h.count; ++r) {
        for (size_t c = 0; c < w.count; ++c) {
            float v = x[(h.start + r*h.step)*s->axis[1].input + w.start + c*w.step];
            if (s->op != MAX_POOL) result += v;
            else if (v > result || isnan(v)) result = v;
        }
    }
    if (s->op == MAX_POOL) return result;
    if (s->offset) return result / (float)s->offset;
    return result / (s->include_pad ? (float)h.padded * w.padded : (float)h.count * w.count);
}

/* Bind the accelerated path only after scratch allocation. Both sides
 * of a fused activation remain accessible through the graph API. */
void mg_connect(mg_step *prev, mg_step *next) {
#ifdef MLC_IMAGE_AVX2
    if (prev->op == CONV && prev->batch && prev->n/prev->k % 4 == 0 &&
        !strcmp(mlc_matrix_isa(),"avx2+fma")) {
        prev->tiled = 1;
        if (next->op == RELU && next->x == prev->y) {
            prev->activation = next->y;
            next->activation = prev->y;
        }
    }
#else
    (void)prev; (void)next;
#endif
}

/* Each row of the right operand is one kernel tap across the output
 * grid. A contiguous run needs no per-pixel bounds or padding tests. */
static void lower(void *context, size_t begin, size_t end) {
    conv_job *job = context;
    const mg_step *s = job->s;
    const mg_axis *a = s->axis, *b = a + 1;
    const float *x = job->x + begin*a->input*b->input;
    float *dst = job->dst + begin*a->kernel*b->kernel*a->output*b->output;
    for (size_t i = begin; i < end; ++i, x += a->input*b->input) {
        for (size_t kh = 0; kh < a->kernel; ++kh) {
            for (size_t kw = 0; kw < b->kernel; ++kw) {
                size_t start = kw*b->dilation;
                size_t l = start >= b->pad ? 0 : 1 + (b->pad-start-1) / b->stride;
                size_t r = start >= b->input+b->pad ? 0 : 1 + (b->input+b->pad-start-1) / b->stride;
                if (r > b->output) r = b->output;
                for (size_t row = 0; row < a->output; ++row, dst += b->output) {
                    size_t h = row*a->stride + kh*a->dilation - a->pad;
                    if (h >= a->input || l >= r) {
                        memset(dst, 0, b->output*sizeof(float));
                        continue;
                    }
                    const float *src = x + h*b->input + (start + l*b->stride - b->pad);
                    if (l) memset(dst, 0, l*sizeof(float));
                    if (b->stride == 1) memcpy(dst+l, src, (r-l)*sizeof(float));
                    else for (size_t j=l; j<r; ++j) dst[j] = src[(j-l)*b->stride];
                    if (r != b->output) memset(dst+r, 0, (b->output-r)*sizeof(float));
                }
            }
        }
    }
}

static void channels(void *context, size_t begin, size_t end) {
    conv_job *job = context;
    const mg_step *s = job->s;
    size_t pixels = s->axis[0].output*s->axis[1].output;
    mlc_matmul_f32(end-begin, pixels, s->batch, s->w->data + (job->first+begin)*s->batch,
                   job->x, job->dst + begin*pixels, 0, job->threads);
    if (s->bias) {
        for (size_t c = begin; c < end; ++c) {
            float bias = s->bias->data[job->first+c];
            float *y = job->dst + c*pixels;
            for (size_t j = 0; j < pixels; ++j) y[j] += bias;
        }
    }
}

static void convolution(const mg_step *s, unsigned threads, float *scratch, mg_team *team) {
    const mg_axis *a = s->axis, *b = a + 1;
    size_t pixels = a->output*b->output, rows = s->n/s->k;
    size_t stride = (s->m/s->k)*a->input*b->input;
    for (size_t i = 0; i < s->y->count/(rows*pixels); ++i) {
        conv_job job = {s, s->x->data + i*stride, scratch, (i%s->k)*rows, team ? 1 : threads};
        if (s->columns) {
            mg_for(team, s->m/s->k, 1, lower, &job);
            job.x = scratch;
        }
        job.dst = s->y->data + i*rows*pixels;
#ifdef MLC_IMAGE_AVX2
        if (s->tiled) {
            mg_conv_avx2(&job, team);
            continue;
        }
#endif
        mg_for(team, rows, 6, channels, &job);
    }
}

static float peak(float x, float y) {
    return x > y || isnan(x) ? x : y;
}

/* Reduce three neighboring rows with a fixed dataflow so competing
 * windows can be vectorized. Keep the first maximum and propagate NaN. */
static float peak_row(const float *x) {
    return peak(x[2], peak(x[1], x[0]));
}

static void max_grid(void *context, size_t begin, size_t end) {
    const mg_step *s = context;
    const mg_axis *a = s->axis, *b = a + 1;
    float *restrict y = s->y->data + begin*a->output*b->output;
    const float *restrict x = s->x->data;
    size_t w = b->input;
    for (size_t p=begin; p<end; ++p) {
        for (size_t row=0; row<a->output; ++row, y+=b->output) {
            const float *r = x + (p*a->input + row*a->stride)*w;
            for (size_t j=0; j<b->output; ++j) {
                const float *v = r + j*b->stride;
                y[j] = peak(peak_row(v+2*w), peak(peak_row(v+w), peak_row(v)));
            }
        }
    }
}

static int full_grid(const mg_axis *d) {
    return d->kernel == 3 && d->dilation == 1 && !d->pad &&
           (d->output-1)*d->stride+3 <= d->input;
}

static void image(const mg_step *s, mg_team *team) {
    const mg_axis *a = s->axis, *b = a + 1;
    size_t planes = s->y->count / (a->output * b->output);
    if (s->op == MAX_POOL && full_grid(a) && full_grid(b)) {
        mg_range *run = max_grid;
#ifdef MLC_IMAGE_AVX2
        if (b->stride == 2 && b->output >= 8 && !strcmp(mlc_matrix_isa(),"avx2+fma"))
            run = mg_max_avx2;
#endif
        mg_for(team, planes, 2, run, (void *)s);
        return;
    }
    float *y = s->y->data;
    for (size_t p = 0; p < planes; ++p) {
        for (size_t r = 0; r < a->output; ++r) {
            window h = region(a, r);
            for (size_t c = 0; c < b->output; ++c) {
                window w = region(b, c);
                *y++ = s->op == CONV ? convolve(s, p / s->n, p % s->n, h, w)
                                     : pool(s, s->x->data + p*a->input*b->input, h, w);
            }
        }
    }
}

static void activate(void *context, size_t begin, size_t end) {
    const mg_step *s = context;
    const float *restrict x = s->x->data;
    float *restrict y = s->y->data;
    for (size_t i = begin; i < end; ++i) y[i] = x[i] < 0 ? 0 : x[i];
}

void mg_execute(const mg_step *s, unsigned threads, float *scratch, mg_team *team) {
    const mlc_tensor *x = s->x, *y = s->y;
    if (s->op == COPY || s->op == DROPOUT) memcpy(y->data, x->data, y->count * sizeof(float));
    else if (s->op == RELU) {
        if (!s->activation) mg_for(team,y->count,4096,activate,(void *)s);
    } else if (s->op <= RSQRT) {
        for (size_t i = 0; i < y->count; ++i) y->data[i] = unary(s, x->data[i]);
    } else if (s->op <= POW) elementwise(s);
    else if (s->op <= BMM) multiply(s, threads);
    else if (s->op <= SELECT) {
        for (size_t i = 0; i < y->count; ++i)
            y->data[i] = x->data[s->offset + position(i, y->shape, s->map, y->rank)];
    } else if (s->op == CAT) {
        float *dst = y->data;
        for (size_t i = 0; i < s->m; ++i)
            for (size_t j = 0; j < s->n; ++j) {
                size_t n = s->parts[j]->shape[s->batch] * s->k;
                const float *src = s->parts[j]->data + i*n;
                if (src != dst) memcpy(dst, src, n * sizeof(float));
                dst += n;
            }
    } else if (s->op <= MEAN) {
        memset(y->data, 0, y->count * sizeof(float));
        for (size_t i = 0; i < x->count; ++i)
            y->data[position(i, x->shape, s->map, x->rank)] += x->data[i];
        if (s->op == MEAN)
            for (size_t i = 0; i < y->count; ++i)
                y->data[i] = s->n ? y->data[i] / (float)s->n : NAN;
    } else if (s->op <= BATCH_NORM) normalize(s);
    else if (s->op <= LOG_SOFTMAX) softmax(s);
    else if (s->op == CONV && s->batch && (!s->columns || scratch))
        convolution(s,threads,scratch,team);
    else image(s,team);
}
