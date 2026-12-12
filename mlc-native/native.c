#include "device.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Required tensor references; remaining fields are literals checked in
 * shape inference. Keep topology, liveness and parameter packing aligned. */
static const unsigned arity[] = {
    0, 0, 2, 3, 2, 2, 1, 1, 2, 2, 1, 1, 0, 2, 1, 1, 2,
    2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2,
    1, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 3, 1, 0,
    0, 0, 2, 2, 3
};
_Static_assert(sizeof arity / sizeof *arity == MLC_ATTENTION + 1, "missing operator");

int mlc_native_batch_count(const mlc_native *m, size_t id, uint64_t *count) {
    if (!count || !m || id >= m->count || m->nodes[id].op != MLC_BATCH_COUNT)
        return MLC_INVALID;
    *count = m->nodes[id].a | ((uint64_t)m->nodes[id].b << 32);
    return MLC_OK;
}

static int input(size_t op) { return op == MLC_INPUT || op == MLC_INDEX_INPUT; }

static int buffer(size_t op) { return op == MLC_CONSTANT || op == MLC_BATCH_COUNT; }

/* Sizes and arena offsets are floats until allocation. */
static int reserve(size_t *total, size_t count) {
    if (count > SIZE_MAX / sizeof(float) - *total) return MLC_OVERFLOW;
    *total += count;
    return MLC_OK;
}

static int compile(mlc_native *m) {
    size_t frozen = 0, slots = 0;
    for (size_t i = 0; i < m->count; ++i) {
        mlc_node n = m->nodes[i];
        if (n.op >= sizeof arity / sizeof *arity) return MLC_INVALID;
        if (arity[n.op]) {
            const size_t args[] = {n.a, n.b, n.c};
            for (unsigned j = 0; j < arity[n.op]; ++j)
                if (args[j] >= i || (m->layout[args[j]].dtype == MLC_I64 &&
                    !(j == 1 && (n.op == MLC_EMBEDDING || n.op == MLC_GATHER)))) return MLC_INVALID;
        }
        int rc = mlc_infer_shape(m, m->layout, i, NULL);
        if (rc) return rc;
        if (n.op == MLC_INDEX_CONSTANT) {
            m->layout[i].indices = calloc(m->layout[i].count,sizeof(int64_t));
            if (!m->layout[i].indices) return MLC_SHORT;
        }
        if (input(n.op)) {
            const mlc_view *v = m->layout + i;
            const size_t *symbols = m->attrs[i].count && n.c ? m->attrs[i].values + v->rank : NULL;
            slots += v->rank;
            for (size_t j = 0; j < v->rank; ++j)
                if (!v->dims[j]) {
                    size_t slot = symbols ? symbols[j] : j+1;
                    if (slot > m->symbols) m->symbols = slot;
                }
        }
        if (n.op == MLC_PARAMETER && reserve(&m->parameters, m->layout[i].count))
            return MLC_OVERFLOW;
        if (buffer(n.op) && reserve(&frozen, m->layout[i].count))
            return MLC_OVERFLOW;
    }
    if (m->symbols > slots) return MLC_INVALID;
    if (m->symbols) {
        m->defaults = calloc(m->symbols, 3*sizeof(size_t));
        if (!m->defaults) return MLC_SHORT;
        for (size_t i = 0; i < m->count; ++i) {
            mlc_node n = m->nodes[i];
            if (!input(n.op) || !m->attrs[i].count || !n.c) continue;
            size_t rank = m->layout[i].rank;
            const size_t *a = m->attrs[i].values;
            for (size_t j = 0; j < rank; ++j) if (a[rank+j] && a[j]) {
                size_t *hint = &m->defaults[a[rank+j]-1];
                if (*hint && *hint != a[j]) return MLC_INVALID;
                *hint = a[j];
                if (n.c == 2) {
                    size_t *lo = hint + m->symbols, *hi = lo + m->symbols;
                    if (*lo < a[2*rank+j]) *lo = a[2*rank+j];
                    if (!*hi || (a[3*rank+j] && *hi > a[3*rank+j])) *hi = a[3*rank+j];
                }
            }
        }
        for (size_t i = 0; i < m->symbols; ++i)
            if (!m->defaults[i]) m->defaults[i] = 1;
    }
    size_t total = m->parameters;
    if (reserve(&total, frozen)) return MLC_OVERFLOW;
    if (total) {
        m->weights = calloc(total, sizeof(float));
        if (!m->weights) return MLC_SHORT;
        float *p = m->weights, *c = p + m->parameters;
        for (size_t i = 0; i < m->count; ++i) {
            size_t op = m->nodes[i].op;
            if (op == MLC_PARAMETER || buffer(op)) {
                float **next = op == MLC_PARAMETER ? &p : &c;
                m->layout[i].data = *next;
                if (op == MLC_BATCH_COUNT) {
                    uint64_t value = 0;
                    mlc_native_batch_count(m,i,&value);
                    **next = (float)value;
                }
                *next += m->layout[i].count;
            }
        }
    }
    return MLC_OK;
}

int mlc_native_extend_ex(const mlc_native *base, const mlc_node *nodes,
                         const mlc_attr *attrs, size_t count, mlc_native **out) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    if (!nodes || !count) return MLC_INVALID;
    size_t prefix = base ? base->count : 0;
    if (count > SIZE_MAX / sizeof(mlc_view) - prefix) return MLC_OVERFLOW;
    mlc_native *m = calloc(1, sizeof *m);
    if (!m) return MLC_SHORT;
    m->count = prefix + count;
    m->nodes = malloc(m->count * sizeof *nodes);
    m->layout = calloc(m->count, sizeof *m->layout);
    m->attrs = calloc(m->count, sizeof *m->attrs);
    int rc = MLC_SHORT;
    if (m->nodes && m->attrs && m->layout) {
        for (size_t i = 0; i < m->count; ++i) {
            mlc_attr a = i < prefix ? base->attrs[i] :
                         attrs ? attrs[i - prefix] : (mlc_attr){0};
            if (a.count && !a.values) { rc = MLC_INVALID; goto done; }
            if (a.count > SIZE_MAX / sizeof(size_t) - m->attr_words) {
                rc = MLC_OVERFLOW;
                goto done;
            }
            m->attr_words += a.count;
            if (a.count) m->attrs[i] = a;
        }
        if (m->attr_words) {
            m->storage = malloc(m->attr_words * sizeof(size_t));
            if (!m->storage) goto done;
            size_t *next = m->storage;
            for (size_t i = 0; i < m->count; ++i) {
                mlc_attr *a = m->attrs + i;
                if (!a->count) continue;
                memcpy(next, a->values, a->count * sizeof(size_t));
                a->values = next;
                next += a->count;
            }
        }
        if (base) memcpy(m->nodes, base->nodes, prefix * sizeof *nodes);
        memcpy(m->nodes + prefix, nodes, count * sizeof *nodes);
        rc = compile(m);
        if (!rc) {
            for (size_t i = 0; i < prefix; ++i)
                if (base->layout[i].indices)
                    memcpy(m->layout[i].indices,base->layout[i].indices,
                           base->layout[i].count*sizeof(int64_t));
                else if (base->layout[i].data)
                    memcpy(m->layout[i].data, base->layout[i].data,
                           m->layout[i].count * sizeof(float));
        }
    }
done:
    if (rc) mlc_native_free(m);
    else *out = m;
    return rc;
}

int mlc_native_extend(const mlc_native *base, const mlc_node *tail,
                      size_t count, mlc_native **out) {
    return mlc_native_extend_ex(base, tail, NULL, count, out);
}

int mlc_native_create_ex(const mlc_node *nodes, const mlc_attr *attrs,
                         size_t count, mlc_native **out) {
    return mlc_native_extend_ex(NULL, nodes, attrs, count, out);
}

const mlc_attr *mlc_native_attrs(const mlc_native *m) { return m ? m->attrs : NULL; }
size_t mlc_native_symbol_count(const mlc_native *m) { return m ? m->symbols : 0; }
const size_t *mlc_workspace_dims(const mlc_workspace *w) { return w ? w->dims : NULL; }

int mlc_native_create(const mlc_node *nodes, size_t count, mlc_native **out) {
    return mlc_native_extend(NULL, nodes, count, out);
}

void mlc_native_free(mlc_native *m) {
    if (!m) return;
    if (m->layout)
        for (size_t i = 0; i < m->count; ++i) {
            if (m->layout[i].rank > 3) free(m->layout[i].dims);
            free(m->layout[i].indices);
        }
    free(m->defaults);
    free(m->storage);
    free(m->attrs);
    free(m->weights);
    free(m->layout);
    free(m->nodes);
    free(m);
}

const mlc_node *mlc_native_nodes(const mlc_native *m, size_t *count) {
    if (count) *count = m ? m->count : 0;
    return m ? m->nodes : NULL;
}

const mlc_view *mlc_native_tensor(const mlc_native *m, size_t id) {
    return m && id < m->count ? m->layout + id : NULL;
}

/* Buffer leaves have no reverse computation. Track their consumers to
 * snapshot a mutable buffer only when ordinary tensor math also reads it.
 * This keeps aliased reshape data and backward on the same forward value. */
enum { READ_BUFFER = 1, UPDATE_BUFFER = 2, SNAPSHOT = READ_BUFFER | UPDATE_BUFFER };

/* Reverse reachability gives an execution order without recursion, sorting
 * or duplicating shared subexpressions. Only unused IDs have rank zero. */
static void plan(mlc_workspace *w) {
    mlc_native *m = w->model;
    mlc_view *v = w->views;
    v[w->output] = m->layout[w->output];
    w->trainable[w->output] = 1;
    for (size_t i = w->output + 1; i-- > 0;) {
        if (!v[i].rank) continue;
        mlc_node n = m->nodes[i];
        size_t args[] = {n.a, n.b, n.c};
        if (n.op == MLC_ATTENTION) {
            const size_t *p = m->attrs[i].values;
            if (p[0]) {
                size_t mask = p[0]-1;
                v[mask] = m->layout[mask];
                if (buffer(m->nodes[mask].op)) w->trainable[mask] |= READ_BUFFER;
                else if (!p[1]) w->trainable[mask] |= w->trainable[i];
            }
        }
        if (n.op == MLC_BATCH_NORM) {
            size_t tracker = m->attrs[i].values[4];
            if (tracker) {
                v[tracker-1] = m->layout[tracker-1];
                w->trainable[tracker-1] |= UPDATE_BUFFER;
            }
        }
        if (n.op == MLC_BATCH_NORM || n.op == MLC_BATCH_STATS || n.op == MLC_DROPOUT)
            w->has_state = 1;
        for (unsigned j = 0; j < arity[n.op]; ++j) {
            v[args[j]] = m->layout[args[j]];
            if (buffer(m->nodes[args[j]].op))
                w->trainable[args[j]] |= n.op == MLC_BATCH_NORM && j ? UPDATE_BUFFER : READ_BUFFER;
            else if (n.op != MLC_DETACH) w->trainable[args[j]] |= w->trainable[i];
        }
    }

    for (size_t i = 0; i <= w->output; ++i) {
        if (!v[i].rank) continue;
        w->plan[w->length++] = i;
        if (w->trainable[i] && m->nodes[i].op == MLC_PARAMETER) w->parameters += v[i].count;
    }
}

/* Only scratch storage depends on the binding. The plan and optimizer
 * refer to fixed parameter IDs in graph order, independent of batch size. */
static size_t optimizer_width(const mlc_workspace *w) {
    return 2u + (unsigned)(w->parameters != w->model->parameters);
}

static int alias(size_t op) { return op == MLC_RESHAPE || op == MLC_DETACH; }

static void clear_views(mlc_workspace *w) {
    free(w->matrix);
    free(w->indices);
    free(w->frequency);
    free(w->arena);
    free(w->views);
    free(w->axes);
    free(w->dims);
}

/* Shape binding is transactional. Only replace live storage after every
 * operation, mixed precision slice and scratch extent has been checked. */
static int bind_views(mlc_workspace *w, int training) {
    mlc_native *m = w->model;
    size_t values = 0, frozen = 0, gradients = 0, scratch = 0, axes = 0;
    size_t indices = 0, frequency = 0;
    mlc_view *v = w->views;
    for (size_t j = 0; j < w->length; ++j) {
        size_t rank = m->layout[w->plan[j]].rank;
        if (rank == 3 || m->layout[w->plan[j]].data || m->layout[w->plan[j]].indices) continue;
        if (rank > SIZE_MAX / (2 * sizeof(size_t)) - axes) return MLC_OVERFLOW;
        axes += rank;
    }
    if (axes) {
        w->axes = malloc(2 * axes * sizeof(size_t));
        if (!w->axes) return MLC_SHORT;
    }
    size_t *next = w->axes;
    for (size_t j = 0; j < w->length; ++j) {
        size_t i = w->plan[j];
        mlc_node n = m->nodes[i];
        if (n.op == MLC_INDEX_CONSTANT) {
            v[i] = m->layout[i];
            continue;
        }
        if (n.op == MLC_PARAMETER || buffer(n.op)) {
            v[i] = m->layout[i];
            if (buffer(n.op) || !w->trainable[i]) frozen += v[i].count;
            if (w->trainable[i] == SNAPSHOT && reserve(&values,v[i].count)) return MLC_OVERFLOW;
            continue;
        }
        v[i] = (mlc_view){.dims = next, .rank = m->layout[i].rank};
        if (v[i].rank > 3) next += 2 * v[i].rank;
        int rc = mlc_infer_shape(m, v, i, w->dims);
        if (rc || !v[i].count) return rc ? rc : MLC_INVALID;
        if (n.op == MLC_INDEX_INPUT) {
            if (v[i].count > SIZE_MAX/sizeof(int64_t)-indices) return MLC_OVERFLOW;
            indices += v[i].count;
            continue;
        }
        if (training && n.op == MLC_EMBEDDING && m->attrs[i].count &&
            m->attrs[i].values[1] && frequency < v[n.a].dims[1]) frequency = v[n.a].dims[1];
        if (n.op == MLC_ATTENTION) {
            mlc_attention a = mlc_native_attention(v,i,n,m->attrs[i].values);
            size_t need;
            rc = mlc_attention_shape(&a,v[i].dims,&need);
            if (rc) return rc;
            if (need > scratch) scratch = need;
        }
        if (!alias(n.op) && reserve(&values, v[i].count)) return MLC_OVERFLOW;
        if (training && reserve(&gradients, v[i].count)) return MLC_OVERFLOW;
        if (n.op == MLC_BATCH_NORM || n.op == MLC_BATCH_STATS) {
            size_t channels = v[i].dims[m->attrs[i].values[0]];
            if (reserve(&values,3*channels)) return MLC_OVERFLOW;
        }
        if (n.op >= MLC_CONV2D && n.op <= MLC_ADAPTIVE_AVG_POOL2D) {
            size_t need = mlc_spatial_scratch(v, i, n, m->attrs[i]);
            if (need > scratch) scratch = need;
        }
    }
    if (indices && !(w->indices = calloc(indices,sizeof(int64_t)))) return MLC_SHORT;
    if (frequency && !(w->frequency = calloc(frequency,sizeof(size_t)))) return MLC_SHORT;
    indices = 0;
    size_t total = values;
    if (reserve(&total, scratch)) return MLC_OVERFLOW;
    if (training) {
        if (reserve(&gradients, frozen) || reserve(&gradients, w->parameters) ||
            reserve(&total, gradients)) return MLC_OVERFLOW;
        w->gradients = gradients;
    }
    if (total) {
        w->arena = calloc(total, sizeof(float));
        if (!w->arena) return MLC_SHORT;
    }
    if (scratch) w->scratch = w->arena + values;
    if (training) w->grad = w->arena + values + scratch;
    size_t param = gradients - (training ? w->parameters : 0);
    size_t constant = param - (training ? frozen : 0), tmp = 0, adjoint = 0;
    for (size_t j = 0; j < w->length; ++j) {
        size_t i = w->plan[j];
        mlc_view *t = v + i;
        mlc_node n = m->nodes[i];
        if (n.op == MLC_INDEX_CONSTANT) continue;
        if (n.op == MLC_INDEX_INPUT) {
            t->indices = w->indices+indices;
            indices += t->count;
            continue;
        }
        size_t *offset = &adjoint;
        if (t->data) {
            offset = n.op == MLC_PARAMETER && w->trainable[i] ? &param : &constant;
            if (w->trainable[i] == SNAPSHOT) {
                t->data = w->arena + tmp;
                tmp += t->count;
                memcpy(t->data,m->layout[i].data,t->count*sizeof(float));
            }
        } else if (alias(n.op)) t->data = v[n.a].data;
        else {
            t->data = w->arena + tmp;
            tmp += t->count;
            if (n.op == MLC_BATCH_NORM || n.op == MLC_BATCH_STATS)
                tmp += 3*t->dims[m->attrs[i].values[0]];
        }
        if (training) {
            t->grad = w->grad + *offset;
            *offset += t->count;
        }
    }
    return MLC_OK;
}

static int configure(mlc_workspace *w, int training, size_t batch, const size_t *dims) {
    size_t count = w->model->symbols;
    w->dims = malloc((count + 1) * sizeof(size_t));
    if (!w->dims) return MLC_SHORT;
    w->batch = batch;
    if (count) memcpy(w->dims, dims, count * sizeof(size_t));
    w->dims[0] = batch;
    for (size_t i = 0; i < count; ++i) {
        size_t value = w->dims[i];
        size_t min = w->model->defaults[count+i], max = w->model->defaults[2*count+i];
        if (!value || value < min || (max && value > max)) return MLC_INVALID;
    }
    return bind_views(w, training);
}

static int create(mlc_native *model, size_t output, int training,
                  size_t batch, const size_t *dims, mlc_workspace **out) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    if (!batch || !mlc_native_tensor(model, output) ||
        model->layout[output].dtype == MLC_I64) return MLC_INVALID;
    mlc_workspace *w = calloc(1, sizeof *w);
    if (!w) return MLC_SHORT;
    w->model = model;
    w->output = output;
    w->mode = training ? MLC_AS_EXPORTED : MLC_EVAL;
    w->views = calloc(output + 1, sizeof *w->views);
    w->plan = malloc((output + 1) * sizeof *w->plan);
    w->trainable = calloc(output + 1, 1);
    int rc = MLC_SHORT;
    if (w->views && w->plan && w->trainable) {
        plan(w);
        rc = configure(w, training, batch, dims);
    }
    if (!rc && training && w->parameters) {
        size_t width = optimizer_width(w);
        if (w->parameters > SIZE_MAX / sizeof(float) / width) rc = MLC_OVERFLOW;
        else if (!(w->first = calloc(w->parameters, width * sizeof(float)))) rc = MLC_SHORT;
        else {
            w->second = w->first + w->parameters;
            w->weights = w->parameters == model->parameters
                       ? model->weights : w->second + w->parameters;
        }
    }
    if (rc) mlc_workspace_free(w);
    else *out = w;
    return rc;
}

int mlc_workspace_create(mlc_native *m, size_t output, int training, mlc_workspace **out) {
    return mlc_workspace_create_batch(m, output, training, m && m->symbols ? m->defaults[0] : 1, out);
}

int mlc_workspace_create_batch(mlc_native *m, size_t output, int training,
                               size_t batch, mlc_workspace **out) {
    return create(m, output, training, batch, m ? m->defaults : NULL, out);
}

int mlc_workspace_create_dims(mlc_native *m, size_t output, int training,
                              const size_t *dims, size_t count, mlc_workspace **out) {
    if (out) *out = NULL;
    if (!m || count != m->symbols || (count && !dims)) return MLC_INVALID;
    return create(m, output, training, count ? dims[0] : 1, dims, out);
}

static int resize(mlc_workspace *w, size_t batch, const size_t *dims) {
    if (batch == w->batch && (!w->model->symbols ||
        !memcmp(w->dims, dims, w->model->symbols * sizeof(size_t)))) return MLC_OK;
    mlc_workspace next = *w;
    next.phase = EMPTY;
    next.arena = next.matrix = next.scratch = next.grad = NULL;
    next.dims = next.axes = next.frequency = NULL;
    next.indices = NULL;
    next.precision = MLC_F32;
    next.views = calloc(w->output + 1, sizeof *next.views);
    if (!next.views) return MLC_SHORT;
    int rc = configure(&next, w->grad != NULL, batch, dims);
    if (!rc) rc = mlc_workspace_set_precision(&next, w->precision);
    if (rc) {
        clear_views(&next);
        return rc;
    }
    clear_views(w);
    *w = next;
    return MLC_OK;
}

int mlc_workspace_set_dims(mlc_workspace *w, const size_t *dims, size_t count) {
    if (!w || count != w->model->symbols || (count && !dims) || (count && !dims[0]))
        return MLC_INVALID;
    return resize(w, count ? dims[0] : w->batch, dims);
}

int mlc_workspace_set_batch(mlc_workspace *w, size_t batch) {
    return !w || !batch ? MLC_INVALID : resize(w, batch, w->dims);
}

mlc_dtype mlc_workspace_precision(const mlc_workspace *w) {
    return w ? w->precision : MLC_F32;
}

int mlc_workspace_set_precision(mlc_workspace *w, mlc_dtype precision) {
    if (!w) return MLC_INVALID;
    if (w->precision == precision) return MLC_OK;
    if (precision == MLC_F32) {
        free(w->matrix);
        w->matrix = NULL;
    } else {
#ifdef MLC_TORCH_GRAPH_VALUES
        if (precision != MLC_F16 && precision != MLC_BF16) return MLC_INVALID;
        /* Reuse one pair of matrix slices across operations and passes. */
        if (!w->matrix) {
            size_t largest = 0;
            for (size_t j = 0; j < w->length; ++j) {
                mlc_node n = w->model->nodes[w->plan[j]];
                if (n.op != MLC_MATMUL && n.op != MLC_AFFINE && n.op != MLC_LINEAR_OP)
                    continue;
                const mlc_view *a = w->views + n.a, *b = w->views + n.b;
                size_t pair = a->strides[a->rank-3];
                if (reserve(&pair, b->strides[b->rank-3])) return MLC_OVERFLOW;
                if (largest < pair) largest = pair;
            }
            if (largest) {
                w->matrix = malloc(largest * sizeof(float));
                if (!w->matrix) return MLC_SHORT;
            }
        }
#else
        return MLC_INVALID;
#endif
    }
    w->precision = precision;
    w->phase = EMPTY;
    return MLC_OK;
}

void mlc_workspace_free(mlc_workspace *w) {
    if (!w) return;
    mlc_device_destroy(w->device);
    clear_views(w);
    free(w->first);
    free(w->trainable);
    free(w->plan);
    free(w);
}

const mlc_view *mlc_workspace_tensor(const mlc_workspace *w, size_t id) {
    return w && id <= w->output && w->views[id].count ? w->views + id : NULL;
}

static int execute(mlc_workspace *w, size_t i, int reverse, unsigned threads) {
    mlc_device *d = w->device;
    mlc_node n = w->model->nodes[i];
    if (n.op == MLC_INDEX_INPUT || n.op == MLC_INDEX_CONSTANT) return MLC_OK;
    if (n.op == MLC_GATHER || n.op == MLC_EMBEDDING) {
        mlc_view *x = w->views+n.a, *ids = w->views+n.b, *y = w->views+i;
        mlc_attr cfg = w->model->attrs[i];
        return mlc_index_run(x->data,x->dims,x->rank,ids->indices,ids->dims,ids->count,n.c,
            n.op == MLC_EMBEDDING,cfg.count ? cfg.values[0] : 0,
            reverse && cfg.count && cfg.values[1] ? w->frequency : NULL,
            y->data,x->grad,reverse ? y->grad : NULL);
    }
    if (d && (n.op == MLC_MATMUL || n.op == MLC_AFFINE || n.op == MLC_LINEAR_OP)) {
        d->error[0] = 0;
        int rc = d->driver->product(d, w, i, n, reverse);
        if (rc) {
            memcpy(w->device_error, d->error, sizeof w->device_error);
            w->phase = EMPTY;
            return rc;
        }
        if (reverse) ++d->stats.backward;
        else ++d->stats.forward;
    } else mlc_execute_cpu(w, i, n, reverse, threads);
    return MLC_OK;
}

unsigned mlc_workspace_mode(const mlc_workspace *w) { return w ? w->mode : MLC_EVAL; }

int mlc_workspace_set_mode(mlc_workspace *w, unsigned mode) {
    if (!w || mode > MLC_AS_EXPORTED) return MLC_INVALID;
    if (w->mode != mode) w->phase = EMPTY;
    w->mode = mode;
    return MLC_OK;
}

int mlc_workspace_set_seed(mlc_workspace *w, uint64_t seed) {
    if (!w) return MLC_INVALID;
    w->seed = seed;
    w->frame = 0;
    w->phase = EMPTY;
    return MLC_OK;
}

int mlc_workspace_random(const mlc_workspace *w, uint64_t *seed, uint64_t *frame) {
    if (!w) return MLC_INVALID;
    if (seed) *seed = w->seed;
    if (frame) *frame = w->frame;
    return MLC_OK;
}

int mlc_training_node(const mlc_workspace *w, size_t id) {
    mlc_node n = w->model->nodes[id];
    if (n.op == MLC_BATCH_STATS) return 1;
    if (n.op == MLC_ATTENTION) return w->mode != MLC_EVAL;
    if (w->mode != MLC_AS_EXPORTED) return w->mode == MLC_TRAIN;
    return !(n.op == MLC_DROPOUT ? n.c : w->model->attrs[id].values[3]);
}

int mlc_forward(mlc_workspace *w, unsigned threads) {
    if (!w) return MLC_INVALID;
    w->phase = EMPTY;
    w->sampled = 0;
    for (size_t j = 0; j < w->length; ++j) {
        size_t i = w->plan[j];
        size_t op = w->model->nodes[i].op;
        if (w->trainable[i] == SNAPSHOT)
            memcpy(w->views[i].data,w->model->layout[i].data,w->views[i].count*sizeof(float));
        if ((op == MLC_BATCH_NORM || op == MLC_BATCH_STATS) && mlc_training_node(w,i)) {
            size_t axis = w->model->attrs[i].values[0];
            if (w->views[i].count == w->views[i].dims[axis]) return MLC_INVALID;
        }
        int rc = execute(w, i, 0, threads);
        if (rc) return rc;
    }
    if (w->has_state) mlc_commit_batches(w);
    if (w->sampled) ++w->frame;
    w->phase = FORWARD;
    return MLC_OK;
}

int mlc_backward(mlc_workspace *w, unsigned threads) {
    return mlc_backward_from(w, NULL, 0, threads);
}

int mlc_backward_from(mlc_workspace *w, const float *seed, size_t count,
                      unsigned threads) {
    if (!w || !w->grad || w->phase == EMPTY) return MLC_INVALID;
    mlc_view *root = w->views + w->output;
    if (count != (seed ? root->count : 0)) return MLC_INVALID;
    /* A previous gradient must not remain eligible for step after a
     * failed replay, for example if an index input was modified. */
    w->phase = FORWARD;
    /* A caller may reuse a previous gradient as its seed. Copy before
     * clearing the disjoint prefix and suffix of the adjoint arena. */
    if (seed) memmove(root->grad, seed, count * sizeof(float));
    else for (size_t j = 0; j < root->count; ++j) root->grad[j] = 1;
    size_t prefix = (size_t)(root->grad - w->grad);
    memset(w->grad, 0, prefix * sizeof(float));
    memset(root->grad + root->count, 0, (w->gradients - prefix - root->count) * sizeof(float));
    for (size_t j = w->length; j-- > 0;) {
        size_t i = w->plan[j];
        if (w->trainable[i]) {
            int rc = execute(w, i, 1, threads);
            if (rc) return rc;
        }
    }
    w->phase = BACKWARD;
    return MLC_OK;
}

static void transfer_weights(mlc_workspace *w, int store) {
    float *p = w->weights;
    for (size_t j = 0; j < w->length; ++j) {
        mlc_view t = w->model->layout[w->plan[j]];
        if (!w->trainable[w->plan[j]] || w->model->nodes[w->plan[j]].op != MLC_PARAMETER) continue;
        if (store) memcpy(t.data, p, t.count * sizeof(float));
        else memcpy(p, t.data, t.count * sizeof(float));
        p += t.count;
    }
}

int mlc_step(mlc_workspace *w, const mlc_adamw_config *config) {
    if (!w || w->phase != BACKWARD || !w->parameters) return MLC_INVALID;
    if (w->steps == UINT64_MAX) return MLC_OVERFLOW;
    int pack = w->weights != w->model->weights;
    if (pack) transfer_weights(w, 0);
    int rc = mlc_adamw(config, (double)(w->steps + 1), 1, w->parameters,
                       w->weights, w->first, w->second, NULL,
                       w->grad + (w->gradients - w->parameters));
    if (rc) return rc;
    if (pack) transfer_weights(w, 1);
    w->config = *config;
    ++w->steps;
    w->phase = EMPTY;
    return MLC_OK;
}

int mlc_workspace_optimizer(const mlc_workspace *w, uint64_t *steps,
                            mlc_adamw_config *config) {
    if (!w || !w->steps) return MLC_INVALID;
    if (steps) *steps = w->steps;
    if (config) *config = w->config;
    return MLC_OK;
}

int mlc_optimizer_validate(const mlc_workspace *w) {
    if (!w || !w->first || !w->steps) return MLC_INVALID;
    /* Reuse the optimizer's numeric and flag rules without applying a step. */
    int rc = mlc_adamw(&w->config, (double)w->steps, 1, 0,
                       NULL, NULL, NULL, NULL, NULL);
    if (rc) return rc;
    for (size_t i = 0; i < w->parameters; ++i)
        if (!isfinite(w->first[i]) || !isfinite(w->second[i]) || w->second[i] < 0)
            return MLC_NUMERIC;
    return MLC_OK;
}
