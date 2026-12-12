#include "internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct mlc_native {
    size_t count, parameters;
    mlc_node *nodes;
    mlc_view *layout;
    float *weights;
};

static const unsigned arity[] = {0, 0, 2, 3, 2, 2, 1, 1, 2, 2, 1, 1};

/* Sizes and arena offsets are floats until allocation. */
static int reserve(size_t *total, size_t count) {
    if (count > SIZE_MAX / sizeof(float) - *total) return MLC_OVERFLOW;
    *total += count;
    return MLC_OK;
}

static int compile(mlc_native *m) {
    for (size_t i = 0; i < m->count; ++i) {
        mlc_node n = m->nodes[i];
        if (n.op >= sizeof arity / sizeof *arity) return MLC_INVALID;
        if (arity[n.op]) {
            const size_t args[] = {n.a, n.b, n.c};
            for (unsigned j = 0; j < 3; ++j)
                if (args[j] >= (j < arity[n.op] ? i : 1)) return MLC_INVALID;
        }
        int rc = mlc_infer_shape(m->layout, i, n);
        if (rc) return rc;
        if (n.op == MLC_PARAMETER && reserve(&m->parameters, m->layout[i].count))
            return MLC_OVERFLOW;
    }
    if (m->parameters) {
        m->weights = calloc(m->parameters, sizeof(float));
        if (!m->weights) return MLC_SHORT;
        float *p = m->weights;
        for (size_t i = 0; i < m->count; ++i) {
            if (m->nodes[i].op == MLC_PARAMETER) {
                m->layout[i].data = p;
                p += m->layout[i].count;
            }
        }
    }
    return MLC_OK;
}

int mlc_native_create(const mlc_node *nodes, size_t count, mlc_native **out) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    if (!nodes || !count) return MLC_INVALID;
    if (count > SIZE_MAX / sizeof(mlc_view)) return MLC_OVERFLOW;
    mlc_native *m = calloc(1, sizeof *m);
    if (!m) return MLC_SHORT;
    m->count = count;
    m->nodes = malloc(count * sizeof *nodes);
    m->layout = calloc(count, sizeof *m->layout);
    int rc = MLC_SHORT;
    if (m->nodes && m->layout) {
        memcpy(m->nodes, nodes, count * sizeof *nodes);
        rc = compile(m);
    }
    if (rc) mlc_native_free(m);
    else *out = m;
    return rc;
}

void mlc_native_free(mlc_native *m) {
    if (!m) return;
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

/* Reverse reachability gives an execution order without recursion, sorting
 * or duplicating shared subexpressions. Only unused IDs have zero columns. */
static void plan(mlc_workspace *w) {
    mlc_native *m = w->model;
    mlc_view *v = w->views;
    v[w->output] = m->layout[w->output];
    for (size_t i = w->output + 1; i-- > 0;) {
        if (!v[i].shape[2]) continue;
        mlc_node n = m->nodes[i];
        size_t args[] = {n.a, n.b, n.c};
        for (unsigned j = 0; j < arity[n.op]; ++j)
            v[args[j]] = m->layout[args[j]];
    }

    for (size_t i = 0; i <= w->output; ++i) {
        if (!v[i].shape[2]) continue;
        w->plan[w->length++] = i;
        if (v[i].data) w->parameters += v[i].count;
    }
}

/* Only scratch storage depends on the binding. The plan and optimizer
 * refer to fixed parameter IDs in graph order, independent of batch size. */
static size_t optimizer_width(const mlc_workspace *w) {
    return 2u + (unsigned)(w->parameters != w->model->parameters);
}

static int bind_views(mlc_workspace *w, int training) {
    size_t values = 0;
    mlc_view *v = w->views;
    for (size_t j = 0; j < w->length; ++j) {
        size_t i = w->plan[j];
        mlc_node n = w->model->nodes[i];
        if (n.op == MLC_PARAMETER) {
            v[i] = w->model->layout[i];
            continue;
        }
        if (n.op == MLC_INPUT && n.a == MLC_DYNAMIC_BATCH) n.a = w->batch;
        int rc = mlc_infer_shape(v, i, n);
        if (rc) return rc;
        if (reserve(&values, v[i].count)) return MLC_OVERFLOW;
    }
    size_t total = values;
    if (training) {
        if (reserve(&total, values) ||
            reserve(&total, w->parameters * (1u + optimizer_width(w)))) return MLC_OVERFLOW;
        w->gradients = values + w->parameters;
        total = values + w->gradients;
    }
    if (total) {
        w->arena = calloc(total, sizeof(float));
        if (!w->arena) return MLC_SHORT;
    }
    if (training) w->grad = w->arena + values;
    size_t param = values, tmp = 0;
    for (size_t j = 0; j < w->length; ++j) {
        mlc_view *t = v + w->plan[j];
        size_t *offset = t->data ? &param : &tmp;
        if (!t->data) t->data = w->arena + tmp;
        if (training) t->grad = w->grad + *offset;
        *offset += t->count;
    }
    return MLC_OK;
}

int mlc_workspace_create(mlc_native *model, size_t output, int training,
                         mlc_workspace **out) {
    return mlc_workspace_create_batch(model, output, training, 1, out);
}

int mlc_workspace_create_batch(mlc_native *model, size_t output, int training,
                               size_t batch, mlc_workspace **out) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    if (!batch || !mlc_native_tensor(model, output)) return MLC_INVALID;
    mlc_workspace *w = calloc(1, sizeof *w);
    if (!w) return MLC_SHORT;
    w->model = model;
    w->output = output;
    w->batch = batch;
    w->views = calloc(output + 1, sizeof *w->views);
    w->plan = malloc((output + 1) * sizeof *w->plan);
    int rc = MLC_SHORT;
    if (w->views && w->plan) {
        plan(w);
        rc = bind_views(w, training);
    }
    if (!rc && training && w->parameters) {
        /* Only a subgraph omitting parameters needs a packed weight copy. */
        w->first = calloc(w->parameters, optimizer_width(w) * sizeof(float));
        if (!w->first) rc = MLC_SHORT;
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

int mlc_workspace_set_batch(mlc_workspace *w, size_t batch) {
    if (!w || !batch) return MLC_INVALID;
    if (batch == w->batch) return MLC_OK;
    mlc_workspace next = *w;
    next.batch = batch;
    next.phase = EMPTY;
    next.arena = NULL;
    next.views = calloc(w->output + 1, sizeof *next.views);
    if (!next.views) return MLC_SHORT;
    int rc = bind_views(&next, w->grad != NULL);
    if (rc) {
        free(next.views);
        return rc;
    }
    free(w->views);
    free(w->arena);
    *w = next;
    return MLC_OK;
}

void mlc_workspace_free(mlc_workspace *w) {
    if (!w) return;
    free(w->first);
    free(w->arena);
    free(w->views);
    free(w->plan);
    free(w);
}

const mlc_view *mlc_workspace_tensor(const mlc_workspace *w, size_t id) {
    return w && id <= w->output && w->views[id].count ? w->views + id : NULL;
}

int mlc_forward(mlc_workspace *w, unsigned threads) {
    if (!w) return MLC_INVALID;
    for (size_t j = 0; j < w->length; ++j) {
        size_t i = w->plan[j];
        mlc_execute_cpu(w->views, i, w->model->nodes[i], 0, threads);
    }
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
    /* A caller may reuse a previous gradient as its seed. Copy before
     * clearing the disjoint prefix and suffix of the adjoint arena. */
    if (seed) memmove(root->grad, seed, count * sizeof(float));
    else for (size_t j = 0; j < root->count; ++j) root->grad[j] = 1;
    size_t prefix = (size_t)(root->grad - w->grad);
    memset(w->grad, 0, prefix * sizeof(float));
    memset(root->grad + root->count, 0, (w->gradients - prefix - root->count) * sizeof(float));
    for (size_t j = w->length; j-- > 0;) {
        size_t i = w->plan[j];
        mlc_execute_cpu(w->views, i, w->model->nodes[i], 1, threads);
    }
    w->phase = BACKWARD;
    return MLC_OK;
}

static void transfer_weights(mlc_workspace *w, int store) {
    float *p = w->weights;
    for (size_t j = 0; j < w->length; ++j) {
        mlc_view t = w->model->layout[w->plan[j]];
        if (!t.data) continue;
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
