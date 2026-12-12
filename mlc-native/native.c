#include "internal.h"
#include <stdlib.h>
#include <string.h>

struct mlc_native {
    size_t count, parameters;
    mlc_node *nodes;
    mlc_view *layout;
    float *weights;
};

struct mlc_workspace {
    mlc_native *model;
    mlc_view *views;
    size_t *plan;
    size_t output, length, parameters, gradients;
    float *arena, *grad, *first, *second, *weights;
    double steps;
    enum { EMPTY, FORWARD, BACKWARD } phase;
};

static const unsigned arity[] = {0, 0, 2, 3, 2, 2, 1, 1, 2};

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
 * or duplicating shared subexpressions. A zero count denotes an unused ID. */
static int plan(mlc_workspace *w, int training) {
    mlc_native *m = w->model;
    mlc_view *v = w->views;
    v[w->output] = m->layout[w->output];
    for (size_t i = w->output + 1; i-- > 0;) {
        if (!v[i].count) continue;
        mlc_node n = m->nodes[i];
        size_t args[] = {n.a, n.b, n.c};
        for (unsigned j = 0; j < arity[n.op]; ++j)
            v[args[j]] = m->layout[args[j]];
    }

    size_t values = 0;
    for (size_t i = 0; i <= w->output; ++i) {
        if (!v[i].count) continue;
        w->plan[w->length++] = i;
        if (v[i].data) w->parameters += v[i].count;
        else if (reserve(&values, v[i].count)) return MLC_OVERFLOW;
    }
    size_t total = values;
    int pack = w->parameters != m->parameters;
    if (training) {
        /* Activation adjoints followed by parameter adjoints and moments.
         * Only a subgraph omitting parameters needs a packed weight copy. */
        if (reserve(&total, values) ||
            reserve(&total, w->parameters * (3u + (unsigned)pack))) return MLC_OVERFLOW;
        w->gradients = values + w->parameters;
    }
    if (total) {
        w->arena = calloc(total, sizeof(float));
        if (!w->arena) return MLC_SHORT;
    }
    if (training) {
        w->grad = w->arena + values;
        w->first = w->grad + w->gradients;
        w->second = w->first + w->parameters;
        w->weights = pack ? w->second + w->parameters : m->weights;
    }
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
    if (!out) return MLC_INVALID;
    *out = NULL;
    if (!mlc_native_tensor(model, output)) return MLC_INVALID;
    mlc_workspace *w = calloc(1, sizeof *w);
    if (!w) return MLC_SHORT;
    w->model = model;
    w->output = output;
    w->views = calloc(output + 1, sizeof *w->views);
    w->plan = malloc((output + 1) * sizeof *w->plan);
    int rc = w->views && w->plan ? plan(w, training) : MLC_SHORT;
    if (rc) mlc_workspace_free(w);
    else *out = w;
    return rc;
}

void mlc_workspace_free(mlc_workspace *w) {
    if (!w) return;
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
    if (!w || !w->grad || w->phase == EMPTY) return MLC_INVALID;
    memset(w->grad, 0, w->gradients * sizeof(float));
    mlc_view *root = w->views + w->output;
    for (size_t j = 0; j < root->count; ++j) root->grad[j] = 1;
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
    int pack = w->weights != w->model->weights;
    if (pack) transfer_weights(w, 0);
    int rc = mlc_adamw(config, w->steps + 1, 1, w->parameters,
                       w->weights, w->first, w->second, NULL,
                       w->grad + (w->gradients - w->parameters));
    if (rc) return rc;
    if (pack) transfer_weights(w, 1);
    w->steps += 1;
    w->phase = EMPTY;
    return MLC_OK;
}
