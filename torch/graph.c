#include "graph_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    mlc_tensor tensor;
    const char *key;
    enum { OWNED, MOVABLE, SLICE } storage;
} binding;

struct mlc_graph {
    size_t values, steps, inputs, outputs;
    binding *value;
    mg_step *step;
    const mlc_tensor **input, **output;
    float *scratch;
    double image_work;
};

void mlc_graph_free(mlc_graph *g) {
    if (!g) return;
    for (size_t i = 0; i < g->values; ++i) {
        free((void *)g->value[i].tensor.shape);
        if (g->value[i].storage != SLICE) free(g->value[i].tensor.data);
    }
    for (size_t i = 0; i < g->steps; ++i) {
        free(g->step[i].map);
        free(g->step[i].parts);
    }
    free(g->value);
    free(g->step);
    free(g->input);
    free(g->output);
    free(g->scratch);
    free(g);
}

size_t mlc_graph_input_count(const mlc_graph *g) { return g ? g->inputs : 0; }
size_t mlc_graph_output_count(const mlc_graph *g) { return g ? g->outputs : 0; }
const mlc_tensor *mlc_graph_input(const mlc_graph *g, size_t i) {
    return i < mlc_graph_input_count(g) ? g->input[i] : NULL;
}
const mlc_tensor *mlc_graph_output(const mlc_graph *g, size_t i) {
    return i < mlc_graph_output_count(g) ? g->output[i] : NULL;
}

const mlc_tensor *mg_lookup(const mlc_graph *g, const char *name) {
    if (!name) return NULL;
    for (size_t i = g->values; i--;)
        if (!strcmp(name, g->value[i].tensor.name)) return &g->value[i].tensor;
    return NULL;
}

const mlc_tensor *mlc_graph_find(const mlc_graph *g, const char *name) {
    if (!g || !name) return NULL;
    const mlc_tensor *node = mg_lookup(g, name);
    if (node) return node;
    for (size_t i = 0; i < g->values; ++i)
        if (g->value[i].key && !strcmp(g->value[i].key, name)) return &g->value[i].tensor;
    return NULL;
}

const char *mg_string(const mlc_json *v) {
    return v && v->kind == MLC_JSON_STRING ? v->text : NULL;
}

static const char *tensor_name(const mlc_json *arg) {
    return mg_string(mlc_json_get(mlc_json_get(arg, "as_tensor"), "name"));
}

static const mlc_json *array(const mlc_json *v, const char *key) {
    const mlc_json *a = mlc_json_get(v, key);
    return a && a->kind == MLC_JSON_ARRAY ? a : NULL;
}

static const char *declare(mlc_graph *g, const mlc_json *meta, const char *name,
                           const char *key) {
    if (!name || mg_lookup(g, name)) return "missing or duplicate tensor name";
    const mlc_json *desc = mlc_json_get(meta, name);
    const mlc_json *dims = array(desc, "sizes");
    size_t dtype;
    if (!dims || !mlc_json_size(mlc_json_get(desc, "dtype"), &dtype))
        return "missing tensor metadata";
    /* The export schema encodes half, float, double and bfloat16 as
       6, 7, 8 and 13. Integer buffers such as batch counters are imported. */
    if (!key && dtype != 6 && dtype != 7 && dtype != 8 && dtype != 13)
        return "expected a floating-point tensor";
    binding *v = g->value + g->values;
    mlc_tensor *t = &v->tensor;
    t->rank = dims->count;
    size_t bytes = strlen(name) + 1;
    size_t extra = key ? strlen(key) + 1 : 0;
    /* Names and shape entries occupy distinct parts of the parsed JSON
       allocation, where each dimension already costs at least one node. */
    size_t *shape = malloc(t->rank * sizeof *shape + bytes + extra);
    if (!shape) return "cannot allocate tensor metadata";
    t->shape = shape;
    t->name = memcpy(shape + t->rank, name, bytes);
    if (key) v->key = memcpy((char *)t->name + bytes, key, extra);
    ++g->values;
    size_t count = 1;
    int empty = 0;
    for (size_t i = 0; i < t->rank; ++i) {
        if (!mlc_json_size(mlc_json_get(dims->index[i], "as_int"), shape + i))
            return "expected a static nonnegative dimension";
        if (!shape[i]) empty = 1;
        else {
            if (count > PTRDIFF_MAX / sizeof(float) / shape[i]) return "tensor size overflow";
            count *= shape[i];
        }
    }
    t->count = empty ? 0 : count;
    t->data = calloc(empty ? 1 : count, sizeof(float));
    return t->data ? NULL : "cannot allocate tensor storage";
}

static const char *describe_input(const mlc_json *spec, const char **name, const char **key) {
    const mlc_json *user = mlc_json_get(spec, "user_input");
    if (user) {
        *name = tensor_name(mlc_json_get(user, "arg"));
        return NULL;
    }
    static const char *const fields[][2] = {
        {"parameter", "parameter_name"}, {"buffer", "buffer_name"},
        {"tensor_constant", "tensor_constant_name"}
    };
    for (size_t i = 0; i < sizeof fields / sizeof *fields; ++i) {
        const mlc_json *entry = mlc_json_get(spec, fields[i][0]);
        if (entry) {
            *name = mg_string(mlc_json_get(mlc_json_get(entry, "arg"), "name"));
            *key = mg_string(mlc_json_get(entry, fields[i][1]));
            if (*key) return NULL;
            break;
        }
    }
    return "unsupported or incomplete input specification";
}

static const char *compile(mlc_graph *g, const mlc_json *root, const mlc_weights *w,
                           const char **where, const char **target) {
    const mlc_json *mod = mlc_json_get(root, "graph_module");
    const mlc_json *graph = mlc_json_get(mod, "graph");
    const mlc_json *meta = mlc_json_get(graph, "tensor_values");
    const mlc_json *signature = mlc_json_get(mod, "signature");
    const mlc_json *inputs = array(signature, "input_specs");
    const mlc_json *outputs = array(signature, "output_specs");
    const mlc_json *nodes = array(graph, "nodes");
    if (!inputs || !outputs || !nodes) return "missing torch.export graph or signature";

    /* Each input and each single-output node defines one independent value. */
    g->value = calloc(inputs->count + nodes->count + 1, sizeof *g->value);
    g->input = calloc(inputs->count + 1, sizeof *g->input);
    g->output = calloc(outputs->count + 1, sizeof *g->output);
    g->step = calloc(nodes->count + 1, sizeof *g->step);
    if (!g->value || !g->input || !g->output || !g->step) return "cannot allocate graph";
    *target = "input";
    for (size_t i = 0; i < inputs->count; ++i) {
        const char *key = NULL;
        *where = NULL;
        const char *why = describe_input(inputs->index[i], where, &key);
        if (why) return why;
        why = declare(g, meta, *where, key);
        if (why) return why;
        mlc_tensor *t = &g->value[i].tensor;
        if (!key) g->input[g->inputs++] = t;
        else {
            const mlc_weight *p = mlc_weights_find(w, key);
            if (!p || p->rank != t->rank || memcmp(t->shape, p->shape, t->rank * sizeof(size_t)))
                return "missing parameter or shape mismatch";
            if (mlc_weight_f32(p, t->data, t->count)) return "parameter conversion failed";
        }
    }
    size_t scratch = 0;
    for (size_t i = 0; i < nodes->count; ++i) {
        const mlc_json *node = nodes->index[i];
        const mlc_json *outs = array(node, "outputs");
        const mlc_json *args = array(node, "inputs");
        *where = tensor_name(mlc_json_at(outs, 0));
        *target = mg_string(mlc_json_get(node, "target"));
        if (!*target || !args || !outs || outs->count != 1) return "expected a single-output ATen node";
        const char *why = declare(g, meta, *where, NULL);
        if (why) return why;
        mg_step *s = &g->step[g->steps++];
        /* Hide this definition until all of its operands have been bound. */
        s->y = &g->value[--g->values].tensor;
        why = mg_prepare(s, g, *target, args);
        ++g->values;
        if (why) return why;
        if (!s->parts) g->value[g->values-1].storage = MOVABLE;
        else if (s->m == 1) {
            /* Concatenation of whole dense buffers: write intermediate
             * results straight to disjoint output slices. Never rehome
             * inputs, parameters or a previous concatenation's storage.
             * tensor is the initial member of each binding. */
            float *dst = s->y->data;
            for (size_t j=0; j<s->n; ++j) {
                binding *v = (binding *)s->parts[j];
                if (v->storage == MOVABLE) {
                    free(v->tensor.data);
                    v->tensor.data = dst;
                    v->storage = SLICE;
                }
                dst += v->tensor.count;
            }
        }
        if (s->columns > scratch) scratch = s->columns;
        if (s->axis[0].kernel) g->image_work += (double)s->batch * s->y->count;
    }
    *target = "output";
    for (size_t i = 0; i < outputs->count; ++i) {
        const mlc_json *user = mlc_json_get(outputs->index[i], "user_output");
        *where = tensor_name(mlc_json_get(user, "arg"));
        const mlc_tensor *t = mg_lookup(g, *where);
        if (!t) return "unknown tensor or unsupported output specification";
        g->output[g->outputs++] = t;
    }
    /* Sequential operators share one optional image workspace. */
    if (scratch) g->scratch = malloc(scratch * sizeof(float));
    for (size_t i = 0; i < g->steps; ++i)
        if (!g->step[i].columns || g->scratch)
            mg_connect(g->step+i, g->step+i+1);
    return NULL;
}

int mlc_graph_create(const mlc_weights *w, mlc_graph **out, char *error, size_t capacity) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    size_t length;
    const uint8_t *bytes = mlc_weights_graph(w, &length);
    mlc_json *root = mlc_json_parse(bytes, length);
    mlc_graph *g = calloc(1, sizeof *g);
    const char *where = NULL, *target = NULL;
    const char *why = g ? compile(g, root, w, &where, &target) : "cannot allocate graph";
    if (error && capacity) {
        error[0] = 0;
        if (why) snprintf(error, capacity, "%s (%s): %s",
                          where ? where : "graph", target ? target : "torch.export", why);
    }
    mlc_json_free(root);
    if (why) {
        mlc_graph_free(g);
        return MLC_INVALID;
    }
    *out = g;
    return MLC_OK;
}

int mlc_graph_load(const char *path, mlc_graph **out, char *error, size_t capacity) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    mlc_weights *w = NULL;
    int rc = mlc_weights_load(path, &w);
    if (!rc) rc = mlc_graph_create(w, out, error, capacity);
    else if (error && capacity) snprintf(error, capacity, "cannot read torch.export archive");
    mlc_weights_close(w);
    return rc;
}

int mlc_graph_run(mlc_graph *g, unsigned threads) {
    if (!g) return MLC_INVALID;
    mg_team workers = {0}, *team = NULL;
    if (threads != 1 && g->image_work >= 1000000.0 && mg_open(&workers, threads))
        team = &workers;
    for (size_t i = 0; i < g->steps; ++i)
        if (g->step[i].y->count) mg_execute(g->step + i, threads, g->scratch, team);
    if (team) mg_close(team);
    return MLC_OK;
}
