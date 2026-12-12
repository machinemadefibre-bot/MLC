#include "graph_internal.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { size_t *code, words, capacity; } dimension_program;

typedef struct {
    mlc_tensor tensor;
    dimension_program *programs;
    const char *key;
    int trainable, scalar_buffer, is_counter, arithmetic;
    int64_t batches;
    enum { OWNED, MOVABLE, SLICE } storage;
} binding;

struct mlc_graph {
    size_t values, steps, inputs, outputs, symbols;
    binding *value;
    size_t *bounds;
    mg_step *step;
    const mlc_tensor **input, **output;
    float *scratch;
    double image_work;
};

void mlc_graph_free(mlc_graph *g) {
    if (!g) return;
    for (size_t i = 0; i < g->values; ++i) {
        if (g->value[i].programs) {
            for (size_t j = 0; j < g->value[i].tensor.rank; ++j)
                free(g->value[i].programs[j].code);
            free(g->value[i].programs);
        }
        free((void *)g->value[i].tensor.shape);
        free(g->value[i].tensor.indices);
        if (g->value[i].storage != SLICE) free(g->value[i].tensor.data);
    }
    for (size_t i = 0; i < g->steps; ++i) {
        free(g->step[i].map);
        free(g->step[i].parts);
    }
    free(g->bounds);
    free(g->value);
    free(g->step);
    free(g->input);
    free(g->output);
    free(g->scratch);
    free(g);
}

size_t mlc_graph_input_count(const mlc_graph *g) { return g ? g->inputs : 0; }
size_t mlc_graph_output_count(const mlc_graph *g) { return g ? g->outputs : 0; }
size_t mlc_graph_value_count(const mlc_graph *g) { return g ? g->values : 0; }
size_t mlc_graph_symbol_count(const mlc_graph *g) { return g ? g->symbols : 0; }

/* The second rank entries of the shape allocation store axis IDs.
 * Only the integer IDs outlive the parsed export. */
static size_t dimension_id(const mlc_graph *g, size_t id, size_t axis) {
    if (id >= mlc_graph_value_count(g)) return 0;
    const mlc_tensor *t = &g->value[id].tensor;
    return axis < t->rank ? t->shape[t->rank + axis] : 0;
}

size_t mlc_graph_dimension_symbol(const mlc_graph *g, size_t id, size_t axis) {
    size_t symbol = dimension_id(g, id, axis);
    return symbol == SIZE_MAX ? 0 : symbol;
}

size_t mlc_graph_dimension_derived(const mlc_graph *g, size_t id, size_t axis) {
    return dimension_id(g, id, axis) == SIZE_MAX;
}

int mlc_graph_symbol_range(const mlc_graph *g, size_t id, size_t *lo, size_t *hi) {
    if (!id || id > mlc_graph_symbol_count(g) || !lo || !hi) return MLC_INVALID;
    *lo = g->bounds[2*(id-1)];
    *hi = g->bounds[2*(id-1)+1];
    return MLC_OK;
}

const size_t *mlc_graph_dimension_program(const mlc_graph *g, size_t id, size_t axis,
                                          size_t *words) {
    if (!words) return NULL;
    *words = 0;
    if (id >= mlc_graph_value_count(g) || axis >= g->value[id].tensor.rank ||
        !g->value[id].programs) return NULL;
    const dimension_program *prog = &g->value[id].programs[axis];
    *words = prog->words;
    return prog->code;
}

size_t mlc_graph_value_id(const mlc_graph *g, const mlc_tensor *tensor) {
    for (size_t i = 0; i < mlc_graph_value_count(g); ++i)
        if (&g->value[i].tensor == tensor) return i;
    return SIZE_MAX;
}

/* Internally bound operands are initial members of this graph's bindings.
 * Public callers can supply unrelated pointers, so only use this shortcut
 * on edges resolved during compile. */
static size_t operand_id(const mlc_graph *g, const mlc_tensor *tensor) {
    return tensor ? (size_t)((const binding *)tensor - g->value) : SIZE_MAX;
}

int mlc_graph_value_at(const mlc_graph *g, size_t id, mlc_graph_value *out) {
    if (!out || id >= mlc_graph_value_count(g)) return MLC_INVALID;
    const binding *v = g->value + id;
    *out = (mlc_graph_value){&v->tensor, v->key, NULL, SIZE_MAX, SIZE_MAX,
                             SIZE_MAX, 0, 0, v->trainable};
    size_t leaves = g->values - g->steps;
    if (id >= leaves) {
        const mg_step *s = g->step + (id - leaves);
        out->target = s->target;
        out->x = operand_id(g, s->x);
        out->other = operand_id(g, s->w);
        out->bias = operand_id(g, s->bias);
        out->scalar = s->scalar;
        out->alpha = s->alpha;
    }
    return MLC_OK;
}

int mlc_graph_sequence_at(const mlc_graph *g, size_t id, mlc_graph_sequence *out) {
    if (!out || id >= mlc_graph_value_count(g)) return MLC_INVALID;
    size_t leaves = g->values - g->steps;
    *out = (mlc_graph_sequence){.mask = SIZE_MAX};
    if (id >= leaves) {
        const mg_step *s = g->step + (id-leaves);
        *out = s->sequence;
        out->mask = operand_id(g,s->mask);
    }
    return MLC_OK;
}

int mlc_graph_training_at(const mlc_graph *g, size_t id, mlc_graph_training *out) {
    if (!out || id >= mlc_graph_value_count(g)) return MLC_INVALID;
    const binding *v = g->value + id;
    *out = (mlc_graph_training){.counter = SIZE_MAX, .is_counter = v->is_counter,
                                .batches = (uint64_t)v->batches};
    size_t leaves = g->values - g->steps;
    if (id >= leaves) {
        const mg_step *s = g->step + (id - leaves);
        out->counter = operand_id(g,s->counter);
        out->training = s->training;
        out->momentum = s->momentum;
        out->probability = s->probability;
    }
    return MLC_OK;
}

int mlc_graph_attributes(const mlc_graph *g, size_t id, mlc_graph_attrs *out) {
    if (!out || id >= mlc_graph_value_count(g)) return MLC_INVALID;
    *out = (mlc_graph_attrs){.mean = SIZE_MAX, .variance = SIZE_MAX};
    size_t leaves = g->values - g->steps;
    if (id < leaves) return MLC_OK;
    const mg_step *s = g->step + (id - leaves);
    out->mean = operand_id(g, s->mean);
    out->variance = operand_id(g, s->var);
    out->axis = s->batch;
    out->index = s->n;
    out->parts = s->parts;
    out->length = s->parts ? s->n : 0;
    out->from_end = s->from_end;
    out->keep = s->keep;
    out->approximate = s->approximate;
    out->axes = s->map;
    if (s->map && (!strncmp(s->target, "transpose.", 10) ||
                   !strcmp(s->target, "t.default") || !strcmp(s->target, "numpy_T.default") ||
                   !strcmp(s->target, "permute.default")))
        out->axes += 2 * s->x->rank;
    for (size_t i = 0; i < 2; ++i) {
        const mg_axis *d = s->axis + i;
        out->spatial[i] = d->kernel ? d->kernel : d->output;
        out->spatial[2+i] = d->stride;
        out->spatial[4+i] = d->pad;
        out->spatial[6+i] = d->dilation;
    }
    out->spatial[8] = s->k ? s->k : 1;
    out->spatial[9] = (size_t)s->ceil_mode;
    out->spatial[10] = (size_t)s->include_pad;
    out->spatial[11] = s->offset;
    return MLC_OK;
}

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

/* torch.export serializes SymInts as a SymPy expression and an optional
 * example value. Names refer to the JSON arena only while compiling. */
typedef struct {
    const char *name;
    size_t length, extent, hint, low, high;
} symbol;

typedef struct { const char *name; int64_t value; } scalar;
typedef struct { const char *name; binding *base; } counter_alias;

typedef struct {
    const mlc_json *ranges;
    const size_t *sizes;
    size_t count, used;
    int bound;
    symbol *table;
    size_t scalars;
    scalar *scalar;
    size_t aliases;
    counter_alias *alias;
} shapes;

static const char *spaces(const char *p) {
    return p + strspn(p, " \t\n\r");
}

static int consume(const char **p, const char *token) {
    const char *s = spaces(*p);
    size_t n = strlen(token);
    if (strncmp(s, token, n)) return 0;
    *p = spaces(s + n);
    return 1;
}

static int identifier(const char **p) {
    static const char letters[] = "_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    if (!**p || !strchr(letters, **p)) return 0;
    *p += strspn(*p, "_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789");
    return 1;
}

/* Accept bare identifiers and srepr Symbol('s0', integer=True, ...).
 * Assumptions describe a symbol, they are not part of its identity. */
static int symbol_name(const char **p, symbol *s) {
    int wrapped = consume(p, "Symbol(");
    if (wrapped && !consume(p, "'")) return 0;
    s->name = *p;
    if (!identifier(p)) return 0;
    s->length = (size_t)(*p - s->name);
    if (!wrapped) return 1;
    if (!consume(p, "'")) return 0;
    while (consume(p, ",")) {
        if (!identifier(p) || !consume(p, "=") ||
            (!consume(p, "True") && !consume(p, "False"))) return 0;
    }
    return consume(p, ")");
}

static size_t lookup_symbol(const shapes *env, const symbol *s) {
    for (size_t i = 0; i < env->used; ++i)
        if (env->table[i].length == s->length &&
            !memcmp(env->table[i].name, s->name, s->length)) return i + 1;
    return 0;
}

static int within_range(const mlc_json *ranges, symbol *s) {
    if (!ranges) return 1;
    if (ranges->kind != MLC_JSON_OBJECT) return 0;
    for (const mlc_json *r = ranges->child; r; r = r->next) {
        if (strlen(r->key) != s->length || memcmp(r->key, s->name, s->length)) continue;
        if (r->kind != MLC_JSON_OBJECT) return 0;
        const mlc_json *lo = mlc_json_get(r, "min_val"), *hi = mlc_json_get(r, "max_val");
        if (lo && lo->kind != MLC_JSON_NULL &&
            (!mlc_json_size(lo, &s->low) || s->extent < s->low)) return 0;
        if (hi && hi->kind != MLC_JSON_NULL &&
            (!mlc_json_size(hi, &s->high) || s->extent > s->high)) return 0;
        break;
    }
    return 1;
}

enum expr_op { PLUS, MINUS, TIMES, FLOOR_DIV, EXACT_DIV, MODULO, POWER, MINIMUM, MAXIMUM };

static int multiply(int64_t a, int64_t b, int64_t *v) {
    if (a > 0 && (b > INT64_MAX / a || b < INT64_MIN / a)) return 0;
    if (a < 0 && ((b < 0 && a < INT64_MAX / b) || (b > 0 && a < INT64_MIN / b))) return 0;
    *v = a * b;
    return 1;
}

static int combine_extent(enum expr_op op, int64_t a, int64_t b, int64_t *v) {
    switch (op) {
    case PLUS:
        if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return 0;
        *v = a + b;
        break;
    case TIMES: return multiply(a, b, v);
    case MINUS:
        if ((b > 0 && a < INT64_MIN + b) || (b < 0 && a > INT64_MAX + b)) return 0;
        *v = a - b;
        break;
    case MINIMUM: *v = a < b ? a : b; break;
    case MAXIMUM: *v = a > b ? a : b; break;
    case POWER:
        if (b < 0) return 0;
        *v = 1;
        while (b) {
            if ((b & 1) && !multiply(*v, a, v)) return 0;
            b >>= 1;
            if (b && !multiply(a, a, &a)) return 0;
        }
        break;
    default:
        if (!b || (a == INT64_MIN && b == -1)) return 0;
        int64_t r = a % b;
        int down = r && ((r < 0) != (b < 0));
        if (op == EXACT_DIV && r) return 0;
        *v = op == MODULO ? (down ? r + b : r) : a / b - down;
    }
    return 1;
}

/* Persist the same arithmetic as a postfix stream. Two 32-bit words
 * preserve signed integer literals independently of the host word size.
 * Operation IDs are part of the native attribute format. */
enum { EXTENT_LITERAL = MAXIMUM+1, EXTENT_SLOT };

static int emit(dimension_program *prog, size_t word) {
    if (prog->words == prog->capacity) {
        if (prog->capacity > SIZE_MAX / sizeof(size_t) / 2) return 0;
        size_t n = prog->capacity ? 2*prog->capacity : 8;
        size_t *code = realloc(prog->code,n*sizeof(size_t));
        if (!code) return 0;
        prog->code = code;
        prog->capacity = n;
    }
    prog->code[prog->words++] = word;
    return 1;
}

int mlc_graph_evaluate_dimension(const size_t *code, size_t n, const size_t *sizes,
                                 size_t count, size_t *extent) {
    if (!code || !n || !extent || n > SIZE_MAX / sizeof(int64_t)) return MLC_INVALID;
    int64_t local[16];
    int64_t *stack = sizes && n > sizeof local / sizeof *local ? malloc(n*sizeof *stack) : local;
    if (!stack) return MLC_SHORT;
    int rc = MLC_INVALID;
    size_t top = 0;
    for (size_t i = 0; i < n;) {
        size_t op = code[i++];
        if (op == EXTENT_LITERAL) {
            if (n-i < 2 || code[i] > UINT32_MAX || code[i+1] > UINT32_MAX) goto done;
            uint64_t bits = (uint64_t)code[i] | ((uint64_t)code[i+1] << 32);
            if (sizes) stack[top] = bits <= INT64_MAX ? (int64_t)bits : -1-(int64_t)~bits;
            ++top;
            i += 2;
        } else if (op == EXTENT_SLOT) {
            if (i == n || !code[i] || code[i] > count) goto done;
            size_t id = code[i++]-1;
            if (sizes) {
                if (!sizes[id] || sizes[id] > INT64_MAX) goto done;
                stack[top] = (int64_t)sizes[id];
            }
            ++top;
        } else {
            if (op > MAXIMUM || top < 2) goto done;
            --top;
            if (sizes && !combine_extent((enum expr_op)op,stack[top-1],stack[top],stack+top-1))
                goto done;
        }
    }
    if (top != 1 || (sizes && (stack[0] <= 0 || (uint64_t)stack[0] > SIZE_MAX))) goto done;
    *extent = sizes ? (size_t)stack[0] : 0;
    rc = MLC_OK;
done:
    if (stack != local) free(stack);
    return rc;
}

/* Fold the serialized expression with an explicit stack. Only arithmetic
 * on known extents is allowed. No callbacks or Python evaluation. */
typedef struct { enum expr_op op; size_t args; int64_t value; } frame;

static int evaluate(const shapes *env, const char *p, frame *stack, size_t *result,
                    dimension_program *prog) {
    static const struct { const char *name; enum expr_op op; } functions[] = {
        {"Add(",PLUS}, {"Mul(",TIMES}, {"FloorDiv(",FLOOR_DIV}, {"CleanDiv(",EXACT_DIV},
        {"Mod(",MODULO}, {"PythonMod(",MODULO}, {"Pow(",POWER}, {"Min(",MINIMUM}, {"Max(",MAXIMUM}
    };
    size_t depth = 0;
    for (;;) {
        size_t i = 0;
        while (i < sizeof functions / sizeof *functions && !consume(&p, functions[i].name)) ++i;
        if (i < sizeof functions / sizeof *functions) {
            stack[depth++] = (frame){functions[i].op, 0, 0};
            continue;
        }
        int64_t value;
        if (consume(&p, "Integer(")) {
            char *end;
            errno = 0;
            intmax_t k = strtoimax(p, &end, 10);
            if (errno || end == p || k < INT64_MIN || k > INT64_MAX) return 0;
            p = end;
            if (!consume(&p, ")")) return 0;
            value = (int64_t)k;
            if (!emit(prog,EXTENT_LITERAL) || !emit(prog,(uint32_t)value) ||
                !emit(prog,(uint32_t)((uint64_t)value >> 32))) return 0;
        } else {
            symbol s;
            if (!symbol_name(&p, &s)) return 0;
            size_t id = lookup_symbol(env, &s);
            if (!id || !emit(prog,EXTENT_SLOT) || !emit(prog,id)) return 0;
            value = (int64_t)env->table[id - 1].extent;
        }
        for (;;) {
            if (!depth) {
                if (*spaces(p) || value <= 0 || (uint64_t)value > SIZE_MAX) return 0;
                *result = (size_t)value;
                return 1;
            }
            frame *f = stack + depth - 1;
            if (!f->args) f->value = value;
            else if (!combine_extent(f->op, f->value, value, &f->value) || !emit(prog,f->op)) return 0;
            ++f->args;
            if (consume(&p, ",")) {
                if (f->args >= 2 && f->op >= FLOOR_DIV && f->op <= POWER) return 0;
                break;
            }
            if (f->args < 2 || !consume(&p, ")")) return 0;
            value = f->value;
            --depth;
        }
    }
}

static const char *dimension(shapes *env, const mlc_json *dim, int input,
                             size_t *extent, size_t *id, dimension_program *prog) {
    *id = 0;
    if (mlc_json_size(mlc_json_get(dim, "as_int"), extent)) return NULL;
    const mlc_json *expr = mlc_json_get(dim, "as_expr");
    const char *text = mg_string(mlc_json_get(expr, "expr_str"));
    const mlc_json *hint = mlc_json_get(expr, "hint");
    symbol s = {0};
    if (!text || (hint && hint->kind != MLC_JSON_NULL &&
        (!mlc_json_size(mlc_json_get(hint, "as_int"), &s.hint) || !s.hint)))
        return "invalid symbolic dimension or hint";
    const char *p = spaces(text);
    if (symbol_name(&p, &s) && !*spaces(p)) {
        *id = lookup_symbol(env, &s);
        if (!*id) {
            if (!input) return "unbound tensor dimension";
            if (env->bound && env->used >= env->count) return "missing input symbol binding";
            s.extent = env->bound ? env->sizes[env->used] : s.hint;
            if (!s.extent || s.extent > INT64_MAX || !within_range(env->ranges, &s))
                return "missing or out-of-range input extent";
            if (env->used >= SIZE_MAX / sizeof(symbol)) return "too many symbols";
            symbol *table = realloc(env->table, (env->used + 1) * sizeof *table);
            if (!table) return "cannot allocate shape symbols";
            env->table = table;
            table[env->used] = s;
            *id = ++env->used;
        }
        symbol *known = env->table + *id - 1;
        if (!known->hint) known->hint = s.hint;
        if (s.hint && s.hint != known->hint) return "conflicting symbolic dimension hints";
        *extent = known->extent;
        return NULL;
    }
    if (input) return "expected independent input symbols";
    size_t n = 0;
    for (p = text; *p; ++p) n += *p == '(';
    if (!n || n > SIZE_MAX / sizeof(frame)) return "unsupported shape expression";
    frame *stack = malloc(n * sizeof *stack);
    if (!stack) return "cannot allocate shape expression";
    int ok = evaluate(env, text, stack, extent, prog);
    free(stack);
    if (!ok) return "unsupported or invalid shape expression";
    if (!env->bound && s.hint && *extent != s.hint) return "inconsistent shape expression hint";
    *id = SIZE_MAX;
    return NULL;
}

static const char *declare(mlc_graph *g, const mlc_json *meta, const char *name,
                           const char *key, shapes *env, int input) {
    if (!name || mg_lookup(g, name)) return "missing or duplicate tensor name";
    const mlc_json *desc = mlc_json_get(meta, name);
    const mlc_json *dims = array(desc, "sizes");
    size_t dtype;
    if (!dims || !mlc_json_size(mlc_json_get(desc, "dtype"), &dtype))
        return "missing tensor metadata";
    /* Export dtype codes 4/5 denote int32/int64, 12 a boolean mask.
     * Model data use dense floats except for the explicit index path. */
    int integral = input && (dtype == 4 || dtype == 5);
    if (!key && !integral && dtype != 6 && dtype != 7 && dtype != 8 &&
        dtype != 13 && dtype != 12) return "unsupported tensor type";
    binding *v = g->value + g->values;
    mlc_tensor *t = &v->tensor;
    t->rank = dims->count;
    size_t bytes = strlen(name) + 1;
    size_t extra = key ? strlen(key) + 1 : 0;
    /* Names and shape entries occupy distinct parts of the parsed JSON
       allocation, where each dimension already costs at least one node. */
    size_t *shape = malloc(2 * t->rank * sizeof *shape + bytes + extra);
    if (!shape) return "cannot allocate tensor metadata";
    t->shape = shape;
    t->name = memcpy(shape + 2 * t->rank, name, bytes);
    if (key) v->key = memcpy((char *)t->name + bytes, key, extra);
    ++g->values;
    size_t count = 1;
    int empty = 0;
    for (size_t i = 0; i < t->rank; ++i) {
        size_t *id = shape + t->rank + i;
        dimension_program prog = {0};
        const char *why = dimension(env, dims->index[i], input, shape + i, id, &prog);
        if (why) {
            free(prog.code);
            return why;
        }
        if (prog.words) {
            if (!v->programs) v->programs = calloc(t->rank,sizeof *v->programs);
            if (!v->programs) {
                free(prog.code);
                return "cannot allocate shape programs";
            }
            v->programs[i] = prog;
        }
        if (key && *id) return "expected a static parameter or buffer";
        if (!shape[i]) empty = 1;
        else {
            if (count > PTRDIFF_MAX / sizeof(float) / shape[i]) return "tensor size overflow";
            count *= shape[i];
        }
    }
    t->count = empty ? 0 : count;
    t->boolean = dtype == 12;
    if (integral) {
        t->indices = calloc(empty ? 1 : count,sizeof(int64_t));
        return t->indices ? NULL : "cannot allocate index storage";
    }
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

/* Shape-only nodes define scalars, not tensor values or execution steps.
 * Only fold pure integer operations with resolved operands. A guard or
 * mutation must never disappear just because its result isn't a tensor. */
static int integer_arg(const shapes *env, const mlc_json *arg, int64_t *v) {
    const mlc_json *n = mlc_json_get(arg, "as_int");
    const mlc_json *sym = mlc_json_get(arg, "as_sym_int");
    if (sym) arg = sym;
    if (!n) n = mlc_json_get(arg, "as_int");
    if (arg && arg->kind == MLC_JSON_NUMBER) n = arg;
    if (n && n->kind == MLC_JSON_NUMBER) {
        char *end;
        errno = 0;
        intmax_t k = strtoimax(n->text, &end, 10);
        if (*end || errno || k < INT64_MIN || k > INT64_MAX) return 0;
        *v = (int64_t)k;
        return 1;
    }
    const char *name = mg_string(mlc_json_get(arg, "as_name"));
    if (!name) return 0;
    for (size_t i = env->scalars; i--;)
        if (!strcmp(env->scalar[i].name, name)) {
            *v = env->scalar[i].value;
            return 1;
        }
    return 0;
}

static int fold_integer(shapes *env, const mlc_graph *g, const char *target,
                        const mlc_json *args, const char *name) {
    const mlc_json *a = mlc_json_get(mlc_json_at(args, 0), "arg");
    const mlc_json *b = mlc_json_get(mlc_json_at(args, 1), "arg");
    int64_t x, y, value;
    if (!strcmp(target, "torch.ops.aten.sym_size.int")) {
        const mlc_tensor *t = mg_lookup(g, tensor_name(a));
        if (!t || args->count != 2 || !integer_arg(env, b, &y)) return 0;
        if (y < 0) y += (int64_t)t->rank;
        if (y < 0 || (uint64_t)y >= t->rank) return 0;
        value = (int64_t)t->shape[y];
    } else if (!strcmp(target, "torch.ops.aten.sym_numel.default")) {
        const mlc_tensor *t = mg_lookup(g, tensor_name(a));
        if (!t || args->count != 1) return 0;
        value = (int64_t)t->count;
    } else {
        static const struct { const char *name; enum expr_op op; } ops[] = {
            {"_operator.mul",TIMES}, {"_operator.add",PLUS}, {"_operator.sub",MINUS},
            {"_operator.floordiv",FLOOR_DIV}, {"_operator.mod",MODULO}, {"_operator.pow",POWER}
        };
        if (args->count != 2 || !integer_arg(env, a, &x) || !integer_arg(env, b, &y)) return 0;
        size_t i = 0;
        while (i < sizeof ops / sizeof *ops && strcmp(ops[i].name, target)) ++i;
        if (i == sizeof ops / sizeof *ops || !combine_extent(ops[i].op, x, y, &value)) return 0;
    }
    for (size_t i = 0; i < env->scalars; ++i)
        if (!strcmp(env->scalar[i].name, name)) return 0;
    env->scalar[env->scalars++] = (scalar){name, value};
    return 1;
}

static int reshape_matches(const shapes *env, const mlc_json *args, const mlc_tensor *t) {
    const mlc_json *arg = mlc_json_get(mlc_json_at(args, 1), "arg");
    const mlc_json *dims = array(arg, "as_sym_ints");
    if (!dims) dims = array(arg, "as_ints");
    if (!dims || dims->count != t->rank) return 0;
    int inferred = 0;
    for (size_t i = 0; i < dims->count; ++i) {
        int64_t k;
        if (!integer_arg(env, dims->index[i], &k)) return 0;
        if (k == -1 && !inferred) inferred = 1;
        else if (k < 0 || (uint64_t)k != t->shape[i]) return 0;
    }
    return 1;
}

/* Module counters are registered scalar INT64 buffers. Only fold a unit
 * mutation when a batch normalization consuming the corresponding module
 * state is found. Other in-place integer mutations remain unsupported. */
static int state_key(const char *key, const char *name, size_t prefix) {
    return key && !strncmp(key,name,prefix) && strlen(key) >= prefix;
}

static binding *batch_counter(const mlc_graph *g, const mg_step *s) {
    if (!s->mean || !s->var || strcmp(s->target,"batch_norm.default")) return NULL;
    const char *mean = ((const binding *)s->mean)->key;
    const char *var = ((const binding *)s->var)->key;
    if (!mean) return NULL;
    const char *dot = strrchr(mean,'.');
    size_t prefix = dot ? (size_t)(dot+1-mean) : 0;
    if (strcmp(mean+prefix,"running_mean") || !state_key(var,mean,prefix) ||
        strcmp(var+prefix,"running_var")) return NULL;
    for (size_t i = 0; i < g->values; ++i) {
        binding *v = g->value+i;
        if (v->scalar_buffer && state_key(v->key,mean,prefix) &&
            !strcmp(v->key+prefix,"num_batches_tracked")) return v;
    }
    return NULL;
}

/* In-place ATen results can feed later increments. Resolve each name
 * directly to its original registered buffer. Keep these aliases private
 * to mutation folding so ordinary tensor reads cannot use stale data. */
static binding *counter_reference(const mlc_graph *g, const shapes *env, const char *name) {
    if (!name) return NULL;
    for (size_t i=env->aliases;i--;)
        if (!strcmp(env->alias[i].name,name)) return env->alias[i].base;
    return (binding *)mg_lookup(g,name);
}

static binding *increment(const mlc_graph *g, const shapes *env, const mlc_json *args) {
    const char *name = tensor_name(mlc_json_get(mlc_json_at(args,0),"arg"));
    binding *value = counter_reference(g,env,name);
    int64_t delta;
    if (!value || !value->scalar_buffer || value->batches < 0 ||
        (args->count != 2 && args->count != 3)) return NULL;
    for (size_t i = 1; i < args->count; ++i)
        if (!integer_arg(env,mlc_json_get(mlc_json_at(args,i),"arg"),&delta) || delta != 1)
            return NULL;
    return value;
}

/* Only decode integer state as indices when it is actually used by an
 * index operator. Existing integer state in arithmetic retains F32 views. */
static int bind_indices(const mlc_weights *weights, const mlc_tensor *tensor) {
    binding *v = (binding *)tensor;
    if (tensor->indices) return 1;
    if (!v->key) return 0;
    const mlc_weight *w = mlc_weights_find(weights,v->key);
    if (!w || (w->dtype != MLC_I64 && w->dtype != MLC_I32)) return 0;
    int64_t *ids = calloc(w->count ? w->count : 1,sizeof *ids);
    if (!ids) return 0;
    v->tensor.indices = ids;
    if (w->dtype == MLC_I64) return !mlc_weight_copy(w,ids,w->count*sizeof *ids);
    int32_t *tmp = calloc(w->count ? w->count : 1,sizeof *tmp);
    if (!tmp) return 0;
    int rc = mlc_weight_copy(w,tmp,w->count*sizeof *tmp);
    if (!rc) for (size_t i=0;i<w->count;++i) ids[i] = tmp[i];
    free(tmp);
    return !rc;
}

static const char *compile(mlc_graph *g, const mlc_json *root, const mlc_weights *w, shapes *env,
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
        why = declare(g, meta, *where, key, env, !key);
        if (why) return why;
        mlc_tensor *t = &g->value[i].tensor;
        if (!key) g->input[g->inputs++] = t;
        else {
            const mlc_json *grad = mlc_json_get(mlc_json_get(meta, *where), "requires_grad");
            g->value[i].trainable = mlc_json_get(inputs->index[i], "parameter") &&
                                    grad && grad->kind == MLC_JSON_BOOL && grad->text[0] == 't';
            const mlc_weight *p = mlc_weights_find(w, key);
            if (!p || p->rank != t->rank || memcmp(t->shape, p->shape, t->rank * sizeof(size_t)))
                return "missing parameter or shape mismatch";
            if (p->dtype != MLC_I32 && p->dtype != MLC_I64 &&
                mlc_weight_f32(p,t->data,t->count)) return "parameter conversion failed";
            if (p->dtype == MLC_I64 && !p->rank &&
                mlc_json_get(inputs->index[i],"buffer")) {
                if (mlc_weight_copy(p,&g->value[i].batches,sizeof(int64_t)))
                    return "integer state conversion failed";
                g->value[i].scalar_buffer = 1;
            }
        }
    }
    g->symbols = env->used;
    if (g->symbols) {
        g->bounds = malloc(2*g->symbols*sizeof(size_t));
        if (!g->bounds) return "cannot allocate symbol bounds";
        for (size_t i = 0; i < g->symbols; ++i) {
            g->bounds[2*i] = env->table[i].low;
            g->bounds[2*i+1] = env->table[i].high;
        }
    }
    if (env->bound && env->count != g->symbols) return "unexpected input symbol binding";
    size_t scratch = 0;
    binding *pending = NULL;
    for (size_t i = 0; i < nodes->count; ++i) {
        const mlc_json *node = nodes->index[i];
        const mlc_json *outs = array(node, "outputs");
        const mlc_json *args = array(node, "inputs");
        *where = tensor_name(mlc_json_at(outs, 0));
        *target = mg_string(mlc_json_get(node, "target"));
        if (!*target || !args || !outs || outs->count != 1) return "expected a single-output ATen node";
        if (!strcmp(*target,"torch.ops.aten.add_.Tensor")) {
            if (pending || !*where || counter_reference(g,env,*where) ||
                !(pending=increment(g,env,args))) return "unsupported mutable buffer update";
            if (!env->alias) env->alias = calloc(nodes->count,sizeof *env->alias);
            if (!env->alias) return "cannot allocate buffer aliases";
            env->alias[env->aliases++] = (counter_alias){*where,pending};
            continue;
        }
        if (!*where) {
            const mlc_json *sym = mlc_json_get(mlc_json_at(outs, 0), "as_sym_int");
            *where = mg_string(mlc_json_get(sym, "as_name"));
            if (!*where) return "unsupported non-tensor output";
            if (!env->scalar) env->scalar = calloc(nodes->count, sizeof(scalar));
            if (!env->scalar) return "cannot allocate shape scalars";
            if (!fold_integer(env, g, *target, args, *where)) return "unsupported integer shape node";
            continue;
        }
        const char *why = declare(g, meta, *where, NULL, env, 0);
        if (why) return why;
        mg_step *s = &g->step[g->steps++];
        /* Hide this definition until all of its operands have been bound. */
        s->y = &g->value[--g->values].tensor;
        why = mg_prepare(s, g, *target, args);
        ++g->values;
        if (why) return why;
        int lookup = !strcmp(s->target,"embedding.default") || !strcmp(s->target,"gather.default");
        if (lookup && !bind_indices(w,s->w)) return "expected an integer index tensor";
        const mlc_tensor *inputs_used[] = {s->x,lookup ? NULL : s->w,s->bias,s->mean,s->var,s->mask};
        for (size_t j=0;j<sizeof inputs_used/sizeof *inputs_used;++j) if (inputs_used[j]) {
            if (!inputs_used[j]->data) return "unsupported integer tensor operation";
            ((binding *)inputs_used[j])->arithmetic = 1;
        }
        if (!strcmp(s->target,"batch_norm.default")) {
            binding *tracker = batch_counter(g,s);
            if (pending && (pending != tracker || !s->training)) return "unmatched batch counter";
            if (tracker && (pending || !s->training)) {
                if (tracker->batches < 0) return "invalid batch counter";
                tracker->is_counter = 1;
                s->counter = &tracker->tensor;
            }
            pending = NULL;
        }
        if ((!strcmp(s->target, "view.default") || !strcmp(s->target, "reshape.default")) &&
            !reshape_matches(env, args, s->y)) return "reshape dimensions do not match output";
        if (s->parts) for (size_t j=0;j<s->n;++j) {
            if (!s->parts[j]->data) return "unsupported integer concatenation";
            ((binding *)s->parts[j])->arithmetic = 1;
        }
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
    if (pending) return "unmatched buffer mutation";
    for (size_t i=0;i<inputs->count;++i) {
        binding *v = g->value+i;
        if (!v->key) continue;
        const mlc_weight *p = mlc_weights_find(w,v->key);
        if (v->tensor.indices && !v->arithmetic) {
            free(v->tensor.data);
            v->tensor.data = NULL;
        } else if ((p->dtype == MLC_I32 || p->dtype == MLC_I64) &&
                   mlc_weight_f32(p,v->tensor.data,p->count)) return "integer parameter conversion failed";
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

static int create(const mlc_weights *w, shapes env, mlc_graph **out, char *error, size_t capacity) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    size_t length;
    const uint8_t *bytes = mlc_weights_graph(w, &length);
    mlc_json *root = mlc_json_parse(bytes, length);
    mlc_graph *g = calloc(1, sizeof *g);
    const char *where = NULL, *target = NULL;
    env.ranges = mlc_json_get(root, "range_constraints");
    const char *why = g ? compile(g, root, w, &env, &where, &target) : "cannot allocate graph";
    free(env.alias);
    free(env.table);
    free(env.scalar);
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

int mlc_graph_create(const mlc_weights *w, mlc_graph **out, char *error, size_t capacity) {
    return create(w, (shapes){0}, out, error, capacity);
}

int mlc_graph_create_bound(const mlc_weights *w, const size_t *sizes, size_t count,
                           mlc_graph **out, char *error, size_t capacity) {
    if (count && !sizes) {
        if (out) *out = NULL;
        if (error && capacity) snprintf(error, capacity, "missing input symbol bindings");
        return MLC_INVALID;
    }
    return create(w, (shapes){.sizes = sizes, .count = count, .bound = 1}, out, error, capacity);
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
    int rc = MLC_OK;
    for (size_t i = 0; !rc && i < g->steps; ++i)
        if (g->step[i].y->count) rc = mg_execute(g->step+i,threads,g->scratch,team);
    if (team) mg_close(team);
    return rc;
}
