#include "mlc_native.h"
#if MLC_TORCH_GRAPH_VALUES >= 2
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Lower only operations whose semantics are preserved by the native
 * layout. The torch compiler has already validated all ATen arguments. */
static size_t operation(const char *name) {
    static const struct { const char *name; size_t op; } table[] = {
        {"linear.default", MLC_LINEAR_OP}, {"matmul.default", MLC_MATMUL},
        {"mm.default", MLC_MATMUL}, {"bmm.default", MLC_MATMUL},
        {"add.Tensor", MLC_ADD}, {"add.Scalar", MLC_ADD},
        {"sub.Tensor", MLC_SUB}, {"sub.Scalar", MLC_SUB},
        {"mul.Tensor", MLC_MUL}, {"mul.Scalar", MLC_MUL},
        {"div.Tensor", MLC_DIV}, {"div.Scalar", MLC_DIV},
        {"tanh.default", MLC_TANH}, {"silu.default", MLC_SILU_OP},
        {"relu.default", MLC_RELU}, {"sigmoid.default", MLC_SIGMOID},
        {"mean.default", MLC_MEAN}, {"mean.dim", MLC_MEAN},
        {"sum.default", MLC_SUM}, {"sum.dim_IntList", MLC_SUM},
        {"pow.Tensor_Scalar", MLC_POW}, {"pow.Tensor_Tensor", MLC_POW},
        {"leaky_relu.default", MLC_LEAKY_RELU}, {"neg.default", MLC_NEG},
        {"abs.default", MLC_ABS}, {"exp.default", MLC_EXP}, {"log.default", MLC_LOG},
        {"sqrt.default", MLC_SQRT}, {"rsqrt.default", MLC_RSQRT},
        {"gelu.default", MLC_GELU}, {"softmax.int", MLC_SOFTMAX},
        {"log_softmax.int", MLC_LOG_SOFTMAX}, {"layer_norm.default", MLC_LAYER_NORM},
        {"clone.default", MLC_RESHAPE}, {"alias.default", MLC_RESHAPE},
        {"contiguous.default", MLC_RESHAPE}, {"lift_fresh_copy.default", MLC_RESHAPE},
        {"view.default", MLC_RESHAPE}, {"reshape.default", MLC_RESHAPE},
        {"squeeze.dim", MLC_RESHAPE}, {"squeeze.default", MLC_RESHAPE},
        {"unsqueeze.default", MLC_RESHAPE}, {"flatten.using_ints", MLC_RESHAPE},
        {"dropout.default", MLC_RESHAPE}, {"detach.default", MLC_DETACH},
        {"transpose.int", MLC_PERMUTE}, {"permute.default", MLC_PERMUTE},
        {"t.default", MLC_PERMUTE}, {"numpy_T.default", MLC_PERMUTE},
        {"select.int", MLC_SELECT}, {"cat.default", MLC_CAT},
        {"conv2d.default", MLC_CONV2D}, {"avg_pool2d.default", MLC_AVG_POOL2D},
        {"max_pool2d.default", MLC_MAX_POOL2D}, {"adaptive_avg_pool2d.default", MLC_ADAPTIVE_AVG_POOL2D}
    };
    for (size_t i = 0; i < sizeof table / sizeof *table; ++i)
        if (!strcmp(name, table[i].name)) return table[i].op;
    return SIZE_MAX;
}

typedef struct {
    const mlc_graph *graph;
    mlc_node *nodes;
    mlc_attr *attrs;
    float *scalars;
    size_t length, capacity;
    int rc;
} builder;

/* Keep a single declaration path for native and imported operators. Emit
 * count-only first so the final node IDs are stable without reallocations. */
static size_t push(builder *b, mlc_node n) {
    size_t id = b->length;
    if (id == SIZE_MAX || (b->nodes && id >= b->capacity)) {
        b->rc = MLC_OVERFLOW;
        return 0;
    }
    ++b->length;
    if (b->nodes) b->nodes[id] = n;
    return id;
}

static size_t *attributes(builder *b, size_t count) {
    if (!b->attrs || b->rc) return NULL;
    size_t *p = calloc(count,sizeof *p);
    if (!p) b->rc = MLC_SHORT;
    else b->attrs[b->length-1] = (mlc_attr){count,p};
    return p;
}

static size_t scalar(builder *b, float x) {
    size_t id = push(b,(mlc_node){MLC_CONSTANT,1,1,1});
    if (b->scalars && !b->rc) b->scalars[id] = x;
    return id;
}

static size_t pad(size_t rank) { return rank < 3 ? 3-rank : 0; }

static size_t shaped(builder *b, size_t value, const mlc_tensor *t, size_t op, size_t input) {
    size_t left = pad(t->rank), rank = left+t->rank;
    size_t shape[] = {1,1,1};
    int symbolic = 0;
    size_t extra = 0;
    for (size_t j = 0; j < t->rank; ++j) {
        if (mlc_graph_dimension_symbol(b->graph,value,j)) symbolic = 1;
        if (rank == 3) shape[left+j] = t->shape[j];
#if MLC_TORCH_GRAPH_VALUES >= 3
        size_t words;
        mlc_graph_dimension_program(b->graph,value,j,&words);
        if (words > SIZE_MAX - extra) { b->rc = MLC_OVERFLOW; return 0; }
        extra += words;
#endif
    }
    if (op != MLC_RESHAPE && rank == 3 && !symbolic)
        return push(b,(mlc_node){op,shape[0],shape[1],shape[2]});
    size_t mode = (size_t)symbolic;
#if MLC_TORCH_GRAPH_VALUES >= 3
    if (extra || (symbolic && (op == MLC_INPUT || op == MLC_INDEX_INPUT))) mode = 2;
#endif
    /* Layout 2 keeps the same extent and symbol prefix as layout 1.
     * Inputs append lower/upper bounds. Reshapes append one word count
     * per axis, then the concatenated checked integer expressions. */
    size_t fields = mode == 2 && (op == MLC_INPUT || op == MLC_INDEX_INPUT) ? 4 : mode+1;
    if (rank > (SIZE_MAX-extra)/fields) { b->rc = MLC_OVERFLOW; return 0; }
    size_t id = push(b,(mlc_node){op,input,mode == 2 ? rank : 0,mode});
    size_t *d = attributes(b,rank*fields + extra);
    if (!d) return id;
    for (size_t j = 0; j < left; ++j) d[j] = 1;
#if MLC_TORCH_GRAPH_VALUES >= 3
    size_t at = rank*fields;
#endif
    for (size_t j = 0; j < t->rank; ++j) {
        size_t k = left+j;
        d[k] = mlc_graph_dimension_derived(b->graph,value,j) ? 0 : t->shape[j];
        if (!mode) continue;
        size_t slot = mlc_graph_dimension_symbol(b->graph,value,j);
        d[rank+k] = slot;
#if MLC_TORCH_GRAPH_VALUES >= 3
        if ((op == MLC_INPUT || op == MLC_INDEX_INPUT) && slot) {
            b->rc = mlc_graph_symbol_range(b->graph,slot,d+2*rank+k,d+3*rank+k);
            if (b->rc) break;
        } else if (op == MLC_RESHAPE && mode == 2) {
            size_t words;
            const size_t *code = mlc_graph_dimension_program(b->graph,value,j,&words);
            d[2*rank+k] = words;
            if (words) memcpy(d+at,code,words*sizeof(size_t));
            at += words;
        }
#endif
    }
    return id;
}

/* NCHW channel vectors need trailing singleton axes for broadcasting. */
static size_t channel(builder *b, size_t id, size_t rank, size_t axis) {
    if (axis == rank-1) return id;
    size_t out = push(b,(mlc_node){MLC_RESHAPE,id,0,0});
    size_t *d = attributes(b,rank);
    if (d) for (size_t j = 0; j < rank; ++j) d[j] = j != axis;
    return out;
}

static size_t affine(builder *b, size_t x, const mlc_graph_value *v, const size_t *ids,
                     size_t channel_rank) {
    if (v->other != SIZE_MAX) {
        size_t w = ids[v->other];
        if (channel_rank) w = channel(b,w,channel_rank,1);
        x = push(b,(mlc_node){MLC_MUL,x,w,0});
    }
    if (v->bias != SIZE_MAX) {
        size_t bias = ids[v->bias];
        if (channel_rank) bias = channel(b,bias,channel_rank,1);
        x = push(b,(mlc_node){MLC_ADD,x,bias,0});
    }
    return x;
}

static size_t lower(builder *b, size_t i, const mlc_graph_value *v, const size_t *ids) {
    const mlc_tensor *t = v->tensor;
    if (!t->count) { b->rc = MLC_INVALID; return 0; }
#if MLC_TORCH_GRAPH_VALUES >= 4
    mlc_graph_training state;
    mlc_graph_training_at(b->graph,i,&state);
    if (state.is_counter) return push(b,(mlc_node){MLC_BATCH_COUNT,
        (uint32_t)state.batches,(uint32_t)(state.batches >> 32),0});
#endif
    if (!v->target) {
        size_t kind = !v->key ? MLC_INPUT : v->trainable ? MLC_PARAMETER : MLC_CONSTANT;
        if (t->indices) kind = v->key ? MLC_INDEX_CONSTANT : MLC_INDEX_INPUT;
        return shaped(b,i,t,kind,0);
    }
    mlc_graph_attrs a;
    mlc_graph_attributes(b->graph,i,&a);
    size_t op = operation(v->target);
    if (op == MLC_CAT) {
        size_t result = 0;
        for (size_t j = 0; j < a.length; ++j) {
            size_t next = ids[mlc_graph_value_id(b->graph,a.parts[j])];
            result = j ? push(b,(mlc_node){MLC_CAT,result,next,a.axis+pad(t->rank)}) : next;
        }
        if (a.length == 1) result = shaped(b,i,t,MLC_RESHAPE,result);
        return result;
    }
    size_t x = ids[v->x], w = v->other == SIZE_MAX ? 0 : ids[v->other];
    mlc_graph_value src;
    mlc_graph_value_at(b->graph,v->x,&src);
    size_t r = src.tensor->rank, left = pad(r);
#if MLC_TORCH_GRAPH_VALUES >= 4
    if (!strcmp(v->target,"embedding.default")) {
        mlc_graph_value indices;
        mlc_graph_value_at(b->graph,v->other,&indices);
        mlc_graph_sequence cfg;
        mlc_graph_sequence_at(b->graph,i,&cfg);
        size_t output = push(b,(mlc_node){MLC_EMBEDDING,x,w,indices.tensor->rank});
        size_t *p = attributes(b,2);
        if (p) { p[0] = cfg.padding; p[1] = (size_t)cfg.frequency; }
        return output;
    }
    if (!strcmp(v->target,"gather.default")) {
        mlc_graph_sequence cfg;
        mlc_graph_sequence_at(b->graph,i,&cfg);
        return push(b,(mlc_node){MLC_GATHER,x,w,cfg.axis+left});
    }
    if (!strcmp(v->target,"scaled_dot_product_attention.default")) {
        mlc_graph_sequence cfg;
        mlc_graph_sequence_at(b->graph,i,&cfg);
        size_t output = push(b,(mlc_node){MLC_ATTENTION,x,w,ids[v->bias]});
        size_t *p = attributes(b,7);
        if (p) {
            p[0] = cfg.mask == SIZE_MAX ? 0 : ids[cfg.mask]+1;
            p[1] = (size_t)cfg.boolean;
            p[2] = (size_t)cfg.causal;
            p[3] = (size_t)cfg.gqa;
            p[4] = (size_t)cfg.has_scale;
            p[5] = mlc_float_attr(cfg.scale);
            p[6] = mlc_float_attr(cfg.dropout);
        }
        return output;
    }
    if (!strcmp(v->target,"dropout.default"))
        return push(b,(mlc_node){MLC_DROPOUT,x,mlc_float_attr(state.probability),!state.training});
#endif
    if (op == MLC_RESHAPE) return shaped(b,i,t,op,x);
    if (op == MLC_PERMUTE) {
        size_t result = push(b,(mlc_node){op,x,0,0});
        size_t *d = attributes(b,r+left);
        if (d) {
            for (size_t j = 0; j < left; ++j) d[j] = j;
            for (size_t j = 0; j < r; ++j) d[j+left] = a.axes[j]+left;
        }
        return result;
    }
    if (op == MLC_SELECT)
        return push(b,(mlc_node){a.from_end ? MLC_SELECT_END : op,x,a.axis+left,a.index});
    if (op == MLC_SUM || op == MLC_MEAN) {
        size_t axes = 0;
        for (size_t j = 0; j < r; ++j) axes += !a.axes[j];
        if (axes == r && (!a.keep || r <= 3)) return push(b,(mlc_node){op,x,0,0});
        size_t reduction = op == MLC_SUM ? MLC_SUM_AXIS : MLC_MEAN_AXIS;
        for (size_t j = r, rank = r; j--;) {
            if (a.axes[j]) continue;
            x = push(b,(mlc_node){reduction,x,j+pad(rank),(size_t)a.keep});
            if (!a.keep) --rank;
        }
        return x;
    }
    if (op == MLC_SOFTMAX || op == MLC_LOG_SOFTMAX)
        return push(b,(mlc_node){op,x,a.axis+left,0});
    if (op == MLC_LAYER_NORM) {
        size_t eps = scalar(b,v->alpha);
        x = push(b,(mlc_node){op,x,eps,a.axis+left});
        return affine(b,x,v,ids,0);
    }
    if (!strcmp(v->target,"batch_norm.default")) {
#if MLC_TORCH_GRAPH_VALUES >= 4
        mlc_graph_value mean_state, var_state;
        int buffered = a.mean == SIZE_MAX ||
            (a.mean != a.variance && !mlc_graph_value_at(b->graph,a.mean,&mean_state) &&
             !mlc_graph_value_at(b->graph,a.variance,&var_state) &&
             mean_state.key && var_state.key && !mean_state.trainable && !var_state.trainable);
        if (state.training || buffered) {
            mlc_node norm = {MLC_BATCH_STATS,x,0,0};
            if (a.mean != SIZE_MAX) norm = (mlc_node){MLC_BATCH_NORM,x,ids[a.mean],ids[a.variance]};
            x = push(b,norm);
            size_t *cfg = attributes(b,5);
            if (cfg) {
                cfg[0] = left+1;
                cfg[1] = mlc_float_attr(v->alpha);
                cfg[2] = mlc_float_attr(state.momentum);
                cfg[3] = !state.training;
                cfg[4] = state.counter == SIZE_MAX ? 0 : ids[state.counter]+1;
            }
            return affine(b,x,v,ids,r);
        }
#endif
        /* Functional eval may pass running state as ordinary graph inputs.
         * Keep these tensors as explicit operands with no state updates. */
        size_t mean = channel(b,ids[a.mean],r,1), eps = scalar(b,v->alpha);
        size_t var = push(b,(mlc_node){MLC_ADD,ids[a.variance],eps,0});
        size_t inv = push(b,(mlc_node){MLC_RSQRT,var,0,0});
        inv = channel(b,inv,r,1);
        x = push(b,(mlc_node){MLC_SUB,x,mean,0});
        x = push(b,(mlc_node){MLC_MUL,x,inv,0});
        return affine(b,x,v,ids,r);
    }
    if (op == SIZE_MAX) { b->rc = MLC_INVALID; return 0; }
    if (op >= MLC_CONV2D) {
        x = push(b,(mlc_node){op,x,w,0});
        size_t count = op == MLC_ADAPTIVE_AVG_POOL2D ? 2 : 12;
        size_t *d = attributes(b,count);
        if (d) memcpy(d,a.spatial,count*sizeof(size_t));
        if (v->bias != SIZE_MAX) {
            size_t bias = channel(b,ids[v->bias],r,r-3);
            x = push(b,(mlc_node){MLC_ADD,x,bias,0});
        }
        return x;
    }
    if (op == MLC_MATMUL) {
        mlc_graph_value rhs;
        mlc_graph_value_at(b->graph,v->other,&rhs);
        if (rhs.tensor->rank == 1) {
            w = push(b,(mlc_node){MLC_PERMUTE,w,0,0});
            size_t *d = attributes(b,3);
            if (d) { d[1] = 2; d[2] = 1; }
        }
        x = push(b,(mlc_node){op,x,w,0});
        return r == 1 || rhs.tensor->rank == 1 ? shaped(b,i,t,MLC_RESHAPE,x) : x;
    }
    if (op == MLC_LINEAR_OP && v->bias != SIZE_MAX)
        return push(b,(mlc_node){MLC_AFFINE,x,w,ids[v->bias]});
    if (op == MLC_ADD || op == MLC_SUB || op == MLC_MUL || op == MLC_DIV || op == MLC_POW) {
        float scale = op == MLC_ADD || op == MLC_SUB ? v->alpha : 1;
        if (v->other == SIZE_MAX) w = scalar(b,scale*v->scalar);
        else if (scale != 1) {
            size_t factor = scalar(b,scale);
            w = push(b,(mlc_node){MLC_MUL,w,factor,0});
        }
    }
    if (op == MLC_GELU && a.approximate) op = MLC_GELU_TANH;
    if (op == MLC_LEAKY_RELU) w = scalar(b,v->alpha);
    return push(b,(mlc_node){op,x,w,0});
}

int mlc_native_import(const mlc_graph *graph, size_t *ids, size_t capacity,
                      mlc_native **out, char *error, size_t error_capacity) {
    if (!out) return MLC_INVALID;
    *out = NULL;
    if (error && error_capacity) *error = 0;
    size_t count = mlc_graph_value_count(graph);
    if (!count || !ids || capacity < count) return MLC_INVALID;
    builder b = {.graph = graph};
    mlc_native *model = NULL;
    for (unsigned pass = 0; pass < 2; ++pass) {
        b.length = 0;
        for (size_t i = 0; i < count; ++i) {
            mlc_graph_value v;
            mlc_graph_value_at(graph,i,&v);
            ids[i] = lower(&b,i,&v,ids);
            if (b.rc) {
                if (error && error_capacity)
                    snprintf(error,error_capacity,"%s (%s): cannot lower tensor",v.tensor->name,
                             v.target ? v.target : "input");
                goto done;
            }
        }
        if (pass) break;
        b.capacity = b.length;
        b.nodes = calloc(b.length,sizeof *b.nodes);
        b.attrs = calloc(b.length,sizeof *b.attrs);
        b.scalars = calloc(b.length,sizeof *b.scalars);
        if (!b.nodes || !b.attrs || !b.scalars) { b.rc = MLC_SHORT; goto done; }
    }
    b.rc = mlc_native_create_ex(b.nodes,b.attrs,b.length,&model);
    if (b.rc) {
        if (error && error_capacity) snprintf(error,error_capacity,"incompatible native graph (%d)",b.rc);
        goto done;
    }
    for (size_t i = 0, j = 0; i < count; ++i) {
        mlc_graph_value v;
        mlc_graph_value_at(graph,i,&v);
        const mlc_tensor *t = v.tensor;
        for (; j < ids[i]; ++j)
            if (b.nodes[j].op == MLC_CONSTANT)
                mlc_native_tensor(model,j)->data[0] = b.scalars[j];
        const mlc_view *view = mlc_native_tensor(model,j++);
        if (view->rank != t->rank+pad(t->rank)) b.rc = MLC_INVALID;
        for (size_t d = 0; !b.rc && d < view->rank; ++d) {
            size_t expected = d < pad(t->rank) ? 1 : t->shape[d-pad(t->rank)];
            if (view->dims[d] && view->dims[d] != expected) b.rc = MLC_INVALID;
        }
        if (b.rc) {
            if (error && error_capacity) snprintf(error,error_capacity,"%s: incompatible native shape",t->name);
            goto done;
        }
        if (v.key && t->indices) memcpy(view->indices,t->indices,t->count*sizeof(int64_t));
        else if (v.key) memcpy(view->data,t->data,t->count*sizeof(float));
    }
    *out = model;
done:
    if (b.rc) mlc_native_free(model);
    if (b.attrs) for (size_t i = 0; i < b.capacity; ++i) free((void *)b.attrs[i].values);
    free(b.attrs);
    free(b.scalars);
    free(b.nodes);
    return b.rc;
}
#endif
