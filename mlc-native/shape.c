#include "internal.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

/* Zero denotes an unresolved extent only during model construction.
 * A workspace checks the exact dimensions again before allocating data. */
static int different(size_t a, size_t b) { return a && b && a != b; }

static int dense(mlc_view *v) {
    size_t known = 1, stride = 1;
    for (size_t i = v->rank; i--;) {
        size_t width = v->dims[i];
        if (width > SIZE_MAX / sizeof(float) / known) return MLC_OVERFLOW;
        if (width) known *= width;
        v->strides[i] = stride;
        stride *= width;
    }
    v->count = stride;
    if (v->rank > 3) {
        size_t k = v->rank-3;
        v->shape[0] = 1;
        for (size_t j = 0; j <= k; ++j) v->shape[0] *= v->dims[j];
        v->shape[1] = v->dims[k+1];
        v->shape[2] = v->dims[k+2];
        memcpy(v->stride,v->strides+k,sizeof v->stride);
    }
    return MLC_OK;
}

static int allocate(mlc_view *y, size_t rank) {
    if (rank < 3) return MLC_INVALID;
    if (rank > SIZE_MAX / (2 * sizeof(size_t))) return MLC_OVERFLOW;
    if (y->rank && rank != y->rank) return MLC_INVALID;
    if (rank == 3) {
        y->dims = y->shape;
        y->strides = y->stride;
    } else {
        if (!y->dims) {
            y->dims = malloc(2 * rank * sizeof(size_t));
            if (!y->dims) return MLC_SHORT;
        }
        y->strides = y->dims + rank;
    }
    y->dtype = MLC_F32;
    y->device = MLC_CPU;
    y->rank = rank;
    return MLC_OK;
}

static int declare(mlc_view *y, const mlc_view *source, mlc_node n,
                   mlc_attr attr, const size_t *dims, size_t symbols) {
    const size_t legacy[] = {n.a,n.b,n.c};
    int explicit_ids = attr.count && n.c;
    int extended = attr.count && n.c == 2;
    size_t rank = extended ? n.b : attr.count ? attr.count / (1 + explicit_ids) : 3;
    if (attr.count && ((!source && n.a) || (!extended && n.b) || n.c > 2 ||
        (n.c == 1 && (attr.count & 1)) || (explicit_ids && !source && n.op != MLC_INPUT)))
        return MLC_INVALID;
    if (source && !attr.count) return MLC_INVALID;
    if (extended && (rank > attr.count / 3 || (!source &&
        (attr.count % 4 || rank != attr.count / 4)))) return MLC_INVALID;
    int rc = allocate(y, rank);
    if (rc) return rc;
    const size_t *shape = attr.count ? attr.values : legacy;
    size_t infer = rank, at = extended ? rank*3 : 0;
    for (size_t j = 0; j < rank; ++j) {
        size_t symbol = explicit_ids ? shape[rank+j] :
                        n.op == MLC_INPUT && !shape[j] ? j+1 : 0;
        if (extended && source && shape[2*rank+j]) {
#if MLC_TORCH_GRAPH_VALUES >= 3
            size_t words = shape[2*rank+j];
            if (symbol || shape[j] || words > attr.count - at) return MLC_INVALID;
            rc = mlc_graph_evaluate_dimension(shape+at,words,dims,symbols,y->dims+j);
            if (rc) return rc;
            at += words;
            continue;
#else
            return MLC_INVALID;
#endif
        }
        if (extended && !source) {
            size_t lo = shape[2*rank+j], hi = shape[3*rank+j];
            if ((!symbol && (lo || hi)) || shape[j] < lo || (hi && shape[j] > hi))
                return MLC_INVALID;
        }
        if (symbol) {
            if ((dims || source) && symbol > symbols) return MLC_INVALID;
            y->dims[j] = dims ? dims[symbol-1] : 0;
        } else {
            y->dims[j] = shape[j];
            if (!shape[j]) {
                if (extended || !source || infer != rank) return MLC_INVALID;
                infer = j;
                y->dims[j] = 1;
            }
        }
    }
    if (extended && source && at != attr.count) return MLC_INVALID;
    rc = dense(y);
    if (rc || !source) return rc;
    if (infer != rank) {
        if (y->count && source->count % y->count) return MLC_INVALID;
        y->dims[infer] = y->count ? source->count / y->count : 0;
        return dense(y);
    }
    return different(source->count, y->count) ? MLC_INVALID : MLC_OK;
}

static size_t dim(const mlc_view *x, size_t remaining) {
    return remaining > x->rank ? 1 : x->dims[x->rank-remaining];
}

static int combine(mlc_view *y, const mlc_view *a, const mlc_view *b, mlc_node n) {
    size_t rank = a->rank > b->rank ? a->rank : b->rank;
    int rc = allocate(y, rank);
    if (rc) return rc;
    int mat = n.op == MLC_MATMUL || n.op == MLC_AFFINE || n.op == MLC_LINEAR_OP;
    for (size_t j = 0; j < rank - 2u*mat; ++j) {
        size_t x = dim(a, rank-j), z = dim(b, rank-j);
        if (x != 1 && z != 1 && different(x,z)) return MLC_INVALID;
        y->dims[j] = x == 1 ? z : z == 1 ? x : x ? x : z;
    }
    if (mat) {
        int affine = n.op != MLC_MATMUL;
        if (different(dim(a,1),dim(b,2-affine))) return MLC_INVALID;
        y->dims[rank-2] = dim(a,2);
        y->dims[rank-1] = dim(b,1+affine);
    }
    return dense(y);
}

size_t mlc_float_attr(float value) {
    uint32_t bits;
    memcpy(&bits,&value,sizeof bits);
    return bits;
}

float mlc_attr_float(size_t value) {
    uint32_t bits = (uint32_t)value;
    float result;
    memcpy(&result,&bits,sizeof result);
    return result;
}

static mlc_attention_tensor attn_view(mlc_view *v) {
    return (mlc_attention_tensor){v->rank,v->dims,v->data,v->grad};
}

mlc_attention mlc_native_attention(mlc_view *v, size_t id, mlc_node n, const size_t *p) {
    mlc_attention a = {.q=attn_view(v+n.a),.k=attn_view(v+n.b),.v=attn_view(v+n.c),
        .y=attn_view(v+id),.scale=mlc_attr_float(p[5]),.dropout=mlc_attr_float(p[6]),
        .boolean=(int)p[1],.causal=(int)p[2],.gqa=(int)p[3],.has_scale=(int)p[4]};
    if (p[0]) {
        a.mask = attn_view(v+(p[0]-1));
        if (a.boolean) a.mask.grad = NULL;
    }
    return a;
}

static int indexed(mlc_view *v, mlc_view *y, mlc_node n, mlc_attr attr) {
    const mlc_view *x = v+n.a, *ids = v+n.b;
    if (ids->dtype != MLC_I64 || x->dtype != MLC_F32) return MLC_INVALID;
    if (n.op == MLC_GATHER) {
        if (attr.count || x->rank != ids->rank || n.c >= x->rank) return MLC_INVALID;
        int rc = allocate(y,x->rank);
        if (rc) return rc;
        for (size_t j=0;j<x->rank;++j) {
            if (j != n.c && x->dims[j] && ids->dims[j] > x->dims[j]) return MLC_INVALID;
            y->dims[j] = ids->dims[j];
        }
    } else {
        if (x->rank != 3 || different(x->dims[0],1) || n.c > ids->rank ||
            (attr.count && (attr.count != 2 || attr.values[1] > 1 ||
                (x->dims[1] && attr.values[0] > x->dims[1])))) return MLC_INVALID;
        for (size_t j=0;j<ids->rank-n.c;++j)
            if (different(ids->dims[j],1)) return MLC_INVALID;
        size_t rank = n.c < 2 ? 3 : n.c+1;
        int rc = allocate(y,rank);
        if (rc) return rc;
        for (size_t j=0;j<rank-1;++j)
            y->dims[j] = j+n.c < rank-1 ? 1 : ids->dims[ids->rank+j+1-rank];
        y->dims[rank-1] = x->dims[2];
    }
    return dense(y);
}

int mlc_infer_shape(mlc_native *m, mlc_view *v, size_t id, const size_t *dims) {
    mlc_node n = m->nodes[id];
    mlc_attr attr = m->attrs[id];
    size_t op = n.op;
    mlc_view *y = v + id;
    if (op == MLC_INDEX_INPUT || op == MLC_INDEX_CONSTANT) {
        n.op = op == MLC_INDEX_INPUT ? MLC_INPUT : MLC_CONSTANT;
        int rc = declare(y,NULL,n,attr,dims,m->symbols);
        if (rc) return rc;
        y->dtype = MLC_I64;
        return y->count > SIZE_MAX/sizeof(int64_t) ? MLC_OVERFLOW : MLC_OK;
    }
    if (op == MLC_EMBEDDING || op == MLC_GATHER) return indexed(v,y,n,attr);
    if (op == MLC_ATTENTION) {
        const size_t *p = attr.values;
        if (attr.count != 7 || p[0] > id || (p[0] && v[p[0]-1].dtype != MLC_F32) ||
            p[1] > 1 || p[2] > 1 || p[3] > 1 || p[4] > 1 || p[5] > UINT32_MAX ||
            p[6] > UINT32_MAX || !isfinite(mlc_attr_float(p[5]))) return MLC_INVALID;
        size_t rank = v[n.a].rank;
        if (rank < v[n.b].rank) rank = v[n.b].rank;
        if (rank < v[n.c].rank) rank = v[n.c].rank;
        int rc = allocate(y,rank);
        if (rc) return rc;
        mlc_attention a = mlc_native_attention(v,id,n,p);
        size_t scratch;
        rc = mlc_attention_shape(&a,y->dims,&scratch);
        return rc ? rc : dense(y);
    }
    if (op == MLC_BATCH_COUNT) {
        if (n.a > UINT32_MAX || n.b > UINT32_MAX || n.c || attr.count) return MLC_INVALID;
        n = (mlc_node){MLC_CONSTANT,1,1,1};
        return declare(y,NULL,n,attr,dims,m->symbols);
    }
    if (op <= MLC_PARAMETER || op == MLC_CONSTANT || op == MLC_RESHAPE)
        return declare(y, op == MLC_RESHAPE ? v + n.a : NULL, n, attr, dims, m->symbols);
    const mlc_view *a = v+n.a;
    size_t r = a->rank;
    if (op == MLC_BATCH_NORM || op == MLC_BATCH_STATS || op == MLC_DROPOUT) {
        if (op == MLC_DROPOUT) {
            float p = mlc_attr_float(n.b);
            if (attr.count || n.b > UINT32_MAX || n.c > 1 || mlc_dropout_mode(p) == MLC_BAD_PROBABILITY)
                return MLC_INVALID;
        } else {
            const size_t *p = attr.values;
            if (attr.count != 5 || p[0] >= r || p[1] > UINT32_MAX || p[2] > UINT32_MAX ||
                !isfinite(mlc_attr_float(p[1])) || !isfinite(mlc_attr_float(p[2])) || p[3] > 1)
                return MLC_INVALID;
            if (op == MLC_BATCH_STATS) {
                if (n.b || n.c || p[4]) return MLC_INVALID;
            } else {
                if (n.b == n.c || m->nodes[n.b].op != MLC_CONSTANT ||
                    m->nodes[n.c].op != MLC_CONSTANT || v[n.b].count != v[n.c].count ||
                    different(v[n.b].count,a->dims[p[0]])) return MLC_INVALID;
                if (p[4] && (p[4] > id || m->nodes[p[4]-1].op != MLC_BATCH_COUNT))
                    return MLC_INVALID;
            }
        }
        int rc = allocate(y,r);
        if (rc) return rc;
        memcpy(y->dims,a->dims,r*sizeof(size_t));
        return dense(y);
    }
    if (op >= MLC_CONV2D) {
        if (n.c || (op != MLC_CONV2D && n.b)) return MLC_INVALID;
        int rc = allocate(y,r);
        if (!rc) rc = mlc_spatial_shape(v,id,n,attr);
        return rc ? rc : dense(y);
    }
    if (attr.count && op != MLC_PERMUTE) return MLC_INVALID;
    if (op == MLC_MATMUL || op == MLC_AFFINE || op == MLC_LINEAR_OP ||
        op == MLC_ADD || op == MLC_SUB || op == MLC_MUL || op == MLC_DIV ||
        op == MLC_POW || op == MLC_LEAKY_RELU) {
        if (op != MLC_AFFINE && n.c) return MLC_INVALID;
        int rc = combine(y,a,v+n.b,n);
        if (!rc && op == MLC_AFFINE) {
            const mlc_view *bias = v+n.c;
            for (size_t i = 0; i < bias->rank-1; ++i)
                if (different(1,bias->dims[i])) return MLC_INVALID;
            if (different(dim(y,1),dim(bias,1))) return MLC_INVALID;
        }
        return rc;
    }
    if (op == MLC_SUM || op == MLC_MEAN || op == MLC_MSE) {
        if (n.c || (op != MLC_MSE && n.b)) return MLC_INVALID;
        if (op == MLC_MSE) {
            const mlc_view *b = v + n.b;
            if (r != b->rank) return MLC_INVALID;
            for (size_t j = 0; j < r; ++j)
                if (different(a->dims[j], b->dims[j])) return MLC_INVALID;
        }
        int rc = allocate(y,3);
        if (rc) return rc;
        y->dims[0] = y->dims[1] = y->dims[2] = 1;
        return dense(y);
    }
    int select = op == MLC_SELECT || op == MLC_SELECT_END;
    int reduce = op == MLC_MEAN_AXIS || op == MLC_SUM_AXIS;
    int drop = select || (reduce && !n.c);
    int rc = allocate(y,drop && r>3 ? r-1 : r);
    if (rc) return rc;
    size_t *s = y->dims;
    if (select || reduce) {
        if (n.b >= r || (reduce && n.c > 1) ||
            (select && a->dims[n.b] && n.c >= a->dims[n.b])) return MLC_INVALID;
        size_t k = 0;
        if (drop && r == 3) s[k++] = 1;
        for (size_t j = 0; j < r; ++j) {
            if (j != n.b) s[k++] = a->dims[j];
            else if (!drop) s[k++] = 1;
        }
    } else if (op == MLC_PERMUTE) {
        if (n.b || n.c || attr.count != r) return MLC_INVALID;
        memset(y->strides,0,r * sizeof(size_t));
        for (size_t j = 0; j < r; ++j) {
            size_t d = attr.values[j];
            if (d >= r || y->strides[d]) return MLC_INVALID;
            y->strides[d] = 1;
            s[j] = a->dims[d];
        }
    } else if (op == MLC_CAT) {
        const mlc_view *b = v+n.b;
        if (r != b->rank || n.c >= r) return MLC_INVALID;
        for (size_t j = 0; j < r; ++j) {
            size_t x = a->dims[j], z = b->dims[j];
            if (j != n.c) {
                if (different(x,z)) return MLC_INVALID;
                s[j] = x ? x : z;
            } else s[j] = x && z ? x+z : 0;
        }
    } else {
        if (op == MLC_LAYER_NORM) {
            if (n.c >= r || different(v[n.b].count,1)) return MLC_INVALID;
        } else if (op == MLC_SOFTMAX || op == MLC_LOG_SOFTMAX) {
            if (n.b >= r || n.c) return MLC_INVALID;
        } else if (n.b || n.c) return MLC_INVALID;
        memcpy(s,a->dims,r * sizeof(size_t));
    }
    return dense(y);
}
