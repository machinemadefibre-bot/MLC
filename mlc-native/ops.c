#include "device.h"
#include <mlc_matrix.h>
#include <math.h>
#include <string.h>

#if defined(MLC_TORCH_GRAPH_VALUES) && !defined(MLC_NO_SIMD) && defined(__GNUC__) && \
    (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define NATIVE_BF16_AVX2
#endif

static size_t step(const mlc_view *t, size_t axis) {
    return t->dims[axis] == 1 ? 0 : t->strides[axis];
}

/* Dispatch arithmetic once per contiguous span. Zero strides accumulate
 * an adjoint in the original order. Both operand views may be identical. */
static inline void span(mlc_view *a, mlc_view *b, mlc_view *y, size_t op, int rev,
                        size_t i, size_t j, size_t z, size_t ax, size_t bx, size_t width) {
    const float *x = a->data + i, *w = b->data + j;
    float *out = y->data + z;
    if (op == MLC_POW || op == MLC_LEAKY_RELU) {
        for (size_t k = 0; k < width; ++k) {
            float u = x[k*ax], v = w[k*bx];
            if (!rev) {
                out[k] = op == MLC_POW ? powf(u,v) : u > 0 ? u : u*v;
                continue;
            }
            float g = y->grad[z+k];
            if (op == MLC_POW) {
                if (v != 0) a->grad[i+k*ax] += g * v * powf(u,v-1);
                if (u || v < 0) b->grad[j+k*bx] += g * out[k] * logf(u);
            } else {
                a->grad[i+k*ax] += u > 0 ? g : g*v;
                if (u <= 0) b->grad[j+k*bx] += g*u;
            }
        }
        return;
    }
    if (!rev) {
        if (op == MLC_MUL)
            for (size_t k = 0; k < width; ++k) out[k] = x[k*ax] * w[k*bx];
        else if (op == MLC_DIV)
            for (size_t k = 0; k < width; ++k) out[k] = x[k*ax] / w[k*bx];
        else if (op == MLC_SUB)
            for (size_t k = 0; k < width; ++k) out[k] = x[k*ax] - w[k*bx];
        else
            for (size_t k = 0; k < width; ++k) out[k] = x[k*ax] + w[k*bx];
        return;
    }
    float *dx = a->grad + i, *dw = b->grad + j;
    const float *dy = y->grad + z;
    if (op == MLC_MUL) {
        for (size_t k = 0; k < width; ++k) {
            dx[k*ax] += dy[k] * w[k*bx];
            dw[k*bx] += dy[k] * x[k*ax];
        }
    } else if (op == MLC_DIV) {
        for (size_t k = 0; k < width; ++k) {
            float g = dy[k] / w[k*bx];
            dx[k*ax] += g;
            dw[k*bx] -= g * out[k];
        }
    } else {
        for (size_t k = 0; k < width; ++k) {
            dx[k*ax] += dy[k];
            dw[k*bx] += op == MLC_SUB ? -dy[k] : dy[k];
        }
    }
}

/* Map one output block to a broadcast operand. The contiguous inner
 * block is one row for arithmetic or one whole matrix for GEMM. */
static size_t offset(const mlc_view *t, const mlc_view *y, size_t block, size_t tail) {
    size_t i = t->rank-tail, j = y->rank-tail, off = 0;
    while (i > 1) {
        --i;
        --j;
        off += block % y->dims[j] * step(t,i);
        block /= y->dims[j];
    }
    return off + block % y->dims[j-1] * step(t,0);
}

size_t mlc_product_offset(const mlc_view *t, const mlc_view *y, size_t batch) {
    return y->rank == 3 ? batch * step(t,0) : offset(t,y,batch,2);
}

static void pointwise(mlc_view *a, mlc_view *b, mlc_view *y, size_t op, int rev) {
    if (a->count == y->count && b->count == y->count) {
        span(a,b,y,op,rev,0,0,0,1,1,y->count);
        return;
    }
    if (y->rank > 3) {
        size_t width = y->dims[y->rank-1];
        size_t ax = step(a,a->rank-1), bx = step(b,b->rank-1);
        for (size_t block = 0, pos = 0; pos < y->count; pos += width, ++block)
            span(a,b,y,op,rev,offset(a,y,block,1),offset(b,y,block,1),pos,ax,bx,width);
        return;
    }
    const size_t width = y->dims[2];
    size_t z = 0;
    for (size_t p = 0; p < y->dims[0]; ++p) {
        for (size_t r = 0; r < y->dims[1]; ++r) {
            size_t i = p * step(a, 0) + r * step(a, 1);
            size_t j = p * step(b, 0) + r * step(b, 1);
            if (a->dims[2] == 1) span(a,b,y,op,rev,i,j,z,0,1,width);
            else if (b->dims[2] == 1) span(a,b,y,op,rev,i,j,z,1,0,width);
            else span(a,b,y,op,rev,i,j,z,1,1,width);
            z += width;
        }
    }
}

#ifdef MLC_TORCH_GRAPH_VALUES
#ifdef NATIVE_BF16_AVX2
/* BF16 occupies exactly the high half of an F32 word. Round and widen
 * eight lanes together. Leave NaNs and the short tail to the SDK. */
__attribute__((target("avx2")))
static size_t round_bf16(const float *src, float *dst, size_t count) {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256i x = _mm256_castps_si256(_mm256_loadu_ps(src+i));
        __m256i mag = _mm256_and_si256(x, _mm256_set1_epi32(0x7fffffff));
        if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7f800000))))
            break;
        __m256i odd = _mm256_and_si256(_mm256_srli_epi32(x, 16), _mm256_set1_epi32(1));
        __m256i bias = _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff));
        __m256i hi = _mm256_and_si256(_mm256_add_epi32(x, bias), _mm256_set1_epi32(-65536));
        _mm256_storeu_ps(dst+i, _mm256_castsi256_ps(hi));
    }
    return i;
}
#endif

/* A bounded staging block feeds the common matrix backend. Workspace
 * setup validates the type, counts and disjoint storage for both casts. */
void mlc_round_matrix(mlc_dtype type, const float *src, float *dst, size_t count) {
#ifdef NATIVE_BF16_AVX2
    if (type == MLC_BF16 && count >= 8 && __builtin_cpu_supports("avx2")) {
        size_t n = round_bf16(src, dst, count);
        src += n;
        dst += n;
        count -= n;
    }
#endif
    uint16_t bits[1024];
    while (count) {
        size_t width = sizeof bits / sizeof *bits;
        size_t n = count < width ? count : width;
        mlc_f32_to_f16(type, src, bits, n);
        mlc_f16_to_f32(type, bits, dst, n);
        src += n;
        dst += n;
        count -= n;
    }
}
#endif

/* Each GEMM has valid flags, positive checked dimensions and a distinct
 * destination by construction. ADD preserves contributions from all uses
 * of the same matrix, including batch broadcasts. */
static void product(mlc_workspace *w, mlc_view *a, mlc_view *b, mlc_view *bias, mlc_view *y,
                    int transpose, int rev, unsigned threads) {
    const size_t m = y->dims[y->rank-2], n = y->dims[y->rank-1], k = a->dims[a->rank-1];
    size_t ai = SIZE_MAX, bj = SIZE_MAX;
    for (size_t p = 0, z = 0; z < y->count; ++p, z += m*n) {
        size_t i = mlc_product_offset(a,y,p);
        size_t j = mlc_product_offset(b,y,p);
        const float *x = a->data + i, *weight = b->data + j;
#ifdef MLC_TORCH_GRAPH_VALUES
        if (w->matrix) {
            float *u = w->matrix, *v = u + m*k;
            if (ai != i) mlc_round_matrix(w->precision, x, u, m*k);
            if (bj != j) mlc_round_matrix(w->precision, weight, v, n*k);
            ai = i;
            bj = j;
            x = u;
            weight = v;
        }
#else
        (void)w; (void)ai; (void)bj;
#endif
        if (!rev) {
            mlc_matmul_f32(m, n, k, x, weight, y->data + z,
                           transpose ? MLC_MAT_TRANS_B : 0, threads);
        } else {
            const float *dy = y->grad + z;
            mlc_matmul_f32(m, k, n, dy, weight, a->grad + i,
                           MLC_MAT_ADD | (transpose ? 0 : MLC_MAT_TRANS_B), threads);
            if (transpose)
                mlc_matmul_f32(n, k, m, dy, x, b->grad + j,
                               MLC_MAT_ADD | MLC_MAT_TRANS_A, threads);
            else
                mlc_matmul_f32(k, n, m, x, dy, b->grad + j,
                               MLC_MAT_ADD | MLC_MAT_TRANS_A, threads);
        }
    }
    if (bias) {
        for (size_t r = 0; r < y->count; r += n)
            for (size_t c = 0; c < n; ++c)
                if (rev) bias->grad[c] += y->grad[r + c];
                else y->data[r + c] += bias->data[c];
    }
}

static void reduce(mlc_view *a, mlc_view *b, mlc_view *y, size_t op, int rev) {
    const double divisor = op == MLC_SUM ? 1.0 : (double)a->count;
    const double scale = rev ? y->grad[0] / divisor : 0;
    double sum = 0;
    for (size_t i = 0; i < a->count; ++i) {
        if (op == MLC_MSE) {
            double diff = (double)a->data[i] - b->data[i];
            if (rev) {
                float grad = (float)(diff * (2.0 * scale));
                a->grad[i] += grad;
                b->grad[i] -= grad;
            } else sum += diff * diff;
        } else if (rev) a->grad[i] += (float)scale;
        else sum += a->data[i];
    }
    if (!rev) y->data[0] = (float)(sum / divisor);
}

static void unary(mlc_view *a, mlc_view *y, size_t op, int rev) {
    for (size_t i = 0; i < y->count; ++i) {
        float u = a->data[i], g = rev ? y->grad[i] : 0;
        float z = rev ? y->data[i] : 0, value;
        switch (op) {
        case MLC_NEG: value = rev ? -g : -u; break;
        case MLC_ABS: value = rev ? g * ((u > 0) - (u < 0)) : fabsf(u); break;
        case MLC_EXP: value = rev ? g*z : expf(u); break;
        case MLC_LOG: value = rev ? g/u : logf(u); break;
        case MLC_SQRT: value = rev ? 0.5f*g/z : sqrtf(u); break;
        case MLC_RSQRT: value = rev ? -0.5f*g*z*z*z : 1/sqrtf(u); break;
        case MLC_GELU: {
            float cdf = 0.5f * erfcf(-0.7071067811865475f*u);
            value = rev ? g*(cdf + u*0.3989422804014327f*expf(-0.5f*u*u)) : u*cdf;
            break;
        }
        default: {
            float t = tanhf(0.7978845608028654f * (u + 0.044715f*u*u*u));
            float slope = 0.7978845608028654f * (1 + (3 * 0.044715f)*u*u);
            value = rev ? 0.5f*g*(1 + t + u*(1 - t*t)*slope) : 0.5f*u*(1 + t);
            break;
        }
        }
        if (rev) a->grad[i] += value;
        else y->data[i] = value;
    }
}

static void axis_kernel(mlc_view *a, mlc_view *y, mlc_node n, int rev) {
    size_t step = a->strides[n.b], width = a->dims[n.b], block = width*step;
    int reduction = n.op == MLC_SUM_AXIS || n.op == MLC_MEAN_AXIS;
    int logp = n.op == MLC_LOG_SOFTMAX;
    for (size_t base = 0, q = 0; base < a->count; base += block) {
        for (size_t pos = base; pos < base+step; ++pos, ++q) {
            double sum = 0;
            if (reduction) {
                double divisor = n.op == MLC_MEAN_AXIS ? (double)width : 1;
                if (rev) {
                    float g = (float)(y->grad[q]/divisor);
                    for (size_t j = pos; j < base+block; j += step) a->grad[j] += g;
                } else {
                    for (size_t j = pos; j < base+block; j += step) sum += a->data[j];
                    y->data[q] = (float)(sum/divisor);
                }
            } else if (rev) {
                for (size_t j = pos; j < base+block; j += step)
                    sum += logp ? y->grad[j] : (double)y->grad[j]*y->data[j];
                for (size_t j = pos; j < base+block; j += step)
                    a->grad[j] += (float)(logp ? y->grad[j]-expf(y->data[j])*sum :
                                                        y->data[j]*(y->grad[j]-sum));
            } else {
                float peak = a->data[pos];
                for (size_t j = pos+step; j < base+block; j += step)
                    if (a->data[j] > peak) peak = a->data[j];
                for (size_t j = pos; j < base+block; j += step) {
                    float z = expf(a->data[j]-peak);
                    sum += z;
                    if (!logp) y->data[j] = z;
                }
                float scale = (float)(logp ? log(sum) : 1/sum);
                for (size_t j = pos; j < base+block; j += step)
                    y->data[j] = logp ? (a->data[j]-peak)-scale : y->data[j]*scale;
            }
        }
    }
}

static void layer_norm(mlc_view *x, mlc_view *eps, mlc_view *y, size_t axis, int rev) {
    size_t width = x->strides[axis]*x->dims[axis];
    for (size_t i = 0; i < x->count; i += width) {
        double mean = 0, var = 0, g = 0, dot = 0;
        for (size_t j = i; j < i+width; ++j) mean += x->data[j];
        mean /= width;
        for (size_t j = i; j < i+width; ++j) {
            double u = x->data[j]-mean;
            var += u*u;
            if (rev) {
                g += y->grad[j];
                dot += u*y->grad[j];
            }
        }
        double inv = 1/sqrt(var/width + eps->data[0]);
        if (rev) {
            double scale = dot*inv*inv;
            eps->grad[0] -= (float)(0.5*scale*inv);
            for (size_t j = i; j < i+width; ++j)
                x->grad[j] += (float)(inv*(y->grad[j]-(g+(x->data[j]-mean)*scale)/width));
        } else {
            for (size_t j = i; j < i+width; ++j)
                y->data[j] = (float)((x->data[j]-mean)*inv);
        }
    }
}

static void copy_span(mlc_view *a, mlc_view *y, size_t i, size_t j, size_t width, int rev) {
    if (rev) {
        for (size_t k = 0; k < width; ++k) a->grad[i+k] += y->grad[j+k];
    } else memcpy(y->data+j,a->data+i,width*sizeof(float));
}

static void layout(mlc_view *v, mlc_view *y, mlc_node n, mlc_attr attr, int rev) {
    mlc_view *a = v+n.a;
    if (n.op == MLC_RESHAPE) {
        if (rev) copy_span(a,y,0,0,y->count,rev);
    } else if (n.op == MLC_PERMUTE) {
        size_t r = y->rank, width = 1;
        while (r && attr.values[r-1] == r-1) width *= y->dims[--r];
        for (size_t z = 0; z < y->count; z += width) {
            size_t pos = z/width, from = 0;
            for (size_t d = r; d--;) {
                from += pos % y->dims[d] * a->strides[attr.values[d]];
                pos /= y->dims[d];
            }
            copy_span(a,y,from,z,width,rev);
        }
    } else if (n.op == MLC_CAT) {
        mlc_view *b = v + n.b;
        size_t left = a->strides[n.c]*a->dims[n.c], right = b->strides[n.c]*b->dims[n.c];
        for (size_t i = 0, j = 0; j < y->count; ++i, j += left+right) {
            copy_span(a,y,i*left,j,left,rev);
            copy_span(b,y,i*right,j+left,right,rev);
        }
    } else if (n.op == MLC_SELECT || n.op == MLC_SELECT_END) {
        size_t step = a->strides[n.b], width = a->dims[n.b];
        size_t idx = n.op == MLC_SELECT ? n.c : width-1-n.c;
        for (size_t i = idx*step, j = 0; j < y->count; j += step, i += width*step)
            copy_span(a,y,i,j,step,rev);
    }
}

/* Counter-based sampling: a logical element owns the same bit on all
 * devices, independent of loop order or thread count. The reverse pass
 * regenerates its mask instead of retaining a tensor-sized allocation. */
static uint64_t random_key(mlc_workspace *w, size_t id, int rev) {
    uint64_t frame = rev ? w->frame-1 : w->frame;
    if (!rev) w->sampled = 1;
    return mlc_mix64(mlc_mix64(mlc_mix64(w->seed + UINT64_C(0x9e3779b97f4a7c15)) + frame)
                      ^ mlc_mix64((uint64_t)id+1));
}

static void dropout(mlc_workspace *w, size_t id, mlc_node n, int rev) {
    mlc_view *x = w->views+n.a, *y = w->views+id;
    float p = mlc_attr_float(n.b);
    int mode = mlc_dropout_mode(p);
    if (mode == MLC_NO_DROPOUT || !mlc_training_node(w,id)) {
        copy_span(x,y,0,0,y->count,rev);
        return;
    }
    if (mode == MLC_FULL_DROPOUT) {
        if (!rev) memset(y->data,0,y->count*sizeof(float));
        return;
    }
    uint64_t key = random_key(w,id,rev);
    float scale = 1/(1-p);
    for (size_t j = 0; j < y->count; ++j) {
        int keep = mlc_dropout_keep(key,j,p);
        if (rev) {
            if (keep) x->grad[j] += scale*y->grad[j];
        } else y->data[j] = keep ? scale*x->data[j] : 0;
    }
}

/* Stage running statistics in the output arena. The inverse used by
 * this forward is kept for backward, including shared-state eval nodes. */
static void normalize_batch(mlc_workspace *w, size_t id, mlc_node n, int rev) {
    mlc_view *x = w->views+n.a, *y = w->views+id;
    const size_t *cfg = w->model->attrs[id].values;
    size_t axis = cfg[0], c = x->dims[axis], inner = x->strides[axis];
    size_t stride = c*inner, samples = x->count/c;
    float *means = y->data+y->count, *vars = means+c, *inv = vars+c;
    int training = mlc_training_node(w,id);
    for (size_t k = 0; k < c; ++k) {
        if (rev) {
            double g = 0, dot = 0;
            if (training) {
                for (size_t i = k*inner; i < x->count; i += stride)
                    for (size_t j = i; j < i+inner; ++j) {
                        g += y->grad[j];
                        dot += (double)y->grad[j]*y->data[j];
                    }
                g /= samples;
                dot /= samples;
            }
            for (size_t i = k*inner; i < x->count; i += stride)
                for (size_t j = i; j < i+inner; ++j)
                    x->grad[j] += (float)(inv[k]*(y->grad[j]-g-dot*y->data[j]));
            continue;
        }
        double mean = 0, variance = 0;
        if (training) {
            for (size_t i = k*inner; i < x->count; i += stride)
                for (size_t j = i; j < i+inner; ++j) mean += x->data[j];
            mean /= samples;
            for (size_t i = k*inner; i < x->count; i += stride)
                for (size_t j = i; j < i+inner; ++j) {
                    double d = x->data[j]-mean;
                    variance += d*d;
                }
            means[k] = (float)mean;
            vars[k] = (float)(variance/(samples-1));
            variance /= samples;
        } else {
            mean = w->views[n.b].data[k];
            variance = w->views[n.c].data[k];
        }
        inv[k] = (float)(1/sqrt(variance+mlc_attr_float(cfg[1])));
        for (size_t i = k*inner; i < x->count; i += stride)
            for (size_t j = i; j < i+inner; ++j)
                y->data[j] = (float)((x->data[j]-mean)*inv[k]);
    }
}

void mlc_commit_batches(mlc_workspace *w) {
    for (size_t j = 0; j < w->length; ++j) {
        size_t id = w->plan[j];
        mlc_node n = w->model->nodes[id];
        if (n.op != MLC_BATCH_NORM || !mlc_training_node(w,id)) continue;
        const size_t *cfg = w->model->attrs[id].values;
        const mlc_view *y = w->views+id;
        size_t c = y->dims[cfg[0]];
        float factor = mlc_attr_float(cfg[2]);
        const float *mean = y->data+y->count, *var = mean+c;
        float *running_mean = w->model->layout[n.b].data;
        float *running_var = w->model->layout[n.c].data;
        for (size_t k = 0; k < c; ++k) {
            running_mean[k] = (1-factor)*running_mean[k] + factor*mean[k];
            running_var[k] = (1-factor)*running_var[k] + factor*var[k];
        }
        if (cfg[4]) {
            size_t tracker = cfg[4]-1;
            mlc_node *node = w->model->nodes+tracker;
            uint64_t value = (node->a | ((uint64_t)node->b << 32)) + 1;
            node->a = (uint32_t)value;
            node->b = (uint32_t)(value >> 32);
            w->model->layout[tracker].data[0] = (float)value;
        }
    }
}

void mlc_execute_cpu(mlc_workspace *w, size_t id, mlc_node n, int rev, unsigned threads) {
    if (n.op <= MLC_PARAMETER || n.op == MLC_CONSTANT || n.op == MLC_BATCH_COUNT) return;
    if (n.op == MLC_ATTENTION) {
        mlc_attention a = mlc_native_attention(w->views,id,n,w->model->attrs[id].values);
        if (!mlc_training_node(w,id)) a.dropout = 0;
        if (mlc_dropout_mode(a.dropout) == MLC_RANDOM_DROPOUT) a.key = random_key(w,id,rev);
        mlc_attention_run(&a,w->scratch,rev,threads);
        return;
    }
    if (n.op == MLC_DROPOUT) { dropout(w,id,n,rev); return; }
    if (n.op == MLC_BATCH_NORM || n.op == MLC_BATCH_STATS) {
        normalize_batch(w,id,n,rev);
        return;
    }
    mlc_view *v = w->views;
    mlc_view *a = v + n.a, *y = v + id;
    if (n.op >= MLC_CONV2D) {
        mlc_spatial_execute(v,id,n,w->model->attrs[id],rev,threads,w->scratch);
        return;
    }
    if (n.op >= MLC_RESHAPE) {
        layout(v,y,n,w->model->attrs[id],rev);
        return;
    }
    if (n.op >= MLC_SOFTMAX && n.op <= MLC_MEAN_AXIS) {
        axis_kernel(a,y,n,rev);
        return;
    }
    mlc_view *b = v + n.b;
    if (n.op == MLC_MATMUL || n.op == MLC_AFFINE || n.op == MLC_LINEAR_OP)
        product(w, a, b, n.op == MLC_AFFINE ? v + n.c : NULL, y, n.op != MLC_MATMUL, rev, threads);
    else if (n.op == MLC_ADD || n.op == MLC_MUL || n.op == MLC_SUB || n.op == MLC_DIV ||
             n.op == MLC_POW || n.op == MLC_LEAKY_RELU)
        pointwise(a, b, y, n.op, rev);
    else if (n.op == MLC_MSE || n.op == MLC_SUM || n.op == MLC_MEAN)
        reduce(a, b, y, n.op, rev);
    else if (n.op == MLC_LAYER_NORM) layer_norm(a,b,y,n.c,rev);
    else if (n.op >= MLC_NEG) unary(a,y,n.op,rev);
    else if (n.op == MLC_TANH) {
        for (size_t i = 0; i < y->count; ++i)
            if (rev) a->grad[i] += y->grad[i] * (1 - y->data[i] * y->data[i]);
            else y->data[i] = tanhf(a->data[i]);
    } else if (n.op == MLC_RELU) {
        for (size_t i = 0; i < y->count; ++i)
            if (rev) {
                if (a->data[i] > 0) a->grad[i] += y->grad[i];
            } else y->data[i] = a->data[i] < 0 ? 0 : a->data[i];
    } else if (n.op == MLC_SIGMOID) {
        for (size_t i = 0; i < y->count; ++i)
            if (rev) a->grad[i] += y->grad[i] * y->data[i] * (1 - y->data[i]);
            else y->data[i] = 1 / (1 + expf(-a->data[i]));
    } else {
        for (size_t i = 0; i < y->count; ++i) {
            float s = 1 / (1 + expf(-a->data[i]));
            if (rev) a->grad[i] += y->grad[i] * (s + y->data[i] * (1 - s));
            else y->data[i] = a->data[i] * s;
        }
    }
}
