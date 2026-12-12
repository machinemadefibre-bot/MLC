#include "llama.h"
#include <mlc_matrix.h>
#include "../torch/team.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { Q, K, V, O, GATE, UP, DOWN, PROJECTIONS };
enum { TILE = 48, WIDTH = 64 };

typedef struct {
    size_t n, chunks;
    mlc_matrix_pack **blocks;
} projection;

typedef struct {
    float *attn_norm, *ffn_norm;
    projection proj[PROJECTIONS];
} layer;

#if defined(_WIN32) && defined(_MSC_VER)
#include <windows.h>
typedef volatile LONG_PTR refcount;
#ifdef _WIN64
#define retain InterlockedIncrement64
#define release InterlockedDecrement64
#else
#define retain InterlockedIncrement
#define release InterlockedDecrement
#endif
#elif !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
typedef atomic_size_t refcount;
#define retain(p) atomic_fetch_add_explicit((p),1,memory_order_relaxed)
#define release(p) (atomic_fetch_sub_explicit((p),1,memory_order_acq_rel) - 1)
#else
typedef size_t refcount;
#define retain(p) (++*(p))
#define release(p) (--*(p))
#endif

/* All array contents are immutable after construction. Each reference
 * belongs to a distinct allocated decoder, bounding the count by size_t. */
typedef struct {
    refcount refs;
    mlc_llama_config cfg;
    size_t vocab, dim, hidden, head, kv;
    float *embedding, *output, *norm, *rotary;
    layer blocks[];
} parameters;

struct mlc_llama {
    parameters *p;
    size_t used;
    float *x, *tmp, *query, *gate, *up, *logits;
    float *keys, *values;
};

static void drop(parameters *m) {
    if (release(&m->refs)) return;
    for (size_t i = 0; i < m->cfg.layers; ++i) {
        layer *l = m->blocks + i;
        free(l->attn_norm);
        free(l->ffn_norm);
        for (int j = 0; j < PROJECTIONS; ++j) {
            projection *p = l->proj + j;
            for (size_t k = 0; k < p->chunks; ++k) mlc_pack_free(p->blocks[k]);
            free(p->blocks);
        }
    }
    free(m->embedding);
    free(m->output);
    free(m->norm);
    free(m->rotary);
    free(m);
}

void mlc_llama_free(mlc_llama *m) {
    if (!m) return;
    drop(m->p);
    free(m->x);
    free(m->tmp);
    free(m->query);
    free(m->gate);
    free(m->up);
    free(m->logits);
    free(m->keys);
    free(m->values);
    free(m);
}

static float *buffer(size_t rows, size_t cols) {
    if (rows > SIZE_MAX / sizeof(float) / cols) return NULL;
    return malloc(rows * cols * sizeof(float));
}

/* rows == 0 denotes a vector. The importer has already checked count and
   storage against shape for every view. */
static float *copy(const mlc_weight *w, size_t rows, size_t cols) {
    if (!w || w->rank != 1u + (rows != 0) ||
        w->shape[w->rank - 1] != cols || (rows && w->shape[0] != rows)) return NULL;
    float *a = buffer(1, w->count);
    if (!a) return NULL;
    if (mlc_weight_f32(w, a, w->count) != MLC_OK) {
        free(a);
        return NULL;
    }
    return a;
}

static const mlc_weight *find(const mlc_weights *w, size_t i, const char *name) {
    char key[96];
    snprintf(key, sizeof key, "model.layers.%zu.%s.weight", i, name);
    return mlc_weights_find(w, key);
}

static int prepare(parameters *m, const mlc_weights *w) {
    static const char *const names[PROJECTIONS] = {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
    };
    const size_t d = m->dim, h = m->hidden, kv = m->kv;
    const size_t rows[PROJECTIONS] = { d, kv, kv, d, h, h, d };
    for (size_t i = 0; i < m->cfg.layers; ++i) {
        layer *l = m->blocks + i;
        l->attn_norm = copy(find(w, i, "input_layernorm"), 0, d);
        l->ffn_norm = copy(find(w, i, "post_attention_layernorm"), 0, d);
        if (!l->attn_norm || !l->ffn_norm) return 0;
        for (int j = 0; j < PROJECTIONS; ++j) {
            size_t n = rows[j], k = j == DOWN ? h : d;
            const mlc_weight *weight = find(w, i, names[j]);
            if (!weight || weight->rank != 2 || weight->shape[0] != n ||
                weight->shape[1] != k) return 0;
            /* Only materialize the panel being packed. Keep the importer's
             * original storage and strides for noncontiguous checkpoints. */
            size_t shape[2] = {0,k};
            mlc_weight panel = *weight;
            panel.shape = shape;
            float *a = buffer(n < WIDTH ? n : WIDTH,k);
            if (!a) return 0;
            projection *p = l->proj + j;
            p->n = n;
            size_t chunks = (n + WIDTH - 1) / WIDTH;
            p->blocks = calloc(chunks, sizeof(*p->blocks));
            if (p->blocks) {
                for (; p->chunks < chunks; ++p->chunks) {
                    size_t first = p->chunks * WIDTH;
                    size_t width = n - first < WIDTH ? n - first : WIDTH;
                    shape[0] = width;
                    panel.offset = weight->offset + first * weight->stride[0];
                    panel.count = width*k;
                    if (mlc_weight_f32(&panel,a,panel.count) != MLC_OK) break;
                    p->blocks[p->chunks] = mlc_pack_f32(width, k, a, MLC_MAT_TRANS_B);
                    if (!p->blocks[p->chunks]) break;
                }
            }
            free(a);
            if (p->chunks != chunks) return 0;
        }
    }
    return 1;
}

static int workspace(mlc_llama *m) {
    const parameters *p = m->p;
    size_t t = p->cfg.context, d = p->dim, h = p->hidden;
    if (t > SIZE_MAX / p->cfg.layers || t > SIZE_MAX / p->cfg.heads) return 0;
    size_t rows = t * p->cfg.layers;
    m->keys = buffer(rows, p->kv);
    m->values = buffer(rows, p->kv);
    /* Only KV and rotary data survive a causal tile. */
    size_t tile = t < TILE ? t : TILE;
    m->x = buffer(tile, d);
    m->tmp = buffer(tile, d);
    m->query = buffer(tile, d);
    size_t cols = h > p->kv ? h : p->kv;
    /* K and V have been scattered before attention. Reuse their
       scratch space for scores and per-head staging until the MLP. */
    size_t scores = t * p->cfg.heads;
    m->gate = buffer(tile, cols > scores ? cols : scores);
    m->up = buffer(tile, cols > d ? cols : d);
    m->logits = buffer(1, p->vocab);
    return m->keys && m->values && m->x && m->tmp && m->query &&
           m->gate && m->up && m->logits;
}

/* Takes ownership of one reference, including on failure. */
static mlc_llama *sequence(parameters *p) {
    mlc_llama *m = calloc(1, sizeof *m);
    if (!m) {
        drop(p);
        return NULL;
    }
    m->p = p;
    if (!workspace(m)) {
        mlc_llama_free(m);
        return NULL;
    }
    return m;
}

static int rotary(parameters *m) {
    size_t t = m->cfg.context, width = m->head;
    m->rotary = buffer(t, width);
    if (!m->rotary) return 0;
    for (size_t j = 0; j < width / 2; ++j) {
        float freq = powf(m->cfg.rope_theta, -2.0f * (float)j / (float)width);
        for (size_t i = 0; i < t; ++i) {
            float phase = (float)i * freq;
            m->rotary[i * width + j] = cosf(phase);
            m->rotary[i * width + j + width/2] = sinf(phase);
        }
    }
    return 1;
}

mlc_llama *mlc_llama_create(const mlc_weights *w, const mlc_llama_config *c) {
    if (!c || !c->layers || !c->heads || !c->kv_heads || c->heads % c->kv_heads ||
        !c->context || !isfinite(c->rms_eps) || c->rms_eps <= 0 ||
        !isfinite(c->rope_theta) || c->rope_theta <= 0) return NULL;
    const mlc_weight *e = mlc_weights_find(w, "model.embed_tokens.weight");
    const mlc_weight *g = find(w, 0, "mlp.gate_proj");
    if (!e || e->rank != 2 || !e->shape[0] || !e->shape[1] ||
        e->shape[1] % c->heads || (e->shape[1] / c->heads) % 2 ||
        !g || g->rank != 2 || !g->shape[0]) return NULL;
    size_t extra = 2u + !c->tie_embeddings;
    if (c->layers > (SIZE_MAX - extra) / (PROJECTIONS + 2) ||
        mlc_weights_count(w) != extra + c->layers * (PROJECTIONS + 2)) return NULL;
    if (c->layers > (SIZE_MAX - sizeof(parameters)) / sizeof(layer)) return NULL;
    parameters *m = calloc(1, sizeof *m + c->layers * sizeof(layer));
    if (!m) return NULL;
    m->refs = 1;
    m->cfg = *c;
    m->vocab = e->shape[0];
    m->dim = e->shape[1];
    m->hidden = g->shape[0];
    m->head = m->dim / c->heads;
    m->kv = m->head * c->kv_heads;
    m->embedding = copy(e, m->vocab, m->dim);
    m->norm = copy(mlc_weights_find(w, "model.norm.weight"), 0, m->dim);
    if (!c->tie_embeddings)
        m->output = copy(mlc_weights_find(w, "lm_head.weight"), m->vocab, m->dim);
    if (!m->embedding || !m->norm || (!c->tie_embeddings && !m->output) ||
        !prepare(m, w) || !rotary(m)) {
        drop(m);
        return NULL;
    }
    return sequence(m);
}

mlc_llama *mlc_llama_fork(const mlc_llama *source, size_t prefix) {
    if (!source || prefix > source->used) return NULL;
    parameters *p = source->p;
    retain(&p->refs);
    mlc_llama *m = sequence(p);
    if (!m || !prefix) return m;
    /* The parent's workspace checked the full cache size. Each head
       occupies one context, but only its initialized prefix is copied. */
    size_t span = p->cfg.context * p->head;
    size_t bytes = prefix * p->head * sizeof(float);
    for (size_t h = 0; h < p->cfg.layers * p->cfg.kv_heads; ++h) {
        memcpy(m->keys + h*span, source->keys + h*span, bytes);
        memcpy(m->values + h*span, source->values + h*span, bytes);
    }
    m->used = prefix;
    return m;
}

size_t mlc_llama_vocab(const mlc_llama *m) {
    return m ? m->p->vocab : 0;
}

/* Independent partial sums keep the inner products vectorizable without
   enabling reassociation or fast-math for the whole decoder. */
static float dot(const float *a, const float *b, size_t n) {
    float p[8] = {0};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        for (size_t j = 0; j < 8; ++j) p[j] += a[i+j] * b[i+j];
    float lo = (p[0] + p[1]) + (p[2] + p[3]);
    float hi = (p[4] + p[5]) + (p[6] + p[7]);
    float sum = lo + hi;
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static void rms(const float *x, const float *scale, float *restrict out,
                size_t count, size_t d, float epsilon) {
    for (size_t i = 0; i < count; ++i) {
        float sum = dot(x, x, d);
        float inv = 1.0f / sqrtf(sum / (float)d + epsilon);
        for (size_t j = 0; j < d; ++j) out[j] = (x[j] * inv) * scale[j];
        out += d;
        x += d;
    }
}

static void rotate(float *restrict x, size_t n, size_t width, const float *table) {
    size_t half = width / 2;
    for (size_t i = 0; i < n; i += width) {
        for (size_t j = 0; j < half; ++j) {
            float a = x[i + j], b = x[i + j + half];
            x[i + j] = a * table[j] - b * table[j + half];
            x[i + j + half] = b * table[j] + a * table[j + half];
        }
    }
}

/* Cache each head as [context, width]. Matrix products can then process
   a tile of query rows using just the prefix ending at the last row.
   Reuse the projection workspace for the query and output tiles. */
static void scatter(const mlc_llama *m, float *cache, const float *src,
                    size_t start, size_t count) {
    size_t w = m->p->head, span = m->p->cfg.context * w;
    for (size_t h = 0; h < m->p->cfg.kv_heads; ++h)
        for (size_t i = 0; i < count; ++i)
            memcpy(cache + h * span + (start + i) * w,
                   src + i * m->p->kv + h * w, w * sizeof(float));
}

typedef struct {
    mlc_llama *m;
    const float *keys, *values;
    size_t start, count;
} attention_job;

static void attention(void *arg, size_t first, size_t last) {
    const attention_job *job = arg;
    mlc_llama *m = job->m;
    const parameters *p = m->p;
    const float *keys = job->keys, *values = job->values;
    size_t start = job->start, count = job->count;
    const size_t d = p->dim, w = p->head, span = p->cfg.context * w;
    const size_t group = p->cfg.heads / p->cfg.kv_heads;
    const float scale = 1.0f / sqrtf((float)w);
    for (size_t head = first; head < last; ++head) {
        float *staging = m->up + head * count * w;
        float *scores = m->gate + head * count * p->cfg.context;
        size_t offset = (head / group) * span;
        size_t length = start + count;
        for (size_t i = 0; i < count; ++i)
            memcpy(staging + i * w, m->query + i * d + head * w,
                   w * sizeof(float));
        mlc_matmul_f32(count, length, w, staging, keys + offset, scores,
                       MLC_MAT_TRANS_B, 1);
        for (size_t i = 0; i < count; ++i) {
            float *s = scores + i * length;
            size_t valid = start + i + 1;
            float peak = -INFINITY;
            for (size_t j = 0; j < valid; ++j)
                if (s[j] > peak) peak = s[j];
            float sum = 0.0f;
            for (size_t j = 0; j < valid; ++j) {
                s[j] = expf((s[j] - peak) * scale);
                sum += s[j];
            }
            float inv = 1.0f / sum;
            for (size_t j = 0; j < valid; ++j) s[j] *= inv;
            memset(s + valid, 0, (length - valid) * sizeof(float));
        }
        mlc_matmul_f32(count, w, length, scores, values + offset, staging, 0, 1);
        for (size_t i = 0; i < count; ++i)
            memcpy(m->tmp + i * d + head * w, staging + i * w,
                   w * sizeof(float));
    }
}

/* Each column panel owns its output range for every input row.
   A single-token projection writes directly to the output. Longer batches
   reuse a panel-sized temporary to restore contiguous row-major order. */
typedef struct {
    const float *input;
    size_t count;
    const projection *p;
    float *output[3];
    unsigned flags;
} project_job;

static void project_range(void *arg, size_t begin, size_t end) {
    const project_job *job = arg;
    for (size_t task = begin; task < end; ++task) {
        size_t col = task;
        const projection *p = job->p;
        while (col >= p->chunks) {
            col -= p->chunks;
            ++p;
        }
        size_t start = col * WIDTH;
        float *dst = job->output[p - job->p] + start;
        if (job->count == 1) {
            mlc_apply_f32(1, job->input, p->blocks[col], dst, job->flags, 1);
            continue;
        }
        size_t width = p->n - start < WIDTH ? p->n - start : WIDTH;
        float temp[TILE * WIDTH];
        if (job->flags)
            for (size_t j = 0; j < job->count; ++j)
                memcpy(temp + j * width, dst + j * p->n, width * sizeof(float));
        mlc_apply_f32(job->count, job->input, p->blocks[col], temp, job->flags, 1);
        for (size_t j = 0; j < job->count; ++j)
            memcpy(dst + j * p->n, temp + j * width, width * sizeof(float));
    }
}

static void project(mg_team *team, project_job job, size_t matrices) {
    size_t n = 0;
    for (size_t i = 0; i < matrices; ++i) n += job.p[i].chunks;
    mg_for(team, n, 1, project_range, &job);
}

static void activate(void *arg, size_t begin, size_t end) {
    mlc_llama *m = arg;
    for (size_t j = begin * m->p->hidden; j < end * m->p->hidden; ++j) {
        float a = m->gate[j];
        m->gate[j] = a / (1.0f + expf(-a)) * m->up[j];
    }
}

static void classify(void *arg, size_t begin, size_t end) {
    mlc_llama *m = arg;
    const parameters *p = m->p;
    const float *head = p->output ? p->output : p->embedding;
    mlc_matmul_f32(1, end - begin, p->dim, m->tmp, head + begin * p->dim,
                   m->logits + begin, MLC_MAT_TRANS_B, 1);
}

const float *mlc_llama_run(mlc_llama *m, size_t prefix, const size_t *tokens,
                            size_t count, unsigned threads) {
    if (!m || !tokens || !count || prefix > m->used ||
        count > m->p->cfg.context - prefix) return NULL;
    const parameters *p = m->p;
    size_t d = p->dim;
    for (size_t i = 0; i < count; ++i)
        if (tokens[i] >= p->vocab) return NULL;

    /* The work queue lives for one invocation. Tickets are bounded by
       disjoint model allocations: one per projection panel, attention
       head, activation row (covered by KV storage) and output chunk. */
    mg_team pool = {0};
    mg_team *team = threads != 1 && mg_open(&pool, threads) ? &pool : NULL;

    /* Creation validated every projection shape and the largest workspace
       products. All matrix destinations are disjoint from their inputs. */
    const size_t end = prefix + count;
    while (prefix < end) {
        count = end - prefix < TILE ? end - prefix : TILE;
        for (size_t i = 0; i < count; ++i)
            memcpy(m->x + i*d, p->embedding + tokens[i]*d, d*sizeof(float));
        for (size_t i = 0; i < p->cfg.layers; ++i) {
            const layer *l = p->blocks + i;
            size_t base = i * p->cfg.context * p->kv;
            float *k = m->keys + base, *v = m->values + base;
            rms(m->x, l->attn_norm, m->tmp, count, d, p->cfg.rms_eps);
            project_job qkv = {m->tmp, count, l->proj + Q, {m->query, m->gate, m->up}, 0};
            project(team, qkv, 3);
            for (size_t j = 0; j < count; ++j) {
                const float *table = p->rotary + (prefix + j) * p->head;
                rotate(m->query + j * d, d, p->head, table);
                rotate(m->gate + j * p->kv, p->kv, p->head, table);
            }
            scatter(m, k, m->gate, prefix, count);
            scatter(m, v, m->up, prefix, count);
            attention_job attn = {m, k, v, prefix, count};
            mg_for(team, p->cfg.heads, 1, attention, &attn);
            project_job out = {m->tmp, count, l->proj + O, {m->x}, MLC_MAT_ADD};
            project(team, out, 1);

            rms(m->x, l->ffn_norm, m->tmp, count, d, p->cfg.rms_eps);
            project_job ff = {m->tmp, count, l->proj + GATE, {m->gate, m->up}, 0};
            project(team, ff, 2);
            mg_for(team, count, 1, activate, m);
            project_job down = {m->gate, count, l->proj + DOWN, {m->x}, MLC_MAT_ADD};
            project(team, down, 1);
        }
        prefix += count;
        tokens += count;
    }
    rms(m->x + (count - 1) * d, p->norm, m->tmp, 1, d, p->cfg.rms_eps);
    mg_for(team, p->vocab, 256, classify, m);
    if (team) mg_close(team);
    m->used = end;
    return m->logits;
}
