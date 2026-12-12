#ifndef MLC_GRAPH_INTERNAL_H
#define MLC_GRAPH_INTERNAL_H

#include "graph.h"
#include "weights_json.h"
#include "team.h"

typedef struct {
    size_t input, output, kernel, stride, pad, dilation;
} mg_axis;

/* References are bound once in topological order. The graph owns all
 * tensor buffers and the per-node indexing plans. */
typedef struct {
    unsigned op;
    const char *target;
    const mlc_tensor *x, *w, *bias, *mean, *var, *y;
    float alpha, scalar;
    int training;
    float momentum, probability;
    const mlc_tensor *counter, *mask;
    mlc_graph_sequence sequence;
    size_t m, n, k, batch, offset;
    size_t columns;
    size_t *map;
    mg_axis axis[2];
    int include_pad, tiled, keep, from_end, ceil_mode, approximate;
    const mlc_tensor **parts;
    const mlc_tensor *activation;
} mg_step;

typedef struct {
    const mg_step *s;
    const float *x;
    float *dst;
    size_t first;
    unsigned threads;
} conv_job;

void mg_connect(mg_step *prev, mg_step *next);
void mg_conv_avx2(const conv_job *job, mg_team *team);
void mg_max_avx2(void *context, size_t begin, size_t end);
const mlc_tensor *mg_lookup(const mlc_graph *g, const char *name);
const char *mg_string(const mlc_json *v);
const char *mg_prepare(mg_step *s, const mlc_graph *g, const char *target, const mlc_json *inputs);
int mg_execute(const mg_step *s, unsigned threads, float *scratch, mg_team *team);

#endif
