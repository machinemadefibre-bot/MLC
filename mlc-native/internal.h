#ifndef MLC_NATIVE_INTERNAL_H
#define MLC_NATIVE_INTERNAL_H

#include "mlc_native.h"
#include <mlc/torch/attention.h>

struct mlc_native {
    size_t count, parameters, symbols, attr_words;
    mlc_node *nodes;
    mlc_attr *attrs;
    size_t *storage, *defaults;
    mlc_view *layout;
    float *weights;
};

struct mlc_workspace {
    mlc_native *model;
    struct mlc_device *device;
    char device_error[512];
    mlc_view *views;
    size_t *plan;
    unsigned char *trainable;
    size_t output, length, parameters, gradients, batch;
    float *arena, *grad, *first, *second, *weights;
    float *matrix, *scratch;
    size_t *dims, *axes, *frequency;
    int64_t *indices;
    mlc_dtype precision;
    uint64_t steps, seed, frame;
    unsigned mode;
    int has_state, sampled;
    mlc_adamw_config config;
    enum { EMPTY, FORWARD, BACKWARD } phase;
};

/* Validate a freshly decoded training workspace before handing it out. */
int mlc_optimizer_validate(const mlc_workspace *work);

float mlc_attr_float(size_t value);
mlc_attention mlc_native_attention(mlc_view *v, size_t id, mlc_node n, const size_t *attrs);
int mlc_training_node(const mlc_workspace *w, size_t id);
void mlc_commit_batches(mlc_workspace *w);

int mlc_spatial_shape(mlc_view *v, size_t id, mlc_node n, mlc_attr attr);
void mlc_spatial_execute(mlc_view *v, size_t id, mlc_node n, mlc_attr attr,
                         int reverse, unsigned threads, float *scratch);
size_t mlc_spatial_scratch(const mlc_view *v, size_t id, mlc_node n, mlc_attr attr);

int mlc_infer_shape(mlc_native *m, mlc_view *views, size_t id, const size_t *dims);
void mlc_execute_cpu(mlc_workspace *work, size_t id, mlc_node op,
                     int reverse, unsigned threads);

#endif
