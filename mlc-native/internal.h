#ifndef MLC_NATIVE_INTERNAL_H
#define MLC_NATIVE_INTERNAL_H

#include "mlc_native.h"

struct mlc_workspace {
    mlc_native *model;
    mlc_view *views;
    size_t *plan;
    size_t output, length, parameters, gradients, batch;
    float *arena, *grad, *first, *second, *weights;
    uint64_t steps;
    mlc_adamw_config config;
    enum { EMPTY, FORWARD, BACKWARD } phase;
};

/* Validate a freshly decoded training workspace before handing it out. */
int mlc_optimizer_validate(const mlc_workspace *work);

/* In compile order, all operands are already shaped. At run time, all
 * data and adjoint slices are disjoint except for repeated node IDs. */
int mlc_infer_shape(mlc_view *views, size_t id, mlc_node op);
void mlc_execute_cpu(mlc_view *views, size_t id, mlc_node op,
                     int reverse, unsigned threads);

#endif
