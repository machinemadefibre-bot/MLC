#ifndef MLC_NATIVE_INTERNAL_H
#define MLC_NATIVE_INTERNAL_H

#include "mlc_native.h"

/* In compile order, all operands are already shaped. At run time, all
 * data and adjoint slices are disjoint except for repeated node IDs. */
int mlc_infer_shape(mlc_view *views, size_t id, mlc_node op);
void mlc_execute_cpu(mlc_view *views, size_t id, mlc_node op,
                     int reverse, unsigned threads);

#endif
