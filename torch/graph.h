#ifndef MLC_TORCH_GRAPH_H
#define MLC_TORCH_GRAPH_H

#include "weights.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlc_graph mlc_graph;

/* Owned by one graph. Views, shapes and data pointers remain valid until
 * mlc_graph_free. The data are dense, logical row-major floats, including
 * after transpose and permute. A scalar has rank 0 and count 1. */
typedef struct {
    const char *name;
    size_t rank, count;
    const size_t *shape;
    float *data;
} mlc_tensor;

/* Compile a static torch.export program for CPU inference. create copies
 * parameters and buffers, so the weights may be closed on return. load
 * accepts a UTF-8 path. Failure leaves *out NULL. error is optional and
 * capacity counts bytes including the terminating NUL. */
MLC_TORCH_API int mlc_graph_load(const char *path, mlc_graph **out,
    char *error, size_t capacity);
MLC_TORCH_API int mlc_graph_create(const mlc_weights *weights, mlc_graph **out,
    char *error, size_t capacity);
MLC_TORCH_API void mlc_graph_free(mlc_graph *graph);

/* Inputs and outputs follow the flattened export signature. find accepts
 * export node names and original state_dict keys. Fill input data before
 * run, then read outputs or intermediate results. Parameter edits are
 * visible to the next run. Each graph requires exclusive use during run. */
MLC_TORCH_API size_t mlc_graph_input_count(const mlc_graph *graph);
MLC_TORCH_API size_t mlc_graph_output_count(const mlc_graph *graph);
MLC_TORCH_API const mlc_tensor *mlc_graph_input(const mlc_graph *graph, size_t index);
MLC_TORCH_API const mlc_tensor *mlc_graph_output(const mlc_graph *graph, size_t index);
MLC_TORCH_API const mlc_tensor *mlc_graph_find(const mlc_graph *graph, const char *name);
/* threads is passed to matrix kernels. 0 selects automatically. */
MLC_TORCH_API int mlc_graph_run(mlc_graph *graph, unsigned threads);

#ifdef __cplusplus
}
#endif
#endif
