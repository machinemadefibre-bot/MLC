#ifndef MLC_TORCH_GRAPH_H
#define MLC_TORCH_GRAPH_H

#include "weights.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlc_graph mlc_graph;

/* Owned by one graph. Views, shapes and data pointers remain valid until
 * mlc_graph_free. Dense row-major floating data stay contiguous after
 * transpose and permute. A scalar has rank 0 and count 1. Index inputs
 * are stored losslessly in indices, with data NULL. */
typedef struct {
    const char *name;
    size_t rank, count;
    const size_t *shape;
    float *data;
    /* Discrete inputs use this signed 64-bit buffer instead of data.
     * Boolean masks use exact 0/1 in data. */
    int64_t *indices;
    int boolean;
} mlc_tensor;

/* Compile a fixed-shape plan for CPU inference. For symbolic programs
 * load/create use the input extents saved by torch.export. create copies
 * parameters and buffers, so the weights may be closed on return. load
 * accepts a UTF-8 path. Failure leaves *out NULL. error is optional and
 * capacity counts bytes including the terminating NUL. */
MLC_TORCH_API int mlc_graph_load(const char *path, mlc_graph **out,
    char *error, size_t capacity);
MLC_TORCH_API int mlc_graph_create(const mlc_weights *weights, mlc_graph **out,
    char *error, size_t capacity);
/* Specialize the same export for new input extents. Supply one positive
 * size per independent input symbol, in order of first occurrence across
 * input axes (sizes[id-1]). Shared symbols reuse the same entry. */
MLC_TORCH_API int mlc_graph_create_bound(const mlc_weights *weights,
    const size_t *sizes, size_t count, mlc_graph **out, char *error, size_t capacity);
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

/* Read the static graph in topological order. Each value is one input,
 * state tensor (key != NULL) or operation (target != NULL). Operation
 * targets omit "torch.ops.aten.". The three operand IDs describe unary,
 * binary, matrix and linear operations. SIZE_MAX means absent. For a
 * scalar RHS use scalar, and for add/sub use alpha. Other operators may
 * need additional attributes and must be recognized before conversion.
 * Pointers are borrowed until graph_free. IDs are local to the graph. */
#define MLC_TORCH_GRAPH_VALUES 5
typedef struct {
    const mlc_tensor *tensor;
    const char *key, *target;
    size_t x, other, bias;
    float scalar, alpha;
    int trainable;
} mlc_graph_value;
MLC_TORCH_API size_t mlc_graph_value_count(const mlc_graph *graph);
MLC_TORCH_API size_t mlc_graph_value_id(const mlc_graph *graph, const mlc_tensor *tensor);
MLC_TORCH_API int mlc_graph_value_at(const mlc_graph *graph, size_t id, mlc_graph_value *out);
/* IDs 1..symbol_count denote independent dynamic input extents. Other
 * dimensions return zero. Concrete shapes reflect the compiled sizes. */
MLC_TORCH_API size_t mlc_graph_symbol_count(const mlc_graph *graph);
MLC_TORCH_API size_t mlc_graph_dimension_symbol(const mlc_graph *graph, size_t id, size_t axis);
/* One for a derived axis such as batch * sequence, zero otherwise. */
MLC_TORCH_API size_t mlc_graph_dimension_derived(const mlc_graph *graph, size_t id, size_t axis);

/* Exported range bounds use zero for an absent maximum. Derived shape
 * programs contain only integer arithmetic and slot references. They
 * are owned by the graph; a copied program is independent of the graph.
 * Passing NULL sizes validates its structure without binding extents. */
MLC_TORCH_API int mlc_graph_symbol_range(const mlc_graph *graph, size_t symbol,
                                         size_t *minimum, size_t *maximum);
MLC_TORCH_API const size_t *mlc_graph_dimension_program(const mlc_graph *graph,
    size_t id, size_t axis, size_t *words);
MLC_TORCH_API int mlc_graph_evaluate_dimension(const size_t *program, size_t words,
    const size_t *sizes, size_t count, size_t *extent);

/* Normalized ATen attributes. Axes are zero-based in the export tensor.
 * axes is a permutation for reorder operations or a stride map (zero for
 * reduced axes) for reductions. parts holds concatenation operands. */
typedef struct {
    const size_t *axes;
    const mlc_tensor *const *parts;
    size_t axis, index, length, mean, variance;
    int keep, from_end, approximate;
    size_t spatial[12];
} mlc_graph_attrs;
MLC_TORCH_API int mlc_graph_attributes(const mlc_graph *graph, size_t id, mlc_graph_attrs *out);

/* Training metadata for native graph import. An INT64 batch counter
 * is returned exactly, independently of the dense F32 view. The static
 * executor remains inference-only: dropout is disabled, available running
 * statistics are frozen, and untracked normalization uses batch statistics. */
typedef struct {
    int training, is_counter;
    float momentum, probability;
    size_t counter;
    uint64_t batches;
} mlc_graph_training;
MLC_TORCH_API int mlc_graph_training_at(const mlc_graph *graph, size_t id,
                                        mlc_graph_training *out);
/* Extra arguments for embedding, gather and scaled dot product attention.
 * padding stores padding_idx+1, zero for none. mask is SIZE_MAX when absent.
 * query/key/value use the x/other/bias fields of mlc_graph_value. */
typedef struct {
    size_t padding, axis, mask;
    int frequency, has_scale, causal, gqa, boolean;
    float scale, dropout;
} mlc_graph_sequence;
MLC_TORCH_API int mlc_graph_sequence_at(const mlc_graph *graph, size_t id,
                                        mlc_graph_sequence *out);

/* Dense index lookup. With embedding set, x is [vocabulary,width] and
 * each index selects a full row. Otherwise x and index have equal rank.
 * A non-NULL adjoint adds to dx, otherwise write y. frequency, when used,
 * points to vocabulary-sized size_t scratch for scaling row gradients. */
MLC_TORCH_API int mlc_index_run(const float *x, const size_t *dims, size_t rank,
    const int64_t *indices, const size_t *shape, size_t count, size_t axis,
    int embedding, size_t padding, size_t *frequency, float *y, float *dx, const float *dy);

/* threads is passed to matrix kernels. 0 selects automatically. */
MLC_TORCH_API int mlc_graph_run(mlc_graph *graph, unsigned threads);

#ifdef __cplusplus
}
#endif
#endif
