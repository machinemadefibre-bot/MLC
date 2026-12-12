#ifndef MLC_NATIVE_H
#define MLC_NATIVE_H

#include <mlc/torch/graph.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlc_native mlc_native;
typedef struct mlc_workspace mlc_workspace;

enum {
    MLC_INPUT = 0, MLC_PARAMETER = 1, MLC_MATMUL = 2, MLC_AFFINE = 3,
    MLC_ADD = 4, MLC_MUL = 5, MLC_TANH = 6, MLC_SILU_OP = 7, MLC_MSE = 8,
    MLC_SUB = 9, MLC_SUM = 10, MLC_MEAN = 11,
    MLC_CONSTANT = 12, MLC_LINEAR_OP = 13, MLC_RELU = 14, MLC_SIGMOID = 15,
    MLC_DIV = 16, MLC_POW, MLC_LEAKY_RELU, MLC_NEG, MLC_ABS, MLC_EXP,
    MLC_LOG, MLC_SQRT, MLC_RSQRT, MLC_GELU, MLC_GELU_TANH,
    MLC_SOFTMAX, MLC_LOG_SOFTMAX, MLC_SUM_AXIS, MLC_MEAN_AXIS, MLC_LAYER_NORM,
    MLC_RESHAPE, MLC_PERMUTE, MLC_SELECT, MLC_SELECT_END, MLC_CAT, MLC_DETACH,
    MLC_CONV2D, MLC_MAX_POOL2D, MLC_AVG_POOL2D, MLC_ADAPTIVE_AVG_POOL2D,
    MLC_DROPOUT, MLC_BATCH_NORM, MLC_BATCH_STATS, MLC_BATCH_COUNT,
    MLC_INDEX_INPUT, MLC_INDEX_CONSTANT, MLC_EMBEDDING, MLC_GATHER, MLC_ATTENTION
};

/* Leaves use a,b,c for [batch,rows,columns]. Operators use zero-based
 * indices of earlier nodes. Unused fields are zero. AFFINE(x,w,b) is
 * x @ transpose(w) + b with b shaped [1,1,outputs]. LINEAR_OP omits b.
 * CONSTANT is stored with the model and excluded from updates. MSE takes a mean
 * over equal shapes. SUM and MEAN reduce all axes to a scalar.
 * ADD, SUB, MUL and DIV broadcast singleton axes, MATMUL and
 * AFFINE broadcast leading axes. For INPUT each zero extent is a dynamic
 * dimension, bound in axis order (slot 1 is MLC_DYNAMIC_BATCH). Parameters
 * and constants are fixed and positive. Model views have count 0 when
 * unresolved. Shapes are dense and left-padded to at least three axes. */
enum { MLC_DYNAMIC_BATCH = 0 };
typedef struct { size_t op, a, b, c; } mlc_node;
enum { MLC_CPU = 0, MLC_OPENCL = 1, MLC_NPU = 2 };
enum { MLC_DEVICE_ERROR = -5 };
typedef struct {
    unsigned backend;
    size_t index;
    char name[256], vendor[128], driver[128];
} mlc_device_info;
typedef struct {
    uint64_t forward, backward, kernels, uploaded, downloaded;
} mlc_device_stats;

/* CPU index 0 is always available. MLC_OPENCL enumerates GPUs only.
 * MLC_NPU uses OpenVINO with internal FP16 matrix products (including
 * gradient products). Its input/output buffers, bias and gradient
 * accumulation on the host remain F32.
 * A workspace owns its selected device, which runs MATMUL, LINEAR_OP and
 * AFFINE. Other operators, AdamW and public tensor storage stay on CPU.
 * No automatic fallback. A successful change clears the current pass and
 * device counters, preserving inputs, bindings and optimizer state. A failed
 * change leaves the previous device usable. Checkpoints load on CPU.
 * Stats count completed accelerator product nodes, submitted kernels and
 * bytes transferred. Either destination of workspace_device may be NULL.
 * The last device error string is owned by the workspace. */
size_t mlc_device_count(unsigned backend);
int mlc_device_query(unsigned backend, size_t index, mlc_device_info *info);
int mlc_workspace_set_device(mlc_workspace *work, unsigned backend, size_t index);
int mlc_workspace_device(const mlc_workspace *work, mlc_device_info *info,
                         mlc_device_stats *stats);
const char *mlc_workspace_device_error(const mlc_workspace *work);
/* Views are owned by the model/workspace, never allocated by callers.
 * The original three-dimensional prefix is preserved. For rank > 3,
 * shape[0] folds all outer axes before rows and columns. Read the full
 * shape and strides from dims and strides. All metadata is read-only. */
typedef struct {
    mlc_dtype dtype;
    unsigned device;
    size_t shape[3], stride[3], count;
    float *data, *grad;
    size_t rank;
    size_t *dims, *strides;
    /* MLC_I64 only. Index inputs use indices with data and grad NULL. */
    int64_t *indices;
} mlc_view;

/* DROPOUT(a, mlc_float_attr(probability), eval) uses inverted dropout.
 * BATCH_NORM(a, mean, variance) takes two distinct per-channel CONSTANT
 * buffers. BATCH_STATS(a) uses batch statistics without running buffers.
 * Their five attributes are [channel_axis, mlc_float_attr(epsilon),
 * mlc_float_attr(momentum), eval, counter_id+1]. Use zero for no counter.
 * Scale and bias follow as ordinary broadcast MUL and ADD operations.
 * BATCH_COUNT(lo32,hi32,0) is a persistent unsigned 64-bit counter. Its
 * scalar F32 view is for display. Read the exact count with the getter.
 * The model owns running state. Use exclusive access during updates.
 * Nodes read the running state at forward entry. A buffer also consumed
 * as data keeps that snapshot in its workspace through backward. Inspect
 * mlc_native_tensor for committed state after the forward succeeds. */
size_t mlc_float_attr(float value);
int mlc_native_batch_count(const mlc_native *model, size_t id, uint64_t *count);

/* Training-capable workspaces default to the graph's per-node settings.
 * Inference workspaces default to EVAL. A mode change or reseed invalidates
 * the previous pass. TRAIN enables updates even in a forward-only workspace.
 * Untracked normalization always uses batch statistics. Only successful
 * forwards consume a random frame or update running state. The seed and
 * next frame number are saved in checkpoints, alongside the mode. */
enum { MLC_EVAL, MLC_TRAIN, MLC_AS_EXPORTED };
int mlc_workspace_set_mode(mlc_workspace *work, unsigned mode);
unsigned mlc_workspace_mode(const mlc_workspace *work);
int mlc_workspace_set_seed(mlc_workspace *work, uint64_t seed);
int mlc_workspace_random(const mlc_workspace *work, uint64_t *seed, uint64_t *frame);

/* create_ex and extend_ex accept an optional array of count attributes,
 * one per node. A zero count means no attributes. The model copies all
 * values. Dimensions and axes refer to the padded row-major shape.
 *
 * Leaf shape attributes replace a,b,c (all zero) with any rank >=3.
 * For INPUT and RESHAPE use c=1 to append one symbol ID per axis to the
 * shape. A positive ID replaces its extent with that runtime binding.
 * Symbol IDs are one-based. For RESHAPE the first operand is a; one zero
 * extent without a symbol may be inferred from the element count.
 * Imported INPUT and RESHAPE also use c=2, b=rank to retain bounds or
 * checked derived extent programs in model files. To rebind an imported
 * graph supply the positive sizes of its independent symbols in order.
 * PERMUTE(a) has one source axis per destination axis as attributes.
 * SELECT(a,b,c) takes index c along axis b. SELECT_END counts from the end
 * with c=0 meaning last. CAT(a,b,c) concatenates a and b along axis c.
 * SUM_AXIS, MEAN_AXIS take axis b and keepdim c (0 or 1); SOFTMAX and
 * LOG_SOFTMAX use axis b. LAYER_NORM(a,b,c) normalizes the suffix starting
 * at c using scalar epsilon node b; append MUL/ADD for trainable affine.
 * POW and LEAKY_RELU use broadcast operand b as exponent or slope.
 * CONV2D(a,b) uses OIHW weights b; add a broadcast bias separately.
 * CONV2D, MAX_POOL2D, AVG_POOL2D take twelve values: kernel, stride, pad,
 * dilation (H,W pairs), groups, ceil_mode, include_pad, divisor_override.
 * ADAPTIVE_AVG_POOL2D takes output H,W.
 * INDEX_INPUT and INDEX_CONSTANT are signed I64 leaves with the shape
 * conventions of INPUT and CONSTANT. GATHER(a,indices,axis) gathers a
 * dense tensor along one axis. EMBEDDING(weight,indices,logical_rank)
 * accepts a [1,vocabulary,width] weight, the unpadded index rank in c,
 * and optional [padding_idx+1,scale_grad_by_freq] (zero means no padding).
 * ATTENTION(q,k,v) attributes are [mask_id+1,boolean,causal,gqa,
 * has_scale,mlc_float_attr(scale),mlc_float_attr(dropout)]. A zero mask ID
 * field means no mask. Boolean masks store 1 to keep and 0 to exclude.
 * Eval disables attention dropout. Query, key and value are dense F32. */
typedef struct { size_t count; const size_t *values; } mlc_attr;
int mlc_native_create_ex(const mlc_node *nodes, const mlc_attr *attrs,
                         size_t count, mlc_native **out);
int mlc_native_extend_ex(const mlc_native *base, const mlc_node *tail,
                         const mlc_attr *attrs, size_t count, mlc_native **out);
const mlc_attr *mlc_native_attrs(const mlc_native *model);
size_t mlc_native_symbol_count(const mlc_native *model);

/* Create copies the node list and initializes all parameters to zero.
 * Both constructors set *out to NULL on error. Model owns parameters.
 * Save stores topology and parameters. Load accepts both models and
 * checkpoints, without creating a training workspace.
 * Model views have data for parameters, constants and counters. Pointers remain
 * valid until free. File names are UTF-8. */
int mlc_native_create(const mlc_node *nodes, size_t count, mlc_native **out);
/* Copy a graph and its state and append native operations, e.g. a loss.
 * Tail references use IDs in the resulting combined graph. */
int mlc_native_extend(const mlc_native *base, const mlc_node *tail,
                      size_t count, mlc_native **out);
#if MLC_TORCH_GRAPH_VALUES >= 2
/* Copy a torch.export graph. ids needs mlc_graph_value_count(graph)
 * entries and maps graph value IDs to native IDs on success. Use
 * mlc_graph_value_id(graph, mlc_graph_input(graph, i)) for input i.
 * Parameters with requires_grad are trainable. BatchNorm running state
 * is updated by training forwards. Other buffers remain constants.
 * error may be NULL. No source pointers are retained. */
int mlc_native_import(const mlc_graph *graph, size_t *ids, size_t capacity,
                      mlc_native **out, char *error, size_t error_capacity);
#endif
void mlc_native_free(mlc_native *model);
int mlc_native_save(const mlc_native *model, const char *path);
int mlc_native_load(const char *path, mlc_native **out);
const mlc_node *mlc_native_nodes(const mlc_native *model, size_t *count);
const mlc_view *mlc_native_tensor(const mlc_native *model, size_t id);

/* A checkpoint includes the graph, all parameters, selected output, batch
 * binding, active AdamW moments, step count and last successful config.
 * Call after an optimizer update. Transient activations and gradients are
 * omitted. On load failure both outputs are NULL. Free work before model. */
int mlc_checkpoint_save(const mlc_workspace *work, const char *path);
int mlc_checkpoint_load(const char *path, mlc_native **model, mlc_workspace **work);
int mlc_workspace_optimizer(const mlc_workspace *work, uint64_t *steps,
                            mlc_adamw_config *config);

/* Compile only the ancestors of output. The workspace borrows model and
 * owns all inputs, temporaries, gradients and AdamW state. Use one workspace
 * per execution stream. Training requires exclusive access to parameters.
 * Workspace views remain valid until resize or free. Inactive IDs return
 * NULL. Fill input data before forward and keep all values unchanged until
 * backward. A nonzero training flag enables gradients and optimizer state. */
int mlc_workspace_create(mlc_native *model, size_t output, int training,
                         mlc_workspace **out);
/* create uses shape hints or one. Specify a positive batch here for
 * another binding. Changing the batch retains optimizer state and invalidates
 * data and gradient views. Refill inputs before forward. On failure the
 * entire original workspace remains usable. */
int mlc_workspace_create_batch(mlc_native *model, size_t output, int training,
                               size_t batch, mlc_workspace **out);
int mlc_workspace_set_batch(mlc_workspace *work, size_t batch);
/* Bind all dynamic dimensions, slot 1 first. Defaults come from input
 * extent hints (or one if zero). The dimension array has symbol_count
 * entries. On failure the previous workspace remains intact. */
int mlc_workspace_create_dims(mlc_native *model, size_t output, int training,
                              const size_t *dims, size_t count, mlc_workspace **out);
int mlc_workspace_set_dims(mlc_workspace *work, const size_t *dims, size_t count);
const size_t *mlc_workspace_dims(const mlc_workspace *work);
/* Optional mixed precision. GEMM inputs (activations and weights)
 * round through F16 or BF16 before multiplication. CPU and OpenCL
 * use F32 multiplication and accumulation. See MLC_NPU above.
 * Bias, adjoints, model, optimizer and public tensor views remain F32.
 * Changing precision invalidates any pending forward/backward pass but
 * keeps inputs, batch and optimizer state. Checkpoints retain the mode. */
int mlc_workspace_set_precision(mlc_workspace *work, mlc_dtype precision);
mlc_dtype mlc_workspace_precision(const mlc_workspace *work);
void mlc_workspace_free(mlc_workspace *work);
const mlc_view *mlc_workspace_tensor(const mlc_workspace *work, size_t id);
/* threads=0 lets GEMM choose. Backward recomputes fresh gradients of the
 * sum of the selected output. Step consumes them on success. Failure
 * preserves moments, parameters and step number for a retry. */
int mlc_forward(mlc_workspace *work, unsigned threads);
int mlc_backward(mlc_workspace *work, unsigned threads);
/* Vector-Jacobian product for an arbitrary output. seed holds one element
 * per output in row-major order. NULL and zero select the all-ones seed. */
int mlc_backward_from(mlc_workspace *work, const float *seed, size_t count,
                      unsigned threads);
int mlc_step(mlc_workspace *work, const mlc_adamw_config *config);

#ifdef __cplusplus
}
#endif
#endif
