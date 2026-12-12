#ifndef MLC_NATIVE_H
#define MLC_NATIVE_H

#include <mlc/torch/weights.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlc_native mlc_native;
typedef struct mlc_workspace mlc_workspace;

enum {
    MLC_INPUT = 0, MLC_PARAMETER = 1, MLC_MATMUL = 2, MLC_AFFINE = 3,
    MLC_ADD = 4, MLC_MUL = 5, MLC_TANH = 6, MLC_SILU_OP = 7, MLC_MSE = 8,
    MLC_SUB = 9, MLC_SUM = 10, MLC_MEAN = 11
};

/* Leaves use a,b,c for [batch,rows,columns]. Operators use zero-based
 * indices of earlier nodes. Unused fields are zero. AFFINE(x,w,b) is
 * x @ transpose(w) + b with b shaped [1,1,outputs]. MSE takes a mean
 * over equal shapes. SUM and MEAN reduce all axes to a scalar.
 * ADD, SUB and MUL broadcast singleton axes, MATMUL and
 * AFFINE broadcast the batch axis. MLC_DYNAMIC_BATCH on an INPUT binds its
 * leading dimension at workspace creation. All other dimensions are fixed
 * and positive. Model views use zero for an unresolved batch and count. */
enum { MLC_DYNAMIC_BATCH = 0 };
typedef struct { size_t op, a, b, c; } mlc_node;
enum { MLC_CPU = 0 };
typedef struct {
    mlc_dtype dtype;
    unsigned device;
    size_t shape[3], stride[3], count;
    float *data, *grad;
} mlc_view;

/* Create copies the node list and initializes all parameters to zero.
 * Both constructors set *out to NULL on error. Model owns parameters.
 * Save stores topology and parameters. Load accepts both models and
 * checkpoints, without creating a training workspace.
 * Model views have data only for parameters. All model pointers remain
 * valid until free. File names are UTF-8. */
int mlc_native_create(const mlc_node *nodes, size_t count, mlc_native **out);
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
/* create binds dynamic inputs to one. Specify a positive batch here for
 * another binding. Changing the batch retains optimizer state and invalidates
 * data and gradient views. Refill inputs before forward. On failure the
 * entire original workspace remains usable. */
int mlc_workspace_create_batch(mlc_native *model, size_t output, int training,
                               size_t batch, mlc_workspace **out);
int mlc_workspace_set_batch(mlc_workspace *work, size_t batch);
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
