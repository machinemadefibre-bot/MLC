# PyTorch models in C11

Link `mlc::torch` to read model parameters or execute a graph on the CPU.
The C application uses the installed SDK. Only the export step uses Python
and PyTorch. The example below was checked with PyTorch 2.13.0 on CPU.

## Build and run the example

From the SDK source root, build and install the C libraries. Enabling
`MLC_BUILD_TORCH` also builds the matrix backend. Both extensions are off by
default in an embedded build.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
cmake --install build --config Release --prefix "$PWD/sdk"
python torch/examples/export.py
cmake -S torch/examples -B example "-DCMAKE_PREFIX_PATH=$PWD/sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build example --config Release
```

Run `./example/fit_export` or `.\example\Release\fit_export.exe` from the
directory containing `linear.pt2`. The program prints the
prediction before and after one optimizer step, approximately 1.375 and
1.361459. The [C source](../torch/examples/fit_export.c) and its
[CMake file](../torch/examples/CMakeLists.txt) can be built separately using only the
installed SDK. On a second machine copy the resulting executable and
`linear.pt2`, plus any shared libraries selected at build time.

The example uses the graph for both forward passes. It supplies the backward
pass for its linear layer explicitly through `mlc_huber` and
`mlc_dense_backward`, then updates weight and bias with `mlc_adamw`.
For automatic differentiation see [Training an export](#training-an-export).

## Export an existing model

A state dictionary carries weights. A `.pt2` export also captures the
operations, input signature and parameter bindings. Follow the
[linear exporter](../torch/examples/export.py) with representative inputs
for your model. Use `model.eval()` for inference behavior or `model.train()`
before export to retain training settings on supported nodes. Only operations
present in the exported graph can change behavior in MLC.

Use `torch.export.export` and `torch.export.save`. The
[export format](https://docs.pytorch.org/docs/stable/export.html) and
[serialization schema](https://github.com/pytorch/pytorch/blob/main/torch/_export/serde/schema.py)
can change between PyTorch releases.

### Run inference

Link `mlc::torch` and include `<mlc/torch/graph.h>`. Load the archive with
`mlc_graph_load`, fill inputs, call `mlc_graph_run` and read outputs only
on success. Reuse the graph by refilling inputs. Calls on the same graph
require exclusive access. Use 0 for automatic thread selection or 1 for
a single thread. Release the graph with `mlc_graph_free`.

The graph executor always runs inference. It disables Dropout and uses
saved BatchNorm statistics when available. Untracked normalization uses
batch statistics. For training, [import into MLC Native](#training-an-export).

Use `mlc_graph_input_count` and `mlc_graph_output_count` for the flattened
signature. Check shape, count and storage before copying. For discrete
inputs, write signed 64-bit values to `indices`. Otherwise use `data` for
dense row-major floats, with exact 0 or 1 for boolean masks. The graph owns
the views. `mlc_graph_find` looks up exported node names and original state
keys. Edits to parameters affect later calls on that graph.

## Dynamic input shapes

Each C inference plan has concrete shapes. `mlc_graph_load` and
`mlc_graph_create` use the example extents saved by `torch.export`.
To specialize a second plan from the same open weights, bind one positive
extent per independent input symbol in order of first appearance across
the input axes. Shared symbols take a single entry. For example, if batch
and sequence length are the only symbols and occur in that order, use

```c
const size_t sizes[] = {4, 128};
char error[256];
mlc_graph *plan = NULL;
int rc = mlc_graph_create_bound(weights, sizes, 2, &plan, error, sizeof error);
```

Each successful plan owns its weight copy. Release it with `mlc_graph_free`.
Inspect `mlc_graph_symbol_count` and `mlc_graph_dimension_symbol` on an
existing plan. Symbol IDs start at one. A zero ID can mean a fixed or
derived dimension. Use `mlc_graph_dimension_derived` to identify the latter.

The compiler checks exported minimum and maximum bounds. Inspect them
with `mlc_graph_symbol_range`. A zero maximum denotes no upper bound.
Parameters and buffers have fixed dimensions. The loader accepts independent
input symbols and a subset of integer expressions for derived axes,
including sums, products and floor division. It does not solve general
equations between input dimensions. Inspect a derived expression with
`mlc_graph_dimension_program` and evaluate it with
`mlc_graph_evaluate_dimension`. The program belongs to its graph.

Native import preserves supported input bounds and derived reshape
expressions. Call `mlc_workspace_set_dims` with **only independent sizes**
in symbol order. The workspace checks the bounds and recomputes derived
dimensions. A failed rebind preserves the old workspace. Reacquire views
after successful resizing. Native tensors must be nonempty.

## Training an export

Use the `linear.pt2` generated above. This version supplies the Huber loss
gradient at the output. MLC differentiates the graph and updates the
parameters. Save the code as `imported/main.c` and reuse the
[homepage CMakeLists.txt](../README.md#how-a-graph-works) in `imported/`.

```c
#include <mlc_native.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    char error[256] = {0};
    mlc_graph *g = NULL;
    mlc_native *model = NULL;
    mlc_workspace *w = NULL;
    size_t *ids = NULL;
    int rc = mlc_graph_load("linear.pt2", &g, error, sizeof error);
    if (rc) goto done;

    const mlc_tensor *x = mlc_graph_input(g, 0), *y = mlc_graph_output(g, 0);
    const float sample[] = {0.5f, -1.0f, 2.0f};
    rc = MLC_INVALID;
    if (!x || !y || !x->data || !y->data || x->count != 3 || y->count != 1)
        goto done;
    size_t n = mlc_graph_value_count(g);
    ids = calloc(n, sizeof *ids);
    if (!ids) { rc = MLC_SHORT; goto done; }
    rc = mlc_native_import(g, ids, n, &model, error, sizeof error);
    if (rc) goto done;

    size_t in = ids[mlc_graph_value_id(g, x)];
    size_t out = ids[mlc_graph_value_id(g, y)];
    rc = mlc_workspace_create(model, out, 1, &w);
    if (rc) goto done;
    const mlc_view *input = mlc_workspace_tensor(w, in);
    if (!input) { rc = MLC_INVALID; goto done; }
    memcpy(input->data, sample, sizeof sample);
    const float *prediction = mlc_workspace_tensor(w, out)->data;
    mlc_adamw_config opt = {0.003, 0.9, 0.999, 1e-8, 0.01, MLC_ADAMW_LERP};
    float target = 0, loss, dy;
    rc = mlc_forward(w, 1);
    if (!rc) printf("Before %.9g\n", *prediction);
    if (!rc) rc = mlc_huber(1, prediction, &target, 1, &dy, &loss);
    if (!rc) rc = mlc_backward_from(w, &dy, 1, 1);
    if (!rc) rc = mlc_step(w, &opt);
    if (!rc) rc = mlc_forward(w, 1);
    if (!rc) printf("After %.9g\n", *prediction);
done:
    if (rc) fprintf(stderr, "MLC error %d %s\n", rc, error);
    free(ids);
    mlc_workspace_free(w);
    mlc_native_free(model);
    mlc_graph_free(g);
    return rc != MLC_OK;
}
```

```sh
cmake -S imported -B imported-build -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$PWD/sdk"
cmake --build imported-build --config Release
./imported-build/demo
```

For Visual Studio, run `.\imported-build\Release\demo.exe`. Expect
`Before 1.375` and `After 1.36145878` to the displayed precision. The
`ids` array maps graph value IDs to native node IDs. Keep the required
input and output IDs for deployment. The native model owns a copy of the
weights. After extracting the IDs, the original graph can be freed.

For an in-graph objective, append a target and loss with `mlc_native_extend`
or `mlc_native_extend_ex`. Only parameters exported with `requires_grad`
participate in optimizer updates. Frozen weights are constants. Tracked
BatchNorm buffers can change on training forwards. A fresh import starts
without PyTorch optimizer state. Use a [native checkpoint](guide.md#training-and-evaluation)
to resume with AdamW, mode and random state.

## Supported graphs

The inference reader accepts tensor inputs, parameters, persistent buffers,
tensor constants, single-output ATen nodes and one or more tensor outputs.
Graph execution uses float32, including converted half, bfloat16 and double
data. Conversion and different accumulation orders can change rounding.
Supported int32 and int64 index inputs use `indices` in the C API.
General integer arithmetic, sparse gradients, arbitrary state mutations,
custom operators, general control flow and tuple-producing nodes are
outside this subset. The error buffer identifies the failing
input or node and its target when present in the archive.

The table lists exact supported overloads after `torch.ops.aten.`.

| Operation | Export targets |
|---|---|
| Linear and matrix products | `linear.default`, `matmul.default`, `mm.default`, `bmm.default` |
| Elementwise, with scalar or broadcast operands | `add.Tensor`, `add.Scalar`, `sub.Tensor`, `sub.Scalar`, `mul.Tensor`, `mul.Scalar`, `div.Tensor`, `div.Scalar`, `pow.Tensor_Scalar`, `pow.Tensor_Tensor` |
| Activation and unary math | `relu.default`, `leaky_relu.default`, `gelu.default` (exact or tanh), `sigmoid.default`, `silu.default`, `tanh.default`, `neg.default`, `abs.default`, `exp.default`, `log.default`, `sqrt.default`, `rsqrt.default` |
| Layout and indexing | `reshape.default`, `view.default`, `flatten.using_ints`, `squeeze.default`, `squeeze.dim`, `unsqueeze.default`, `transpose.int`, `t.default`, `numpy_T.default`, `permute.default`, `select.int`, `cat.default` |
| Normalization | `layer_norm.default`, `batch_norm.default`, `softmax.int`, `log_softmax.int` |
| Reduction | `sum.default`, `sum.dim_IntList`, `mean.default`, `mean.dim` |
| Images in CHW or NCHW order | `conv2d.default` (numeric padding, stride, dilation and groups), `max_pool2d.default`, `avg_pool2d.default`, `adaptive_avg_pool2d.default` |
| Sequence operations | `embedding.default`, `gather.default`, `scaled_dot_product_attention.default` |
| Copies and Dropout | `clone.default`, `detach.default`, `alias.default`, `lift_fresh_copy.default`, `contiguous.default`, `dropout.default` |

See [tokens and attention](guide.md#tokens-and-attention) for dense lookup,
grouped-query attention, masks and CPU execution. `mlc_graph_sequence_at`
returns the normalized attributes for these operations.
`mlc_graph_training_at` exposes BatchNorm and Dropout metadata.

## Load only the weights

[weights.h](../torch/weights.h) reads stored ZIP state dictionaries produced by
`torch.save(model.state_dict(), path)`, supported `.pt2` archives and
safetensors. A state dictionary provides names and data. Supply the model
structure yourself or export a `.pt2` for automatic graph binding. The
reader handles tensor records without importing Python or invoking
serialized Python functions. Whole pickled modules and arbitrary Python
objects are unsupported.

Use `mlc_weights_load` with a UTF-8 path for a private snapshot or
`mlc_weights_open` with immutable bytes kept alive by the caller.
`mlc_weights_map` prefers a read-only file mapping and falls back to a copy
if mapping is unavailable. Keep the file contents and length unchanged
until `mlc_weights_close`. Graph construction still copies the weights.

Enumerate with `mlc_weights_count` and
`mlc_weights_at`, or look up a name with `mlc_weights_find`. Materialize
strided storage with `mlc_weight_f32` (capacity in floats) or
`mlc_weight_copy` (capacity in bytes, native byte order and original dtype).
Call `mlc_weights_close` after using the views. A graph created from the
archive with `mlc_graph_create` owns its own copy of the parameters.
