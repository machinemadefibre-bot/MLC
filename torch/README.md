# PyTorch models in C11

Link `mlc::torch` to read model parameters or execute a static graph on the CPU.
The C application uses the installed SDK. Only the export step uses Python
and PyTorch. The example below was checked with PyTorch 2.13.0 on CPU.

## Build and run the example

From the SDK source root, build and install the C libraries. Enabling
`MLC_BUILD_TORCH` also builds the matrix backend. Both extensions are off by
default in an embedded build.

```sh
cmake -S . -B build -DMLC_BUILD_TORCH=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=./install
cmake --build build --config Release
cmake --install build --config Release
python torch/examples/export.py
cmake -S torch/examples -B example -Dmlc_DIR=./install/lib/cmake/mlc -DCMAKE_BUILD_TYPE=Release
cmake --build example --config Release
```

Run `./example/fit_export` or `.\example\Release\fit_export.exe` from the
directory containing `linear.pt2`. Use the build's actual install library
directory in `mlc_DIR` if it differs from `lib`. The program prints the
prediction before and after one optimizer step, approximately 1.375 and
1.361459. The [C source](examples/fit_export.c) and its
[CMake file](examples/CMakeLists.txt) can be built separately using only the
installed SDK. On a second machine copy the resulting executable and
`linear.pt2`, plus any shared libraries selected at build time.

The example uses the graph for both forward passes. It supplies the backward
pass for its linear layer explicitly through `mlc_huber` and
`mlc_dense_backward`, then updates weight and bias with `mlc_adamw`.
Training a different architecture requires supplying its derivatives.
The graph executor has no automatic differentiation engine.

## Export an existing model

Prepare a model with its trained parameters and a representative input
tuple. Export in evaluation mode to capture inference behavior.

```python
import torch

model = model.cpu().float().eval()
inputs = (torch.randn(1, 3, 32, 32),)
program = torch.export.export(model, inputs)
torch.export.save(program, "model.pt2")
```

Use the model's actual input shapes. Serialization follows
[torch.export](https://docs.pytorch.org/docs/stable/export.html) and the
[PyTorch export schema](https://github.com/pytorch/pytorch/blob/main/torch/_export/serde/schema.py).
Export formats can change between PyTorch releases. The
[complete generator](examples/export.py) creates a deterministic example.

Consume the installed package from CMake.

```cmake
find_package(mlc REQUIRED COMPONENTS torch)
target_link_libraries(my_program PRIVATE mlc::torch)
```

For a single input and a single output, a minimal C caller can copy
the contiguous floats directly.

```c
#include <mlc/torch/graph.h>
#include <stdio.h>
#include <string.h>

int predict(const float *x, size_t n, float *y, size_t capacity) {
    char error[256];
    mlc_graph *g;
    int rc = mlc_graph_load("model.pt2", &g, error, sizeof error);
    if (rc) {
        fprintf(stderr, "%s\n", error);
        return rc;
    }
    const mlc_tensor *in = mlc_graph_input(g, 0);
    const mlc_tensor *out = mlc_graph_output(g, 0);
    if (!in || !out || n != in->count || capacity < out->count) rc = MLC_INVALID;
    else {
        memcpy(in->data, x, n * sizeof(float));
        rc = mlc_graph_run(g, 0);
        if (!rc) memcpy(y, out->data, out->count * sizeof(float));
    }
    mlc_graph_free(g);
    return rc;
}
```

For repeated inference load once and refill each input before the next
`mlc_graph_run`. Its thread argument controls matrix kernels, with 0 for
automatic selection and 1 for a single thread. Calls on the same graph
require exclusive access. The graph owns inputs, parameters, buffers and
intermediate results. They stay allocated until `mlc_graph_free`. Query
`mlc_graph_input_count` and `mlc_graph_output_count` for flattened signature
order. Each tensor exposes its name, shape, rank, count and dense row-major
float data. `mlc_graph_find` searches exported node names first and then
original parameter and buffer keys. Updating a parameter's data affects
subsequent runs in memory. Saving model files is separate.

## Supported graphs

The importer accepts static tensor inputs, parameters, persistent buffers,
tensor constants, single-output ATen nodes and one or more tensor outputs.
Graph execution uses float32, including converted half, bfloat16 and double
data. Conversion and different accumulation orders can change rounding.
Symbolic dimensions, custom operators, mutable training graphs, stochastic
dropout, control flow, integer tensor computation and tuple-producing nodes
are outside the executor's scope. The error buffer identifies the failing
input or node and its target when present in the archive.

The table lists exact supported overloads after `torch.ops.aten.`.

| Operation | Export targets |
|---|---|
| Linear and matrix products | `linear.default`, `matmul.default`, `mm.default`, `bmm.default` |
| Elementwise, with scalar or broadcast operands | `add.Tensor`, `add.Scalar`, `sub.Tensor`, `sub.Scalar`, `mul.Tensor`, `mul.Scalar`, `div.Tensor`, `div.Scalar`, `pow.Tensor_Scalar`, `pow.Tensor_Tensor` |
| Activation and unary math | `relu.default`, `leaky_relu.default`, `gelu.default` (exact or tanh), `sigmoid.default`, `silu.default`, `tanh.default`, `neg.default`, `abs.default`, `exp.default`, `log.default`, `sqrt.default`, `rsqrt.default` |
| Layout and indexing | `reshape.default`, `view.default`, `flatten.using_ints`, `squeeze.default`, `squeeze.dim`, `unsqueeze.default`, `transpose.int`, `t.default`, `numpy_T.default`, `permute.default`, `select.int`, `cat.default` |
| Normalization | `layer_norm.default`, `batch_norm.default` (saved mean and variance), `softmax.int`, `log_softmax.int` |
| Reduction | `sum.default`, `sum.dim_IntList`, `mean.default`, `mean.dim` |
| Images in CHW or NCHW order | `conv2d.default` (numeric padding, stride, dilation and groups), `max_pool2d.default`, `avg_pool2d.default`, `adaptive_avg_pool2d.default` |
| Data copies | `clone.default`, `detach.default`, `alias.default`, `lift_fresh_copy.default`, `contiguous.default`, `dropout.default` (evaluation only) |

## Load only the weights

[weights.h](weights.h) reads stored ZIP state dictionaries produced by
`torch.save(model.state_dict(), path)`, supported `.pt2` archives and
safetensors. A state dictionary provides names and data. Supply the model
structure yourself or export a `.pt2` for automatic graph binding. The
reader handles tensor records without importing Python or invoking
serialized Python functions. Whole pickled modules and arbitrary Python
objects are unsupported.

Use `mlc_weights_load` with a UTF-8 path or `mlc_weights_open` with bytes
kept alive by the caller. Enumerate with `mlc_weights_count` and
`mlc_weights_at`, or look up a name with `mlc_weights_find`. Materialize
strided storage with `mlc_weight_f32` (capacity in floats) or
`mlc_weight_copy` (capacity in bytes, native byte order and original dtype).
Call `mlc_weights_close` after using the views. A graph created from the
archive with `mlc_graph_create` owns its own copy of the parameters.
