# MLC · CPU training and inference in C11

Train a small network, save its graph and weights, and run it in a second
C process. MLC 1.2.0 provides the CPU kernels, optimizer, model readers and
inference APIs. The separate [MLC Native experiment](mlc-native/README.md)
adds reverse-mode differentiation for graphs defined in C.

The libraries build offline with a C11 compiler and platform math and thread
libraries. Python and PyTorch are needed only to produce a PyTorch export.
No pretrained weights are included.

The [MIT License](LICENSE) covers both the MLC 1.2.0 libraries and the
experimental MLC Native graph engine.

**中文快速入门**　[原生训练与部署](mlc-native/README.md) 演示如何用纯 C
定义一张带分支的计算图，自动反向传播，保存模型，再在另一端加载预测。
原生图和 PyTorch 导出图使用不同的执行接口。

## Train and reload a model

Run the commands from the repository root with CMake 3.20+, Ninja and a C11
compiler. They use a local static install and work in a POSIX shell or
PowerShell with GCC on PATH. Use the `.exe` suffix on Windows if needed.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build --parallel
cmake --install build --prefix "$PWD/sdk"

cmake -S mlc-native -B native-build -G Ninja -DCMAKE_BUILD_TYPE=Release "-Dmlc_DIR=$PWD/sdk/lib/cmake/mlc"
cmake --build native-build --parallel
./native-build/fit_native train xor.safetensors
./native-build/fit_native predict xor.safetensors
```

The [example](mlc-native/fit_native.c) fits the four XOR inputs, in order
`(-1,-1)`, `(-1,1)`, `(1,-1)`, `(1,1)`. Expect four predictions close to
**0, 1, 1, 0** from each command. Training starts from fixed initial values
and replaces the named output file on success.

```text
X [1,4,2] → affine → tanh → Z ─┬─────────→ add → matmul → add bias → Y [1,4,1]
                               └─→ Z × Z ──┘                          │
target [1,4,1] ─────────────────────────────────────────────────────→ MSE
```

The same node `Z` feeds both branches. During backpropagation MLC Native
adds the contributions from all three uses of `Z`. For the residual
`Z + Z × Z`, the gradient arriving at `Z` is multiplied by `1 + 2 × Z`.
The example defines only the forward graph and loss. One update with a
training workspace and a configured AdamW optimizer takes three calls.

```c
#include "mlc_native.h"

int update(mlc_workspace *work, const mlc_adamw_config *opt) {
    int rc = mlc_forward(work, 1);
    if (!rc) rc = mlc_backward(work, 1);
    if (!rc) rc = mlc_step(work, opt);
    return rc;
}
```

For training, create a workspace with `LOSS` as the output and training
enabled. For deployment, copy `xor.safetensors` to the target, build the
same example there and run only `predict`. It loads the graph and parameters
with `mlc_native_load` and selects `Y` as the output, skipping the target,
loss and gradient storage. The application supplies the input and output
node IDs. The `train` command saves only the graph and parameters.

To continue training, use `checkpoint` for the first 200 steps and `resume`
for another 200. Both commands save the model, output node, batch binding,
AdamW moments, step count and hyperparameters. The application tracks the
data position. Pending gradients are omitted. `predict` accepts either file type.

```sh
./native-build/fit_native checkpoint step200.safetensors
./native-build/fit_native resume step200.safetensors step400.safetensors
./native-build/fit_native predict step400.safetensors
```

MLC Native uses contiguous float32 CPU tensors shaped `[batch, rows, columns]`.
An input declared with `MLC_DYNAMIC_BATCH` can change its leading dimension
via `mlc_workspace_set_batch` while retaining optimizer state. Reacquire views
and refill inputs after resizing. Parameter shapes stay fixed.

Native autodiff covers matrix multiplication and affine layers with batch
broadcasting, elementwise `ADD`, `SUB` and `MUL` with singleton-axis broadcasting,
tanh, SiLU, full-tensor `SUM` and `MEAN`, and mean squared error on equal shapes.
Use `mlc_backward_from` to supply an output gradient. The
[PyTorch importer](torch/README.md) runs a separate set of static inference operators.

### Reproduced XOR results

These are numerical checks on four samples with 200 AdamW updates on one
x86-64 host. The last column compares each original prediction with the
result of loading the same file on the other operating system.

| Training environment | Initial MSE | Final MSE | Max absolute prediction difference |
| --- | ---: | ---: | ---: |
| Windows, GCC UCRT 15.2 | 0.5 | 4.10e-11 | 2.38e-7 |
| Linux, Ubuntu under WSL, GCC 13.3 | 0.5 | 4.16e-11 | 1.19e-7 |

In a separate variable-batch test on these two x86-64 environments,
resuming a step-7 checkpoint in either direction produced the same final
file as 29 uninterrupted steps. Rounding can vary with the CPU and math
library. ARM64 has not been validated. The current backends run on CPU only.

## Choose an API

| CMake target | Purpose | API |
| --- | --- | --- |
| `mlc::mlc` | Dense and recurrent layers, reverse passes, losses, AdamW and data transforms | [Core](include/mlc.h) |
| `mlc::matrix` | Float and double matrix products, reusable packed weights and x86 runtime dispatch | [Matrix](matrix/mlc_matrix.h) |
| `mlc::torch` | Read PyTorch weights and run supported static `.pt2` graphs in C | [Graph](torch/graph.h), [weights](torch/weights.h) |
| `mlc::llm` | Run a Llama decoder with a reusable key/value cache | [Decoder](llm/llama.h), [checkpoint layout](llm/README.md) |

The experimental [`mlc::native`](mlc-native/mlc_native.h) target is built
separately in `mlc-native/` and links the installed SDK.

The core works with caller-owned buffers. Its functions allocate no heap
memory, create no threads and retain no pointers. Independent calls may
run concurrently with disjoint writable buffers. The extensions manage
their own packed weights, graphs, caches and working storage.

## Use the installed SDK in your own project

After the install above, create a directory named `demo` with these two
files. The program evaluates `2x − 1` at `x = 3` and prints `5`.

**`demo/main.c`**

```c
#include <mlc.h>
#include <stdio.h>

int main(void) {
    const float w = 2, b = -1, x = 3;
    const mlc_dense layer = {1, 1, &w, &b, MLC_LINEAR};
    float y;
    if (mlc_dense_forward(&layer, &x, &y, NULL) != MLC_OK) return 1;
    printf("%g\n", y);
    return 0;
}
```

**`demo/CMakeLists.txt`**

```cmake
cmake_minimum_required(VERSION 3.20)
project(demo LANGUAGES C)
find_package(mlc 1.2 CONFIG REQUIRED)
add_executable(demo main.c)
target_compile_features(demo PRIVATE c_std_11)
target_link_libraries(demo PRIVATE mlc::mlc)
```

```sh
cmake -S demo -B demo-build -G Ninja "-Dmlc_DIR=$PWD/sdk/lib/cmake/mlc"
cmake --build demo-build
./demo-build/demo
```

To learn the same coefficients from data, use the included
[training example](examples/fit.c). It computes the Huber loss, calls the
dense backward pass and updates the slope and intercept with AdamW.

```sh
cmake -S examples -B core-build -G Ninja -DCMAKE_BUILD_TYPE=Release "-Dmlc_DIR=$PWD/sdk/lib/cmake/mlc"
cmake --build core-build
./core-build/fit
```

## Build options

Use `-DBUILD_SHARED_LIBS=ON` in a separate build directory for a shared
library. On Windows put the installed `bin` directory on the process search
path when running a shared-library client. On Linux make the installed
library directory visible to the loader, including the dependencies of
`libmlc_torch.so` and `libmlc_llm.so`. Use distinct installation prefixes for static and shared
builds.

Standalone builds enable all three extensions. When embedding with
`add_subdirectory`, they default to off. Enable `MLC_BUILD_MATRIX` for
matrix support, `MLC_BUILD_TORCH` to include the graph and weight reader,
or `MLC_BUILD_LLM` for the decoder. Each option builds its prerequisites.
For a core-only build set all three options to `OFF`.

To build the core directly from source, compile the C files in `src/` and add
`include/` to the include search path. Link the system math library if
required. Use precise floating-point semantics with contraction disabled.
The CMake build supplies these options for MSVC, GCC and Clang.

## Import a PyTorch model

Export a model once in Python, then load the resulting file in a C
application. For an existing model use `torch.export.export` in evaluation
mode with representative inputs and save the program with
`torch.export.save`. To try the included linear example after installation,
run the following from this source directory.

```sh
python torch/examples/export.py
cmake -S torch/examples -B imported -DCMAKE_BUILD_TYPE=Release "-Dmlc_DIR=$PWD/sdk/lib/cmake/mlc"
cmake --build imported --config Release
./imported/fit_export
```

For a multi-configuration Windows build run
`.\imported\Release\fit_export.exe` instead. The Python and C programs use the same
input and report about 1.375 before an AdamW step and 1.361459 after it.
The C example runs the exported graph twice and supplies the linear
layer's reverse pass explicitly. Other models need their own derivatives
for training. The graph executor handles static float32 inference on
supported operators. A state dictionary or safetensors file supplies
weights for an application that already defines the model structure.
See the [migration guide](torch/README.md) for supported operations,
data types, shape requirements and C examples.

For image inference, export a fixed-shape model in evaluation mode.
The graph executor supports grouped and dilated 2D convolution and
pooling. Use `mlc_graph_run(graph, threads)` to set the CPU thread budget.

## Run a Llama decoder

```cmake
find_package(mlc 1.2 CONFIG REQUIRED COMPONENTS llm)
target_link_libraries(my_app PRIVATE mlc::llm)
```

Include `<mlc/llm/llama.h>`. Load a compatible state dictionary with
`mlc_weights_load`, then pass its handle and a matching `mlc_llama_config`
to `mlc_llama_create`. Close the weight handle after construction.
Pass the prompt IDs to `mlc_llama_run` with a zero prefix. For each next
ID, reuse the same instance and pass the length of the cached prefix.
Read or copy the returned logits before the next call. Free the instance
with `mlc_llama_free`. The caller handles tokenization and sampling.
The [decoder guide](llm/README.md) describes the supported attention,
rotary embeddings, tensor names and dimensions.

## Matrix products

Request the extensions explicitly in the consuming CMake project.

```cmake
find_package(mlc REQUIRED COMPONENTS torch matrix)
target_link_libraries(my_app PRIVATE mlc::torch mlc::matrix)
```

This example multiplies a 2 × 3 matrix by a 3 × 2 matrix. The output is
`[58, 64, 139, 154]` in row-major order.

```c
#include <mlc_matrix.h>
#include <stdio.h>

int main(void) {
    const float a[] = {1, 2, 3, 4, 5, 6};
    const float b[] = {7, 8, 9, 10, 11, 12};
    float c[4];
    int rc = mlc_matmul_f32(2, 2, 3, a, b, c, 0, 1);
    if (rc) return rc;
    printf("%s %g %g %g %g\n", mlc_matrix_isa(), c[0], c[1], c[2], c[3]);
    return 0;
}
```

The final argument selects one thread here. Use zero for automatic
parallelism or a positive number to bound it. For a fixed right operand,
reuse an immutable `mlc_pack_f32` result with `mlc_apply_f32` and release
it with `mlc_pack_free`. The double-precision functions use the `_f64`
suffix. Matrix products can round differently across instruction sets.

At runtime `mlc_matrix_isa()` reports `avx2+fma`, `sse2` or `scalar`.
The x86 build keeps the AVX2/FMA kernels in separate translation units
and selects them when the CPU and operating system support them. Use
`-DMLC_MATRIX_AVX2=OFF` to keep SSE2 without AVX2, `-DMLC_SIMD=OFF` to
disable explicit SIMD throughout the library, or `-DMLC_MATRIX_THREADS=OFF`
for single-thread matrix products, graph execution and decoding.

## Using the core API

Include `<mlc.h>`. A function returns `MLC_OK` on success unless otherwise
specified. `mlc_version()` returns a borrowed version string and
`mlc_abi_version()` returns the ABI major. The core retains ABI 1.
The header also provides compile-time version macros and C++ linkage guards.

### Storage and errors

Use contiguous arrays of floats and row-major matrices. All lengths count
elements except byte parameters in `mlc_tensor_gather`. The caller provides
valid, naturally aligned arrays with the documented extents. Extra SIMD
alignment and tail padding are unnecessary. Every writable region must be
disjoint from every other region unless the function permits in-place use.

| Result | Meaning |
| --- | --- |
| `MLC_INVALID` | Missing required buffer, conflicting spans or invalid parameters |
| `MLC_OVERFLOW` | A size or address range is not representable |
| `MLC_SHORT` | The supplied storage or trace capacity is too small |
| `MLC_NUMERIC` | The loss, normalization or optimizer detected an invalid numerical value |

The layer primitives perform ordinary floating-point arithmetic and can
propagate nonfinite values. Use finite input features and model parameters.
The optimizer validates all proposed changes before updating its arrays.
An optimizer call commits one parameter group. Applications that need a
transaction spanning multiple groups manage that transaction externally.

### Dense layers

An `mlc_dense` describes an `outputs × inputs` weight matrix and an
optional bias vector of length `outputs`. `mlc_dense_forward` maps one input
vector to one output vector. Supply a slope array of length `outputs` for
training or pass `NULL` to skip it.

* `MLC_LINEAR` applies the affine map. `MLC_SILU` applies
  `y = z * sigmoid(z)` with derivative `s * (1 + z * (1 - s))` for
  `s = sigmoid(z)`.
* `MLC_SILU_ALT` computes the equivalent derivative `s + y * (1 - s)`
  with different rounding.
* Combine an activation with `MLC_BIAS_LAST` to add the bias after the
  dot product. The default initializes the accumulator with the bias.

`mlc_dense_backward` accepts the upstream gradient and the stored slopes.
A null slope means the upstream gradient already includes the activation
derivative. The function **adds** to each non-null input, weight or bias
gradient. Zero the selected arrays once per batch. The input vector is
needed only for a weight gradient.

### Recurrent sequences

`mlc_gru` uses three stacked gates in reset, update and candidate order.
For input width K and state width H, supply `wi[3H,K]`, `wh[3H,H]` and
two bias vectors of length 3H. The candidate uses
`tanh(input_affine + reset * recurrent_affine)`, including the recurrent
bias inside the reset multiplier.

1. Call `mlc_gru_trace_size(steps, H, &count)` to get the required number
   of floats. Reuse a trace of that capacity across calls.
2. Pass `x[steps,K]` to `mlc_gru_forward`. A null initial state selects
   zeros. The final state starts at `trace + count - H`, including when
   the sequence is empty.
3. For training, supply the final-state gradient in a separate H-element
   array `dh`. `mlc_gru_backward` consumes the trace and replaces `dh` with
   the initial-state gradient. It adds to all four parameter gradients
   and optionally to `dx[steps,K]`. Copy the final state first if needed
   after the backward call.

### Losses and optimization

`mlc_huber` returns the sum of unit-threshold Huber losses and divides the
gradient by the supplied positive divisor. Nonfinite targets contribute
zero. The gradient may overwrite the prediction array exactly.
`mlc_angle_loss` computes a weighted circular loss from a two-component
direction vector in sine, cosine order and a target in radians. A zero
vector is undefined and returns `MLC_NUMERIC`. The default uses half the
squared distance between two double-precision unit vectors. Use
`mlc_angle_loss_f32` to match an existing single-precision training
trajectory. In that mode `1 - cosf(error)` can round to zero at small
angles and a squared norm that underflows or overflows is a numeric error.

`mlc_adamw` takes a one-based step number and a multiplicative gradient
scale. Initialize both moment arrays to zero for a fresh optimizer.
Pass a zero-initialized maximum second moment for AMSGrad or `NULL` for
AdamW. The gradient is read-only. Use one call for a contiguous group
whose parameters share an update count and hyperparameters.

The default uses float arithmetic. `MLC_ADAMW_MIXED` uses double arithmetic
with float moment storage. `MLC_ADAMW_LERP` updates the first moment with
`m += (g - m) * (1 - beta1)`. Choose one rounding mode. Combine it with
`MLC_ADAMW_COMPLEMENTS` to pass the new-sample coefficients directly.
For example, `.1, .001` given this way preserve the exact double constants
when computing new moments, which can affect the training trajectory.
The usual retention coefficients have range [0, 1). Their complements
have range (0, 1]. The latter use `log1p` and `expm1` for bias correction.
If a nonzero moment rounds to zero and loses a weight update, the call
returns `MLC_NUMERIC` with every array unchanged. Correct the scale or
configuration and retry the same step. A zero gradient and underflow
that leaves the stored weight unchanged are both permitted.

### Data transforms

`mlc_normalize` replaces each element with `(x - mean) / scale`.
`mlc_tensor_gather` copies a rank-N view into a dense row-major destination.
Pass element strides and a byte offset. A null destination validates the
layout and returns the required byte count without reading the source.
Success returns `MLC_DENSE` (0) or `MLC_STRIDED` (1). Rank zero denotes a
scalar. Any zero dimension yields an empty result.

## CPU benchmark

```sh
cmake -S . -B simd -DCMAKE_BUILD_TYPE=Release -DMLC_BUILD_BENCHMARK=ON
cmake --build simd --config Release
cmake -S . -B scalar -DCMAKE_BUILD_TYPE=Release -DMLC_BUILD_BENCHMARK=ON -DMLC_SIMD=OFF
cmake --build scalar --config Release
```

Run `mlc_bench` from each build directory, or its `Release` subdirectory
with multi-configuration generators. The benchmark uses deterministic
synthetic data, one warm-up block and 21 timed blocks per case. Each
reported time is per prediction or complete training update. Percentiles
describe the block averages measured by the C runtime clock. Compare the
checksums on the same toolchain before interpreting timings.

Dense cases use 24 or 32 inputs, 32 SiLU outputs and batches of 16 for
training. GRU cases use 14 or 70 inputs, 8 state values and 16 time steps.
Training includes Huber loss, backward propagation and AdamW.

This benchmark covers the core dense and GRU functions. The default core
uses SSE2 on compilation targets that guarantee it, including ordinary
x86-64. Other targets use the portable C path. Compiler auto-vectorization
may apply in either build.
The vector kernels parallelize independent rows and time-step projections,
preserving the addition order within each dot product. Different system
math libraries can round transcendental functions differently.
