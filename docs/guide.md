# Build and use MLC

Run all commands from the repository root. The [MIT License](../LICENSE)
covers the SDK and the experimental MLC Native engine. Supply your own
weights for pretrained models.

## Train and reload a model

Use CMake 3.20+ and a C11 compiler. Commands below assume a single-configuration
generator, with Ninja used for the smaller client examples. For Visual Studio,
run the executable in the `Release` subdirectory of each target directory.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
cmake --install build --config Release --prefix "$PWD/sdk"
./build/mlc-native/fit_native train xor.safetensors
./build/mlc-native/fit_native predict xor.safetensors
```

The [example](../mlc-native/fit_native.c) fits the four XOR inputs, in order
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
for another 200. Both commands save the model, output node, dimension bindings,
AdamW moments, step count, hyperparameters, precision, execution mode,
random seed and next sampling frame.
The application tracks the data position. Pending gradients are omitted. `predict` accepts either file type.

```sh
./build/mlc-native/fit_native checkpoint step200.safetensors
./build/mlc-native/fit_native resume step200.safetensors step400.safetensors
./build/mlc-native/fit_native predict step400.safetensors
```

## Native tensors and operators

Use [`mlc_native.h`](../mlc-native/mlc_native.h) for the node definitions.
The compact form `{MLC_INPUT, batch, rows, columns}` describes a dense
float32 input. Native views use at least three axes, padding lower ranks
on the left with ones. Read `mlc_view.rank`, `dims` and `strides` for the
full shape and strides in elements. For higher ranks the older `shape[0]`
folds all dimensions before the last two into a single extent.

For richer shapes pass an `mlc_attr` per node to `mlc_native_create_ex` or
`mlc_native_extend_ex`. Each attribute contains a count and a pointer to
`size_t` values. The model copies them. Read the array with `mlc_native_attrs`.
For example, a four-axis input with dynamic batch and height can use

```c
const mlc_node input = {MLC_INPUT, 0, 0, 1};
const size_t spec[] = {2, 3, 32, 32,  1, 0, 2, 0};
const mlc_attr attr = {8, spec};
```

The first half gives NCHW defaults. The second assigns symbol IDs 1 and 2
to batch and height. A zero ID keeps that extent fixed. Bind `{4, 48}` to
get `[4, 3, 48, 32]`. Use `mlc_native_symbol_count`, `mlc_workspace_create_dims`
and `mlc_workspace_set_dims` with one positive extent per symbol, in ID
order. `mlc_workspace_dims` returns the current bindings. In the compact
form, `{MLC_INPUT, MLC_DYNAMIC_BATCH, 1, features}` uses slot 1 for batch.
Change it with `mlc_workspace_set_batch`. Resizing retains optimizer state
and precision. Reacquire views and refill inputs after a successful resize.
Parameter and constant shapes stay fixed. Native execution requires nonempty
tensors. Zero extents in input declarations describe unresolved dimensions.
For imported models, [exported bounds and shape expressions](pytorch.md#dynamic-input-shapes)
are retained when supported.

Native reverse mode supports batched matrix products, affine layers,
broadcast arithmetic, activations, axis and full reductions, softmax,
layer normalization, layout changes and spatial layers. Use `mlc_backward_from`
for a supplied output gradient. The [PyTorch guide](pytorch.md#training-an-export)
explains how to convert a compatible export.

For images use CHW or NCHW. `MLC_CONV2D` takes OIHW weights with input
channels per group. Add a broadcast bias with `MLC_ADD`. The attributes
for convolution and max or average pooling are kernel, stride, padding
and dilation (height then width in each pair), followed by groups,
ceil mode, include-pad and divisor override. A 3×3 convolution with
stride 1, padding 1 and one group uses `{3,3, 1,1, 1,1, 1,1, 1,0,0,0}`.
Adaptive average pooling takes just the output height and width.

`mlc_workspace_set_precision` rounds matrix activations and weights through
F16 or BF16. CPU and OpenCL multiply and accumulate in float32. NPU
products run in FP16. Floating parameters and AdamW state stay float32.
Run another forward pass after changing precision.

See [XOR results and checkpoint comparisons](benchmarks.md) for the numerical checks.

## Training and evaluation

The `training` argument of `mlc_workspace_create` allocates gradients and
optimizer state. Execution mode independently controls BatchNorm and
Dropout. Inspect it with `mlc_workspace_mode` and change it with
`mlc_workspace_set_mode` before forward.

| Mode | Behavior |
| --- | --- |
| `MLC_AS_EXPORTED` | Default with gradients. Use the graph's per-node training settings for BatchNorm and Dropout. Attention uses its configured dropout probability. |
| `MLC_EVAL` | Default without gradients. Use tracked running statistics and disable Dropout, including attention dropout. |
| `MLC_TRAIN` | Use batch statistics and enable configured Dropout. A forward-only workspace can update running state in this mode. |

Without tracked statistics, normalization always uses the batch. Computing
batch statistics requires more than one sample per channel. The forward
pass normalizes with the population variance and updates the running
variance with the sample estimate. `mlc_native_batch_count` returns the
exact counter when present.

Running buffers belong to the model. Serialize updates with all other
access to that model. If a buffer also feeds another computation, its
workspace view keeps the value from forward entry through backward.
Read committed state with `mlc_native_tensor`. Only a successful forward
commits running updates, in active plan order.

`mlc_workspace_set_seed` resets the sampling frame. A successful forward
that samples randomness advances it once. Changing mode or reseeding
invalidates the previous pass. `mlc_workspace_random` reports the seed and
next frame. An MLC checkpoint restores both for continuation. A plain model
stores running statistics and counters but omits optimizer and workspace
state. MLC's masks need not match PyTorch's random generator.

## Tokens and attention

- For `MLC_INDEX_INPUT` and `MLC_INDEX_CONSTANT`, use `view->indices`
  (signed 64-bit integers). Both `data` and `grad` are null for these
  views. Use `data` for floats and for boolean masks encoded as 0 or 1.
- `MLC_EMBEDDING` looks up rows from `[1, vocabulary, width]`. Supply the
  logical index rank before padding. Its optional attributes are the
  padding index plus one (zero for none) and the gradient frequency flag.
  `MLC_GATHER` selects elements along one axis. Repeated selections add
  their contributions during backward. Out-of-range indices fail the pass.
- `MLC_ATTENTION` computes scaled dot-product attention on CPU. Query and
  key widths must agree. Key and value sequence lengths must agree.
  With grouped-query attention, key and value head counts match and
  divide the query head count. A boolean mask keeps ones and excludes
  zeros. A floating mask adds to the scores. The node supports causal
  attention and an explicit scale. See [node attributes](../mlc-native/mlc_native.h)
  for the mask ID and dropout fields. Device selection can accelerate
  separate projection layers. The attention computation stays on CPU.

### Calling the CPU attention kernel directly

Link `mlc::torch` and include [`<mlc/torch/attention.h>`](../torch/attention.h).
Unlike the graph APIs, this interface uses caller-owned buffers.

1. Fill an `mlc_attention` descriptor with dense row-major float views.
   Q, K and V end in `[L,D]`, `[S,D]` and `[S,W]` respectively. Set
   `y.rank` to the largest of their ranks. Leading axes broadcast, subject
   to the grouped-query rules above. A mask broadcasts to the score shape
   `[...,L,S]`. Set its rank to zero to omit it.
2. Call `mlc_attention_shape(&a, dims, &count)` with room for `a.y.rank`
   extents. Check both the return code and `count`. Success with a count
   of zero is shape inference only. Bind concrete, compatible extents and
   call shape again. Repeat whenever the shapes or causal setting change.
   Set `a.y.dims` to the returned dimensions and allocate the matching
   output. Allocate separate scratch space for `count` **floats**, not bytes.
3. Call `mlc_attention_run(&a, scratch, 0, threads)` for forward. This
   function returns no status. Pass the same bound dimensions used by
   shape. If both Q and K have zero contraction width, supply valid float
   placeholder pointers for their data even though there are no elements.
   This low-level case does not relax the native graph's nonempty rule.
4. For backward, supply `a.y.grad` and use reverse flag 1. Preserve the
   forward inputs, mask, dimensions, scale, flags, dropout probability
   and random key. The kernel reconstructs the same dropout decisions.
   It **adds** to each non-null input gradient. Zero those buffers first
   for a fresh derivative. Shared inputs may use the same gradient buffer.
   Keep gradient destinations separate from the inputs, output, `y.grad`
   and scratch. An additive mask receives gradients summed over broadcast
   axes. Boolean masks have no gradient.

Each `mlc_attention_run` call copies the descriptor on entry. That copy
keeps the settings stable for one call and still points to the caller's
arrays. If a gradient write changes a field in the original descriptor,
restore that field before reusing the descriptor.

## Optional devices

The default build needs neither accelerator SDK. To enable a backend, pick
one of the configuration commands below. The OpenCL build needs OpenCL 1.2
headers, a loader and a GPU driver. The Intel NPU build uses the OpenVINO
C runtime. Replace the sample SDK path with the directory containing
`OpenVINOConfig.cmake`. Make the runtime libraries, IR frontend and Intel
NPU plugin available at runtime, along with the device driver.

```sh
cmake -S . -B gpu -DCMAKE_BUILD_TYPE=Release -DMLC_ENABLE_OPENCL=ON
cmake --build gpu --config Release
```

```sh
cmake -S . -B npu -DCMAKE_BUILD_TYPE=Release -DMLC_ENABLE_NPU=ON "-DOpenVINO_DIR=/path/to/openvino/cmake"
cmake --build npu --config Release
```

Both flags can be enabled in a single build. Static SDK consumers need
the corresponding development packages when configuring their projects.
Use matching installed headers and libraries.

The bundled `fit_native` example still uses the CPU. In a native application,
call `mlc_device_count(backend)` and inspect each zero-based index with
`mlc_device_query(backend, index, &info)`. Select a device after creating
the workspace and before running the forward pass.

```c
#include <mlc_native.h>

int forward_on(mlc_workspace *work, unsigned backend, size_t index,
               mlc_device_stats *stats) {
    int rc = mlc_workspace_set_device(work, backend, index);
    if (!rc) rc = mlc_forward(work, 1);
    if (!rc) rc = mlc_workspace_device(work, NULL, stats);
    return rc;
}
```

Use `MLC_OPENCL` for a GPU, `MLC_NPU` for an Intel NPU or `MLC_CPU` at
index zero for the default. Inspect `mlc_workspace_device_error(work)`
for device diagnostics. The workspace owns this string. Check the return
code even when there is no message.

- The selected accelerator handles `MLC_MATMUL`, `MLC_LINEAR_OP` and
  `MLC_AFFINE` products and their gradient products. Convolution, pooling,
  the remaining native operators and AdamW run on CPU. The separate
  `mlc_graph_run` executor and Llama decoder remain CPU implementations.
- `mlc_workspace_device` reports the selected device and cumulative
  accelerator counters. `forward` and `backward` count completed product
  nodes. `kernels` counts submissions. The remaining counters report bytes
  uploaded and downloaded. Public views still point to host memory.
- Switching devices resets the counters and invalidates the current pass.
  Inputs, shape bindings and optimizer state survive. If selection fails,
  the previous device remains available. Checkpoint loading starts on CPU.
  Select the device again before resuming on an accelerator.
- The NPU uses FP16 internally even with the default F32 workspace setting.
  Host bias and gradient accumulation use float32. New shapes can require
  recompilation. Measure [first-call and warm costs](benchmarks.md#native-matrix-products)
  separately before choosing a backend.

## Choose an API

| CMake target | Purpose | API |
| --- | --- | --- |
| `mlc::native` | Build, differentiate, train and save graphs | [Native](../mlc-native/mlc_native.h) |
| `mlc::mlc` | Dense and recurrent layers, reverse passes, losses, AdamW and data transforms | [Core](../include/mlc.h) |
| `mlc::matrix` | Float and double matrix products, reusable packed weights and x86 runtime dispatch | [Matrix](../matrix/mlc_matrix.h) |
| `mlc::torch` | Read PyTorch weights and run supported `.pt2` graphs in C | [Graph](../torch/graph.h), [weights](../torch/weights.h) |
| `mlc::llm` | Run a Llama decoder with a reusable key/value cache | [Decoder](../llm/llama.h), [checkpoint layout](llama.md) |

Use the [standalone source build](#build-options) if you only need the native example.

The core works with caller-owned buffers. Its functions allocate no heap
memory, create no threads and retain no pointers. Independent calls may
run concurrently with disjoint writable buffers. The extensions manage
their own packed weights, graphs, caches and working storage.

## Use the installed SDK in your own project

The installed SDK includes the MIT license at `share/licenses/mlc/LICENSE`
with the default installation layout. After installation, create a
directory named `demo` with these two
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
cmake -S demo -B demo-build -G Ninja "-DCMAKE_PREFIX_PATH=$PWD/sdk"
cmake --build demo-build
./demo-build/demo
```

To learn the same coefficients from data, use the included
[training example](../examples/fit.c). It computes the Huber loss, calls the
dense backward pass and updates the slope and intercept with AdamW.

```sh
cmake -S examples -B core-build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$PWD/sdk"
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

The root build enables all four extensions by default. Embedded builds
using `add_subdirectory` default to the core. Enable `MLC_BUILD_MATRIX`
for matrix support, `MLC_BUILD_TORCH` for graph and weight readers,
`MLC_BUILD_NATIVE` for training graphs or `MLC_BUILD_LLM` for the decoder.
Each option builds its prerequisites. Turn all four off for a core-only build.

For the standalone source build, configure the native directory directly.
It uses the repository sources by default. To link against an existing SDK
instead, pass `"-Dmlc_DIR=$PWD/sdk/lib/cmake/mlc"` at configuration time,
adjusting `lib` to match your installation.

```sh
cmake -S mlc-native -B native-build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build native-build
./native-build/fit_native train xor.safetensors
```

To build the core directly from source, compile the C files in `src/` and add
`include/` to the include search path. Link the system math library if
required. Use precise floating-point semantics with contraction disabled.
The CMake build supplies these options for MSVC, GCC and Clang.

See the [PyTorch guide](pytorch.md) for export, static inference and the
linear training example. The [Llama guide](llama.md) covers checkpoint
layout and token generation.

## Matrix products

Request the matrix extension explicitly in the consuming CMake project.

```cmake
find_package(mlc REQUIRED COMPONENTS matrix)
target_link_libraries(my_app PRIVATE mlc::matrix)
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

At runtime `mlc_matrix_isa()` reports `avx2+fma`, `sse2`, `neon` or `scalar`.
ARM64 builds include NEON matrix kernels when SIMD is enabled.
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
