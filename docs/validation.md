# Safety and correctness

MLC exposes C pointers, so the application and library share responsibility
for valid storage. The checks below describe specific API behavior. They
do not certify arbitrary model files or establish full branch coverage.

## Model files and buffers

- Use known model sources. The [weight reader](pytorch.md#load-only-the-weights)
  handles supported stored ZIP state dictionaries, `.pt2` archives and
  safetensors. It interprets tensor records without invoking Python globals.
  It does not verify the publisher or the provenance of a file.
- `mlc_weights_load` makes a private snapshot. `mlc_weights_open` borrows
  immutable bytes. `mlc_weights_map` can retain a read-only file mapping.
  Keep borrowed memory alive and mapped files unchanged in content and
  length until `mlc_weights_close`. Closing invalidates borrowed weight views.
- The reader checks declared storage ranges. `mlc_weight_copy` takes output
  capacity in **bytes**, while `mlc_weight_f32` takes it in **floats**.
  Supply the real capacity. The API cannot determine how much storage a
  raw pointer actually addresses. For graph inputs, compare the expected
  dimensions and element count before copying.
- Native model loading checks graph records and the shapes and types of
  stored parameters. Checkpoint loading also checks optimizer metadata and
  moment dimensions. A failed `mlc_checkpoint_load` leaves both output
  handles null. Saving writes and closes a temporary file before replacing
  the destination. A successful load alone says nothing about model quality.

## Tensor views and ABI

Use getters for individual `mlc_tensor` and `mlc_view` objects. The library
owns their storage. Do not step through returned pointers as an array or
allocate views using the size of an older struct. For integer IDs, fill
`indices` with signed 64-bit values. Use `data` for floating inputs and
boolean masks. A discrete input has no floating data buffer.

An x86-64 Windows check linked older floating-point clients against the
new static library and exercised the old field prefixes. The added fields
increase struct sizes. Use matching headers and binaries and rebuild for
the new APIs. The check did not establish compatibility across arbitrary
compilers, shared libraries or arrays of old structs.

## Training lifetime and errors

1. Keep the model alive until all its workspaces are freed. Use one
   workspace per execution stream. Read-only inference can share a model.
   Parameter changes and [BatchNorm running updates](guide.md#training-and-evaluation)
   require exclusive model access, including training-mode forward passes
   in workspaces without gradients.
2. A workspace contains only nodes needed by its selected output.
   `mlc_workspace_tensor` can return `NULL` for an inactive ID. After a
   successful resize, fetch new views and refill inputs. A failed resize
   leaves the old workspace usable. [Exported dimension bounds](pytorch.md#dynamic-input-shapes)
   are checked when specializing a PyTorch plan. Native rebinding checks
   imported bounds and evaluates supported derived shape expressions.
3. Run forward before backward and keep inputs, parameters and intermediate
   values unchanged in between. A non-null seed for `mlc_backward_from`
   needs one float per output element. With a null seed and count zero,
   the objective is the sum of the output elements.
4. Check each call before proceeding. Discard partial results after a failed
   forward. Resolve the error and rerun forward. If `mlc_step`
   rejects an update, the parameters, moments and step count are preserved.
   Once an update succeeds, save a checkpoint to resume from that step.
   Track the data position separately.

## Branch evidence

Each row counts branch edges in a specific instrumented build. Observed
edges ran at least once. The resolved fraction adds only edges independently
shown to be unreachable in that build. Unknown edges stay in the denominator.
The builds have independent scopes that can overlap. Do not sum their counts.

| Build and production scope | Observed | Proven unreachable | Unknown | Resolved / total |
| --- | ---: | ---: | ---: | ---: |
| Linux x86-64, GCC 13.3 · core, matrix, Llama and weight readers | 3,059 (99.13%) | 11 | 16 | 3,070 / 3,086 (99.48%) |
| Linux x86-64, GCC 13.3 · CPU training and inference graphs | 4,685 (98.30%) | 70 | 11 | 4,755 / 4,766 (99.77%) |
| Windows x64, GCC 15.2 · native workspace and accelerator host code | 1,031 (98.94%) | 10 | 1 | 1,041 / 1,042 (99.90%) |

**Core and supporting libraries.** Checks included direct internal calls, controlled resource
conditions and emulated CPU features. Nine unreachable edges arise in GRU
helpers with checked bias pointers and fixed call arguments. Two more
would require byte swapping a single-byte integer.
Open cases include extreme sizes, conversion of previously checked weights,
empty spans, CPU feature selection and matrix packing. This scope excludes
example code, graph execution and accelerators.

**CPU graph library.** The review combined 31 groups of runs and counted
each compiled edge once. It covered native training, graph import and
execution, attention, image operators and their inline helpers. The
`fit_native` example is excluded. Cases included malformed serialized
inputs and controlled resource failures.

The proofs assume valid, live C storage, library-owned metadata and the
64-bit Linux build's pointer and address-space limits. Reviewers checked
how source invariants map to compiled branches and verified selected
arithmetic and floating-point conditions. The 11 open edges include
decoding and shape checks, backward error handling, CPU dispatch, dropout
and image processing. This review does not establish correctness of the
entire program.

**Windows accelerator host.** The Windows row covers `native.c`, `device.c`, both compiled copies of
`device.h`, `opencl.c` and `npu.c`. Component calls exercised 906 edges.
Controlled resource failures and alternative driver responses added 125.
GPU kernels, vendor drivers, example programs and MSVC binaries are outside
that count.

The host proofs assume live storage, read-only metadata, exclusive workspace
access and calls through the linked dispatch. Two size checks rely on the
[Windows x64 user address-space limit](https://learn.microsoft.com/en-us/windows/win32/memory/memory-limits-for-windows-releases)
of at most 2⁴⁷ bytes per process. Integer width alone cannot establish that
bound. One edge remains unresolved because the review could neither exercise
nor rule out a negative `snprintf` return while building an NPU plan.

## Checks you can run

Start with the [default build and XOR example](../README.md#try-it).
Check the four predictions after saving and reloading. The [three-node C
example](../README.md#how-a-graph-works) also checks a shared input. At
`x = 3`, `x + x²` is 12 and its derivative `1 + 2x` is 7.

```sh
./build/mlc-native/fit_native checkpoint step200.safetensors
./build/mlc-native/fit_native resume step200.safetensors step400.safetensors
./build/mlc-native/fit_native predict step400.safetensors
```

On Windows x86-64 with GCC 15.2 and a Release build, the second command
started with MSE `4.10e-11` and ended at `7.11e-15`. The reloaded predictions
were close to 0, 1, 1, 0. Rounding can vary with the compiler, math library
and instruction set. See [cross-system checks](benchmarks.md#reproduced-xor-results)
for Windows and Linux under WSL on the same machine.

For your own model, compare an uninterrupted run with a run restarted
from a checkpoint. Give both the same next batch, optimizer configuration,
output gradient and device. Check parameters, optimizer moments and step
count. Compare outputs and gradients separately. Relative L2 here means
the L2 norm of the difference divided by the reference L2 norm. For an
all-zero reference, report absolute differences instead.

## SqueezeNet 1.1

The CPU comparison used PyTorch 2.13.0 in evaluation mode and
a C build with GCC 13.3, `-O3` and floating-point contraction disabled on
x86-64 Ubuntu under WSL2. The reference and native passes used one thread.
The standalone graph executor had a two-thread budget. The input was a random float32 image tensor of
shape `[1, 3, 224, 224]`. The reference used a random gradient vector for the
1,000 outputs. The C run used the same input and gradient vector, with
`mlc_backward_from` for the imported native graph.

| Compared with PyTorch | Maximum absolute difference | Relative L2 difference |
| --- | ---: | ---: |
| Graph executor output | 8.58307e-6 | 2.95724e-7 |
| Native output | 8.58307e-6 | 2.95724e-7 |
| Native input gradient | 2.69026e-3 | 1.06512e-3 |

One ReLU input was approximately `+7.15e-7` in PyTorch and `−9.97e-6` in C.
This changed which gradient passed through the ReLU. The table reports
the original results with each implementation's own activation decisions.
Close predictions alone cannot establish gradient agreement.

For both SqueezeNet and a separate graph with variable batch and sequence
length, the test saved after one AdamW update, loaded that checkpoint and
ran the next update on both branches. The resulting checkpoint files
matched byte for byte within each run. This checks restart consistency
for those cases. It does not imply identical training across devices.

## Moving a Transformer checkpoint

A Windows x86-64 test imported a small Transformer with embedding, a
boolean attention mask, residual connections, layer normalization and
output projection. It added BatchNorm, Dropout and gather, then saved an
AdamW checkpoint after each step. Each step loaded **two copies of the
same starting state**. One ran on CPU with a thread budget of one. The
other used the device below and produced the next checkpoint.

Only four projection products and their backward products moved to the
accelerator. Attention, lookup, normalization, Dropout, gather and AdamW
stayed on CPU. The table reports maximum absolute differences in the
output and across all 11 parameter gradients, plus the relative L2
difference over the concatenated parameter gradients.

| Step | Projection device | Batch × length | Output max | Gradient max | Gradient relative L2 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | RTX 5060 Laptop GPU | 2 × 4 | 4.77e-7 | 2.24e-7 | 2.06e-7 |
| 2 | Intel AI Boost NPU | 3 × 6 | 9.97e-4 | 1.35e-3 | 6.20e-4 |
| 3 | Intel integrated GPU | 4 × 3 | 3.58e-7 | 2.09e-7 | 1.86e-7 |
| 4 | CPU | 2 × 4 | 0 | 0 | 0 |

The last row compares two CPU runs of the step-three checkpoint. This
experiment measures each device change locally. It does not measure drift
against four uninterrupted CPU steps. The GCC and MSVC runs produced
byte-identical final checkpoint files on this host.

Before each accelerator update, an invalid final gather index caused a
forward failure after all four projections. The BatchNorm counter and
sampling frame stayed unchanged. Backward failed until a corrected forward
succeeded. The test then checked the new frame and count after retrying.

A separate single-thread CPU comparison with PyTorch 2.13 tested the
Transformer before adding those three layers. Across the first three input
shapes above, maximum absolute differences were `2.99e-7` for outputs and
`1.44e-6` for parameter gradients. A checkpoint restored after step two
produced the same final file as continuous training. In a separate grouped
attention test, the reference generated MLC's dropout mask independently
and evaluated it with PyTorch operators. This checks the math with matching
masks, without assuming identical random generators.

## Device comparisons

The following [accelerator checks](benchmarks.md#native-matrix-products)
used Windows x86-64 and GCC 15.2. They compare individual native graph
operations and gradients against CPU results. The model fixtures and
hardware comparison programs used for these measurements are separate
from the distributed examples.

- **OpenCL.** On an RTX 5060 Laptop GPU and Intel Graphics, a graph with
  shared weights combined affine, linear and matmul nodes with tanh and
  a residual connection. The check varied batch size from 2 to 4 and
  back to 2, edited weights and reloaded a checkpoint. Across F32, F16 and
  BF16 operand settings, the largest absolute difference in checked values
  and gradients was `3.28e-7` against the matching CPU mode.
- **Intel NPU.** Six product cases used Intel AI Boost with the OpenVINO
  C runtime. They included broadcast weights and a shared operand.
  Across outputs and gradients, the largest absolute difference was
  `3.73e-4` and the largest relative L2 difference was `3.64e-4` against
  the F32 CPU path. A separate four-dimensional broadcast check across
  all three operand settings reached a relative L2 difference of `3.85e-4`.
  NPU matrix products use FP16 internally. A CPU-only build resumed a
  checkpoint from 200 XOR updates with NPU products and host AdamW.

To compare another device, use the same weights and inputs in separate
workspaces, perform forward and seeded backward before any optimizer
update, and check the [device counters](guide.md#optional-devices).
Record the device, precision, shapes and thread count along with the
errors. These observed differences are specific to the tested inputs.
