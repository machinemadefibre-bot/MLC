# Numerical checks and benchmarks

## Reproduced XOR results

[Build and run the example](guide.md#train-and-reload-a-model) from the repository root.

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
library. These results cover x86-64 CPUs only.

## Stories15M on CPU

The Stories15M and SqueezeNet timings below predate a change to how the
low-level attention kernel copies its arguments. The compiled Llama and
matrix code was unchanged, and the 66-node SqueezeNet graph contained no
attention operation. These timings come from the earlier binaries.

These warm requests ran on Windows 11 x64 with a Core Ultra 7 356H.
MLC used a GCC 15.2 Release shared library. llama.cpp b11552 used its
Alder Lake CPU backend with GPU offload disabled. Both used the same
float32 Stories15M weights, a float32 KV cache, a 256-token context and
batch size one. Single-thread runs were pinned to one logical CPU.
Eight-thread runs could use all 16 logical CPUs.

Each request reset the prefix, processed token IDs from the same story
and greedily generated 33 IDs. Timing included the Python wrappers and
argmax, excluding initialization, tokenization and text decoding. After
warm-up, the programs took turns over nine rounds. Each cell summarizes
27 complete requests in milliseconds, **median / P95**.

| Threads | Input IDs | MLC | llama.cpp, Flash Attention off | llama.cpp, automatic |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 91.440 / 102.675 | 130.004 / 143.767 | 140.330 / 170.735 |
| 1 | 32 | 94.850 / 118.438 | 137.255 / 158.533 | 145.527 / 158.610 |
| 1 | 96 | 107.069 / 123.738 | 148.354 / 158.843 | 154.433 / 177.346 |
| 8 | 8 | 36.670 / 44.127 | 57.252 / 87.534 | 55.555 / 75.241 |
| 8 | 32 | 37.174 / 46.242 | 57.043 / 69.697 | 55.573 / 72.911 |
| 8 | 96 | 42.171 / 49.960 | 58.783 / 75.046 | 58.240 / 66.391 |

All three configurations generated identical IDs. Separate checks compared
all 32,000 logits at each step against MLC with the same thread budget.
With Flash Attention disabled, the maximum absolute difference was
`2.52724e-5` and every logit met `abs(diff) <= 2e-4 + 2e-5 × abs(MLC logit)`.
Automatic mode enabled Flash Attention and exceeded that tolerance, with
a maximum absolute difference of `0.020974`.

Across these six cases, MLC's full-request median was 27.8–35.9% lower
and P95 was 22.1–49.6% lower than llama.cpp with Flash Attention off.
For a 96-token prompt, automatic Flash Attention returned the **first**
token sooner. MLC took 16.694 vs 15.454 ms on one thread and 5.639 vs
4.946 ms on eight threads at the median.

## SqueezeNet CPU inference

On the same host, a separate comparison ran the MLC graph executor,
OpenCV DNN 4.13.0 and PyTorch 2.13.0 CPU eager with the same SqueezeNet 1.1
weights. Each
engine processed an image, its horizontal flip and a brightness variant. Against single-thread
PyTorch, MLC's maximum absolute score difference was `1.907e-5` across
1,000 outputs per image. All 54 vectors met the per-element absolute and
relative tolerances of `1e-4` and matched the top five classes in order. The
[gradient comparison](validation.md#squeezenet-11) used a different input.

Times below are **median / P95** in milliseconds over 180 warm calls per
cell. Each of three fresh processes per configuration ran eight warm-ups
and 60 timed calls. Inference starts with a contiguous `[1,3,224,224]`
float32 tensor and includes the Python call and returning the scores.
MLC copied the input and output, OpenCV used `setInput` and `forward`,
and PyTorch shared NumPy storage with gradients disabled. The last column
starts with a decoded BGR frame and includes resizing, cropping, conversion
to RGB, normalization and layout conversion. Both exclude disk I/O and
JPEG decoding.

| Threads | Engine | Inference | With preprocessing |
| ---: | --- | ---: | ---: |
| 1 | MLC | 8.252 / 11.642 | 8.911 / 13.843 |
| 1 | OpenCV DNN | 9.819 / 11.131 | 10.734 / 14.140 |
| 1 | PyTorch eager | 24.430 / 29.079 | 25.489 / 33.941 |
| 8 | MLC | 2.634 / 5.629 | 3.595 / 5.655 |
| 8 | OpenCV DNN | 4.439 / 5.630 | 5.313 / 6.223 |
| 8 | PyTorch eager | 8.950 / 11.341 | 9.567 / 13.461 |

Compared with OpenCV, MLC's inference median was 16.0% lower on one
thread and 40.7% lower on eight. Single-thread P95 was 4.6% higher and
eight-thread P95 differed by just 0.001 ms. MLC's eight-thread medians
varied across rounds (4.606, 2.424 and 2.351 ms).

To repeat these CPU comparisons, match the weights, preprocessing and
thread budgets, verify outputs before timing, rotate engine order and
keep all observations. The host had background load and CPU frequency
was unlocked. The 27-request language-model P95 is sensitive to a few
slow samples. These results cover the listed models on one machine.

## Four continuations from one Llama prompt

A Windows x86-64 comparison used GCC 15.2, a Release build, Stories15M
and a 32-token prompt. Both programs loaded the weights once, kept four
decoder handles alive and appended a different token to each in sequence.
One program created four decoders and processed the prompt four times.
The other created one decoder, processed the prompt and forked three handles.

Across 25 paired runs pinned to one logical CPU, the median elapsed time
fell from 157.6 to 68.2 ms. Median process peak working set fell from
307,096 to 126,692 KiB. Timing excluded process startup and teardown.
These measurements cover prefix sharing on this workload. Single-stream
snapshot loading and eight greedy steps showed little change. In a separate
FP32 comparison, mapping the file reduced opening time but increased median
end-to-end time from 72.4 to 81.8 ms.

## Native matrix products

These are two separate Windows x86-64 comparisons with GCC 15.2 and
optimized builds. The CPU baseline used one thread. Each table gives
medians for a batch of one with square operands. Times include synchronous
host transfers and exclude device selection and warm-up. Only the listed
product nodes are timed. A training step also includes other layers,
the loss and optimizer work. See the [Transformer checkpoint comparison](validation.md#moving-a-transformer-checkpoint)
for a graph with CPU attention and accelerated projections.

### OpenCL GPU

A float32 linear layer with fixed weights ran on each participant in
alternating order. Each `mlc_forward` included input upload, checking
the resident weights, execution and result download. Initialization and
three warm-ups were excluded.

| Matrix | Samples per device | CPU | RTX 5060 Laptop GPU | Intel Graphics |
| --- | ---: | ---: | ---: | ---: |
| 8 × 8 | 65 | 0.20 µs | 44.0 µs | 30.3 µs |
| 256 × 256 | 65 | 315 µs | 275.7 µs | 219.6 µs |
| 1024 × 1024 | 21 | 24.01 ms | 2.66 ms | 8.89 ms |

In separate fresh processes, selecting the NVIDIA and Intel GPUs took
234 and 150 ms respectively in one observation each. Driver caches were
left intact. A short job may spend more time on setup than on computation.

### Intel NPU

The Intel AI Boost comparison used OpenVINO's C runtime, FP16 matrix
products and float32 host buffers. CPU and NPU alternated for 21 warm
samples each. Each cell reports forward / backward time in milliseconds.
The backward pass used the same supplied output gradient on both devices.

| Operation | CPU | Intel NPU |
| --- | ---: | ---: |
| Linear, 128 × 128 | 0.0409 / 0.0784 | 0.1848 / 0.3908 |
| Matmul, 512 × 512 | 2.4931 / 4.9413 | 0.6297 / 1.3164 |
| Affine, 1024 × 1024 | 21.0504 / 53.8330 | 1.9250 / 4.9597 |

The first 1024 × 1024 NPU forward and backward calls took 232 and 922 ms
respectively, including plan creation. A separate check of the forward
and two gradient plans reported `NPU.0` as the execution device for all
three. See [numerical comparisons](validation.md#device-comparisons) before
choosing a precision or backend.

## CPU benchmark

From the repository root, build both configurations with the same compiler.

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
x86-64. Some x86 builds can also select AVX projections at runtime.
Other targets use the portable C path. Compiler auto-vectorization
may apply in either build.
The vector kernels parallelize independent rows and time-step projections,
preserving the addition order within each dot product. Different system
math libraries can round transcendental functions differently.
