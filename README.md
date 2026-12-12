# MLC

MLC is a C11 library for training and running neural networks. Define a
graph in C or import a supported PyTorch export. The default CPU build
works offline. Only the PyTorch export step needs Python.

[中文指南 · 原生建模、训练与部署](docs/native.zh-CN.md)

## Why MLC?

- **Train and deploy the same graph.** Define the forward pass and loss
  once. MLC computes gradients across branches. For inference, select a
  prediction node to skip the loss and gradient storage.
- **Continue training across devices.** Checkpoints keep AdamW state,
  input dimensions, BatchNorm statistics and the next Dropout frame.
  A [four-step Transformer run](docs/validation.md#moving-a-transformer-checkpoint)
  moved from an NVIDIA GPU to an Intel NPU, then an Intel GPU and CPU.
  Only the linear projections ran on accelerators.
- **Reuse a prompt across continuations.** The Llama decoder shares
  weights and copies the requested prefix of its key/value cache.
  In a [four-way Stories15M comparison](docs/benchmarks.md#four-continuations-from-one-llama-prompt)
  on one logical CPU under Windows, median time fell from 157.6 to 68.2 ms and
  median peak working set from 300 to 124 MiB.

For a [32-token Stories15M prompt](docs/benchmarks.md#stories15m-on-cpu),
MLC generated 33 tokens in a median 37.2 ms. llama.cpp b11552 took
57.0 ms with Flash Attention off. Both used an eight-thread budget on a
Core Ultra 7 356H. Automatic Flash Attention delivered the first token
sooner on the longer 96-token prompt.

## Try it

From the repository root, use CMake 3.20 or newer and a C11 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/mlc-native/fit_native train xor.safetensors
./build/mlc-native/fit_native predict xor.safetensors
```

With a multi-configuration generator such as Visual Studio, use
`.\build\mlc-native\Release\fit_native.exe` for the last two commands.

[The example](mlc-native/fit_native.c) learns XOR in 200 updates.
Both commands should print four predictions close to **0, 1, 1, 0**.
`train` starts from fixed weights and replaces the named file. `predict`
loads it in a fresh process and runs only the nodes needed for prediction.
To keep the optimizer state for later training, use
[`checkpoint` and `resume`](docs/guide.md#train-and-reload-a-model).

## How a graph works

One branch of the XOR network computes `x + x²`. Here is that operation
on its own. Node IDs are array indices. Reusing `X` in three places tells
the backward pass to add all three contributions to its gradient.

```c
#include <mlc_native.h>
#include <stdio.h>

int main(void) {
    enum { X, SQUARE, Y };
    const mlc_node graph[] = {
        {MLC_INPUT, 1, 1, 1},
        {MLC_MUL, X, X, 0},
        {MLC_ADD, X, SQUARE, 0}
    };
    mlc_native *model = NULL;
    mlc_workspace *work = NULL;
    int rc = mlc_native_create(graph, 3, &model);
    if (!rc) rc = mlc_workspace_create(model, Y, 1, &work);
    if (!rc) {
        const mlc_view *x = mlc_workspace_tensor(work, X);
        x->data[0] = 3;
        rc = mlc_forward(work, 1);
        if (!rc) rc = mlc_backward(work, 1);
        if (!rc) printf("y=%g, dy/dx=%g\n",
                        mlc_workspace_tensor(work, Y)->data[0], x->grad[0]);
    }
    mlc_workspace_free(work);
    mlc_native_free(model);
    return rc != MLC_OK;
}
```

This prints `y=12, dy/dx=7`. To run it, save the code as `demo/main.c`
and put this in `demo/CMakeLists.txt`.

```cmake
cmake_minimum_required(VERSION 3.20)
project(demo LANGUAGES C)
find_package(mlc CONFIG REQUIRED COMPONENTS native)
add_executable(demo main.c)
target_link_libraries(demo PRIVATE mlc::native)
```

Install the build from above, then compile the demo against that SDK.

```sh
cmake --install build --config Release --prefix "$PWD/sdk"
cmake -S demo -B demo-build -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$PWD/sdk"
cmake --build demo-build --config Release
./demo-build/demo
```

For Visual Studio, run `.\demo-build\Release\demo.exe`.

## What you can build

- **Train a model in C.** [MLC Native](docs/guide.md#native-tensors-and-operators)
  differentiates layers such as linear projections, convolutions, pooling
  and normalization. It also supports [embedding, gather and attention](docs/guide.md#tokens-and-attention).
  Rebind input dimensions between batches without
  resetting AdamW. The graph API is experimental.
- **Bring a PyTorch model.** [Load weights or a `.pt2` export](docs/pytorch.md).
  Compile an inference plan for specific input sizes or convert a compatible
  graph for training. The [migration example](docs/pytorch.md#training-an-export)
  updates an exported model using native autodiff.
- **Embed individual kernels.** The [core](docs/guide.md#using-the-core-api)
  runs dense and GRU layers with caller-owned buffers. The [matrix library](docs/guide.md#matrix-products)
  can reuse packed weights and lets you set a thread budget.
- **Generate text from token IDs.** The [Llama decoder](docs/llama.md)
  lets several continuations share model weights and reuse a prompt prefix.
  Supply a compatible checkpoint, a tokenizer and a sampling policy.

## Device support

CPU is the default. [Optional OpenCL GPUs and Intel NPUs](docs/guide.md#optional-devices)
run matrix products for native matmul, linear and affine layers, including
their backward passes. Select a device explicitly per workspace. Other
operators and AdamW stay on the CPU. OpenCL uses float32 arithmetic.
The OpenVINO NPU path uses FP16 matrix products, including gradient products.

Small matrices can run faster on the CPU. In a [warm forward pass](docs/benchmarks.md#native-matrix-products)
including transfers, an 8×8 linear layer took 0.2 µs on one CPU thread
and 44 µs on an RTX 5060 Laptop GPU. At 1024×1024 the same comparison
was 24.0 ms and 2.66 ms.

## Safety and correctness

Use model files from a source you trust. MLC reads supported tensor
records without executing serialized Python functions. It checks shapes
and buffer sizes supplied to the copy APIs. The reader does not authenticate
files. Keep mapped files unchanged until close.

A workspace borrows its model. Free the workspace first and reacquire
tensor views after resizing. When a [training pass](docs/guide.md#training-and-evaluation)
updates shared BatchNorm buffers, give it exclusive access to the model.
Check return codes before reading results.
An accelerator error ends the current pass without a silent CPU retry.

In a [SqueezeNet 1.1 comparison with PyTorch](docs/validation.md#squeezenet-11),
the largest absolute output difference was `8.58e-6`. The input gradient
had a relative L2 difference of `1.07e-3`. One near-zero ReLU input changed
sign. [Validation notes](docs/validation.md) cover buffer ownership,
checkpoint checks and how to compare your own model.

For the [Linux CPU graph build](docs/validation.md#branch-evidence), tests
exercised 4,685 of 4,766 branch edges. Independent review showed 70 more
were unreachable under the build's assumptions. That accounts for
**99.77%** of those edges, with 11 still open.

## License

[MIT](LICENSE)
