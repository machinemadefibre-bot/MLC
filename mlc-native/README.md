# MLC Native

用 C11 声明计算图，或导入兼容的 PyTorch 模型。原生引擎自动累加分支梯度，支持动态输入尺寸、卷积与池化、Embedding、注意力和 AdamW 断点续训。推理时只计算所选输出及其依赖。

[训练与评估](../docs/native.zh-CN.md#训练与评估)可分别控制批归一化和 Dropout。断点保存运行统计量、采样状态和优化器状态。

默认从仓库根目录构建。用 `#include <mlc_native.h>` 引入接口，并在 CMake 中链接 `mlc::native`。只想试用时可从[首页](../README.md#try-it)运行 XOR 示例。

[中文建模和部署指南](../docs/native.zh-CN.md) · [C 接口](mlc_native.h) · [训练示例](fit_native.c)
