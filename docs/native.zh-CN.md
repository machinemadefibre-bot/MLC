# MLC Native

原生计算图实验组件和 MLC 1.2.0 主库均采用 [MIT 许可证](../LICENSE)。

用 C11 声明计算图、训练并保存模型，另一个进程可以加载图和权重，直接运行其中的预测节点。这个原型链接 MLC 1.2.0 的 core、matrix 和 torch 三个 C 库。训练和推理均无需安装 Python 或 PyTorch。

## 构建与运行

在仓库根目录使用 CMake 3.20 或更新版本和 C11 编译器。默认构建包含原生组件、示例及其依赖。最后一行把 SDK 安装到本地，运行示例可省略安装步骤。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/mlc-native/fit_native train xor.safetensors
./build/mlc-native/fit_native predict xor.safetensors
cmake --install build --config Release --prefix "$PWD/sdk"
```

Visual Studio 等多配置生成器的示例路径为 `.\build\mlc-native\Release\fit_native.exe`。在自己的项目中用 `find_package(mlc CONFIG REQUIRED COMPONENTS native)` 和 `target_link_libraries(demo PRIVATE mlc::native)` 链接 SDK。可参考[首页示例](../README.md#how-a-graph-works)。

要把示例分两次训练，每次执行 200 步，可以保存和继续训练断点。

```sh
./build/mlc-native/fit_native checkpoint step200.safetensors
./build/mlc-native/fit_native resume step200.safetensors step400.safetensors
./build/mlc-native/fit_native predict step400.safetensors
```

跨系统推理时，将生成的 `xor.safetensors` 复制到另一端，在那里执行 `predict`。示例输出对应四组输入，依次接近 0、1、1、0。不同数学库和 CPU 的末位舍入可能不同。重复执行 `train` 会从初始参数重新训练，并在保存成功后替换指定文件。

`train` 只保存图和参数，`checkpoint` 和 `resume` 还保存 AdamW 训练状态。另一个可变批量模型在同一台 x86-64 主机的 Windows 和 WSL2 Ubuntu 上双向交换第 7 步断点，续训到第 29 步所得文件与连续训练逐字节一致。[这组测试](benchmarks.md)只覆盖 x86-64 CPU。

## 换成自己的网络

见 [fit_native.c](../mlc-native/fit_native.c) 的 `graph`。节点 ID 是数组下标。输入和参数可用三个字段声明形状，也可用节点属性声明更多维度，运算节点引用前面已经定义的 ID。示例计算 `z = tanh(affine(x,w,b))`，随后组合 `z + z*z` 和读出层。所有使用同一 ID 的边共享数据。开发者只需定义前向计算与损失。

1. 调用 `mlc_native_create`。它复制节点定义，分配并清零模型参数。通过 `mlc_native_tensor` 设置初值。
2. 以损失节点为输出，调用 `mlc_workspace_create(model, loss, 1, &work)`。通过 `mlc_workspace_tensor` 写入输入和目标。重复调用 `mlc_forward`、`mlc_backward` 和 `mlc_step`。前向到反向之间保持参数、输入和中间值不变。每次反向重新计算梯度，分叉处的贡献累加到同一节点。对非标量输出，默认求全部输出之和的梯度。
3. 调用 `mlc_native_save` 保存图和参数。部署端用 `mlc_native_load` 重建模型，以预测节点而非损失节点创建推理工作区，训练标志传 0。推理只计算该节点及其依赖，无需目标数据或梯度空间。应用需知道要写入和读出的节点 ID，可通过 `mlc_native_nodes` 和 `mlc_native_tensor` 查阅图与形状。
4. 先释放工作区，再释放模型。同一模型的多个只读推理工作区各自持有执行计划与临时数据。训练更新需独占模型，工作区可重复使用。

## 续训与动态形状

第一次成功更新后，用 `mlc_checkpoint_save(work, path)` 保存图、参数、输出节点、动态维度绑定、AdamW 一阶和二阶矩、步数及上次成功使用的超参数。保存完成后才替换目标文件。用 `mlc_checkpoint_load(path, &model, &work)` 恢复，调用 `mlc_workspace_optimizer(work, &steps, &config)` 取得步数和配置，填入下一批数据并继续前向、反向和更新。应用自行记录样本顺序和数据位置。断点不包含待提交的梯度。

将输入声明为 `{MLC_INPUT, MLC_DYNAMIC_BATCH, 1, features}`，用 `mlc_workspace_create_batch(model, loss, 1, batch, &work)` 指定正批量。普通创建接口默认绑定为 1。最后一批不足时调用 `mlc_workspace_set_batch(work, remaining)`。更换批量后重新获取视图并填入输入，优化器状态保留。若绑定失败，原工作区仍然有效。

多个动态维度可用 `mlc_native_create_ex` 和 `mlc_native_extend_ex` 声明。每个节点对应一个 `mlc_attr`，由数量和数值数组组成。模型复制这些属性，用 `mlc_native_attrs` 读取。以 NCHW 图像为例，输入节点 `{MLC_INPUT,0,0,1}` 配合属性值 `{2,3,32,32, 1,0,2,0}`，前四项为默认形状，后四项把批量和高度分别绑定到符号 1、2。符号 0 表示固定维度。

用 `mlc_native_symbol_count` 查询符号数，按编号依次传入正整数，调用 `mlc_workspace_create_dims` 创建工作区，或用 `mlc_workspace_set_dims` 重新绑定。上例传入 `{4,48}` 后形状为 `[4,3,48,32]`。用 `mlc_workspace_dims` 取得当前绑定。重新绑定后需重新获取输入视图并填入数据。

非标量输出可用 `mlc_backward_from(work, seed, count, threads)` 传入与输出等长的梯度，计算向量与雅可比矩阵的乘积。

## 导入已有 PyTorch 模型

从本仓库重新构建并安装 SDK。用 `mlc_graph_load` 打开 `.pt2`，为每个图值分配一个 `size_t`，调用 `mlc_native_import(graph, ids, mlc_graph_value_count(graph), &model, error, sizeof error)`。成功后用 `ids[mlc_graph_value_id(graph, mlc_graph_output(graph, 0))]` 取得第一个输出对应的原生 ID，输入同理。先确认所查询的输入或输出存在。转换会复制权重，取得所需 ID 后可释放原图。应用自行保存这些 ID，原生文件不保存 PyTorch 名称。

对预测节点创建推理工作区，或用 `mlc_native_extend` 在图末尾添加目标输入和损失节点后创建训练工作区。也可以对预测直接调用 `mlc_backward_from` 传入外部损失梯度。训练、保存和续训使用上面的原生接口。只有导出时标注 `requires_grad=true` 的参数参与更新。冻结参数保持不变，训练前向可以更新批归一化的运行统计量。

含动态输入的导出图默认使用示例尺寸。要按新尺寸编译推理计划，调用 `mlc_graph_create_bound`。按输入轴首次出现的顺序给每个独立符号提供一个正整数，共享符号只填一次。导入会保留支持的范围约束及派生形状表达式。原生工作区调用 `mlc_workspace_set_dims` 重新绑定时检查这些范围，并重算派生尺寸。不要另传派生尺寸。原生张量必须非空，形状须与算子兼容。详见[导入示例与算子清单](pytorch.md#training-an-export)。

## 训练与评估

`mlc_graph_run` 只做推理。原生工作区的 `training` 参数决定是否分配梯度和优化器状态。执行模式独立控制批归一化与 Dropout。带梯度工作区默认使用 `MLC_AS_EXPORTED`，遵循各节点的导出设置。仅前向工作区默认使用 `MLC_EVAL`，关闭 Dropout，并在有运行统计量时使用它。无跟踪缓冲区的批归一化始终使用当前批次。

前向前调用 `mlc_workspace_set_mode(work, MLC_TRAIN)` 可以启用训练行为，即使没有分配梯度也会更新运行统计量。模型的所有工作区共享这些缓冲区，更新时需独占模型。若缓冲区同时参与其他运算，工作区保留前向入口快照供反传使用。用 `mlc_native_tensor` 查看提交后的值。

`mlc_workspace_set_seed` 重置采样帧。更改模式或重新设种后需重新执行前向。仅成功且实际采样的前向推进一帧。前向失败不会提交运行统计量或采样帧，临时输出可能已改变。导入不包含 PyTorch 优化器状态。原生断点可恢复执行模式、种子、下一采样帧和 AdamW 状态，加载后按需重新选择设备。

## 选择计算设备

默认使用 CPU。构建时可启用 `MLC_ENABLE_OPENCL` 或 `MLC_ENABLE_NPU`，运行时通过 `mlc_device_count` 和 `mlc_device_query` 查找设备，在前向计算前调用 `mlc_workspace_set_device(work, backend, index)`。OpenCL GPU 对应 `MLC_OPENCL`，使用 OpenVINO C 接口的 Intel NPU 对应 `MLC_NPU`。随附的 `fit_native` 示例默认仍用 CPU。

这两种设备只处理原生图中 MATMUL、LINEAR_OP 和 AFFINE 的前向及反向矩阵乘。卷积、池化、其他算子和 AdamW 仍在 CPU 上执行。用 `mlc_workspace_device` 查看所选设备与执行计数。设备执行失败会返回错误，不自动切换到 CPU。检查返回码与 `mlc_workspace_device_error` 后再重新执行前向。断点加载后默认回到 CPU。小矩阵可能直接在 CPU 上更快，详见[构建与选择设备](guide.md#optional-devices)和[实测条件](benchmarks.md#native-matrix-products)。

## 选择矩阵计算精度

工作区默认使用 F32。调用 `mlc_workspace_set_precision(work, MLC_F16)` 或 `mlc_workspace_set_precision(work, MLC_BF16)`，成功后再执行前向。用 `mlc_workspace_precision(work)` 读取当前选项，用 `MLC_F32` 切回原精度。切换后需要重新执行前向。动态批量变化保留当前选项和优化器状态。

MATMUL、AFFINE 和 LINEAR_OP 的激活和权重按所选格式舍入。CPU 和 OpenCL 使用 F32 乘累加，Intel NPU 内部使用 FP16 计算矩阵乘，包括梯度矩阵乘。主机侧的输入视图、参数、偏置、梯度累加和 AdamW 状态保持 F32。F16 超出表示范围时可舍入到无穷大。更改精度后需重新比较预测值和梯度，参见[验证方法与误差](validation.md)。

混精断点保存精度选项，续训时自动恢复。旧断点默认使用 F32。用 `mlc_native_load` 加载模型推理时由调用方选择工作区精度。

## 张量与算子

浮点视图用 `data`，离散索引用 `indices` 中的有符号 64 位整数。索引视图的 `data` 和 `grad` 为空。布尔注意力掩码用 `data` 中的 1 和 0 表示保留和排除。用 `mlc_view.rank`、`dims` 和 `strides` 读取完整维数、形状和以元素为单位的步长。少于三维时在左侧补 1。超过三维时，兼容字段 `shape[0]` 合并最后两个轴之前的所有维度。参数和常量形状固定。通过接口逐个获取视图，不要用指针偏移逐项访问。新字段需要配套头文件与库重新编译。

- 矩阵乘和仿射层支持前导维度广播。支持逐轴广播的算术、常用激活函数、全量与按轴归约、Softmax、层归一化和均方误差。
- 图像使用 CHW 或 NCHW，卷积权重使用 OIHW。支持分组卷积、空洞卷积、最大池化、平均池化和自适应平均池化。用广播加法添加卷积偏置。
- 支持稠密 Embedding、Gather 和缩放点积注意力。重复索引的梯度会累加。注意力支持 GQA、因果模式和布尔或加性掩码，由 CPU 执行。
- 重塑、轴置换、索引和拼接等节点的参数约定见 [C 接口](../mlc-native/mlc_native.h)。

## 保存格式

文件采用 safetensors 格式。`mlc.graph.v1` 为 U64 矩阵，每行依次存储节点的 `op,a,b,c`。节点属性按需写入 `mlc.attrs.v1`。浮点参数与常量使用 F32，索引常量使用 I64。模型也保存运行统计量与计数。断点另有 `mlc.adamw.v1`、`mlc.adamw.config` 和 `mlc.adamw.moments`。执行模式、随机种子和下一采样帧按需写入 `mlc.execution.v1`。推理端可用 `mlc_native_load` 加载旧模型、纯模型和断点，无需创建优化器。
