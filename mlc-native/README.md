# MLC Native

原生计算图实验组件和 MLC 1.2.0 主库均采用 [MIT 许可证](../LICENSE)。

用 C11 声明计算图、训练并保存模型，另一个进程可以加载图和权重，直接运行其中的预测节点。这个原型链接 MLC 1.2.0 的 core、matrix 和 torch 三个 C 库。训练和推理均无需安装 Python 或 PyTorch。

## 构建与运行

这是独立的实验组件，依赖 [MLC 1.2.0](../README.md) 的本地安装包。
使用 CMake 3.20 或更新版本、Ninja 和 C11 编译器。在仓库根目录执行以下命令。
Linux shell 和 Windows PowerShell 均可使用，Windows 下可为程序名加上 `.exe`。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build --parallel
cmake --install build --prefix "$PWD/sdk"
cmake -S mlc-native -B native-build -G Ninja -DCMAKE_BUILD_TYPE=Release "-Dmlc_DIR=$PWD/sdk/lib/cmake/mlc"
cmake --build native-build --parallel
./native-build/fit_native train xor.safetensors
./native-build/fit_native predict xor.safetensors
```

要把示例分两次训练，每次执行 200 步，可以保存和继续训练断点。

```sh
./native-build/fit_native checkpoint step200.safetensors
./native-build/fit_native resume step200.safetensors step400.safetensors
./native-build/fit_native predict step400.safetensors
```

跨系统推理时，将生成的 `xor.safetensors` 复制到另一端，在那里执行 `predict`。示例输出对应四组输入，依次接近 0、1、1、0。不同数学库和 CPU 的末位舍入可能不同。重复执行 `train` 会从初始参数重新训练，并在保存成功后替换指定文件。

`train` 只保存图和参数，`checkpoint` 和 `resume` 还保存 AdamW 训练状态。另一个可变批量模型在同一台 x86-64 主机的 Windows 和 WSL2 Ubuntu 上双向交换第 7 步断点，续训到第 29 步所得文件与连续训练逐字节一致。当前只支持 CPU，尚未实测 ARM64。

## 换成自己的网络

见 [fit_native.c](fit_native.c) 的 `graph`。节点 ID 是数组下标。输入和参数声明三个维度，运算节点引用前面已经定义的 ID。示例计算 `z = tanh(affine(x,w,b))`，随后组合 `z + z*z` 和读出层。所有使用同一 ID 的边共享数据。开发者只需定义前向计算与损失。

1. 调用 `mlc_native_create`。它复制节点定义，分配并清零模型参数。通过 `mlc_native_tensor` 设置初值。
2. 以损失节点为输出，调用 `mlc_workspace_create(model, loss, 1, &work)`。通过 `mlc_workspace_tensor` 写入输入和目标。重复调用 `mlc_forward`、`mlc_backward` 和 `mlc_step`。前向到反向之间保持参数、输入和中间值不变。每次反向重新计算梯度，分叉处的贡献累加到同一节点。对非标量输出，默认求全部输出之和的梯度。
3. 调用 `mlc_native_save` 保存图和参数。部署端用 `mlc_native_load` 重建模型，以预测节点而非损失节点创建推理工作区，训练标志传 0。推理只计算该节点及其依赖，无需目标数据或梯度空间。应用需知道要写入和读出的节点 ID，可通过 `mlc_native_nodes` 和 `mlc_native_tensor` 查阅图与形状。
4. 先释放工作区，再释放模型。同一模型的多个只读推理工作区各自持有执行计划与临时数据。训练更新需独占模型，工作区可重复使用。

## 续训与可变批量

第一次成功更新后，用 `mlc_checkpoint_save(work, path)` 保存图、参数、输出节点、批量绑定、AdamW 一阶和二阶矩、步数及上次成功使用的超参数。保存完成后才替换目标文件。用 `mlc_checkpoint_load(path, &model, &work)` 恢复，调用 `mlc_workspace_optimizer(work, &steps, &config)` 取得步数和配置，填入下一批数据并继续前向、反向和更新。应用自行记录样本顺序和数据位置。断点不包含待提交的梯度。

将输入声明为 `{MLC_INPUT, MLC_DYNAMIC_BATCH, 1, features}`，用 `mlc_workspace_create_batch(model, loss, 1, batch, &work)` 指定正批量。普通创建接口默认绑定为 1。最后一批不足时调用 `mlc_workspace_set_batch(work, remaining)`。更换批量后重新获取视图并填入输入，优化器状态保留。若绑定失败，原工作区仍然有效。

非标量输出可用 `mlc_backward_from(work, seed, count, threads)` 传入与输出等长的梯度，计算向量与雅可比矩阵的乘积。

## 当前范围

CPU 上的 F32 连续张量使用 `[批次, 行, 列]` 和以元素为单位的步长。输入的首维可动态绑定，参数形状固定。标量用 `[1,1,1]` 表示。矩阵乘和仿射层支持单例批次广播。仿射层权重为 `[批次, 输出, 输入]`，偏置为 `[1,1,输出]`。加、减、乘可逐轴广播。另有 Tanh、SiLU、全量求和、均值和同形张量均方误差。反向模式覆盖这些运算，优化器使用 MLC AdamW。

文件采用 safetensors 格式。`mlc.graph.v1` 为 U64 矩阵，每行依次存储节点的 `op,a,b,c`。每个参数以 `mlc.param.<节点ID>` 存储为 F32 张量。纯模型只含图和参数。断点另有 `mlc.adamw.v1`、`mlc.adamw.config` 和 `mlc.adamw.moments`。推理端可用 `mlc_native_load` 加载旧模型、纯模型和断点，无需创建优化器。
