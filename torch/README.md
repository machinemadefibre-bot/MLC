# PyTorch models in C11

[Load weights](../docs/pytorch.md#load-only-the-weights) from a state dictionary
or safetensors. With a `.pt2` export, run an inference plan on the CPU or
[specialize it for different input sizes](../docs/pytorch.md#dynamic-input-shapes).
Only the export step needs Python and PyTorch.

For training, [convert a compatible graph](../docs/pytorch.md#training-an-export)
to MLC Native and add a loss or supply its output gradient. The guide runs
one AdamW step with both native autodiff and a manual backward pass.
See [training and evaluation](../docs/guide.md#training-and-evaluation)
for Dropout and BatchNorm behavior.
