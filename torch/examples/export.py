"""Generate a small, deterministic model and the corresponding PyTorch predictions."""
import torch

model = torch.nn.Linear(3, 1).eval()
with torch.no_grad():
    model.weight.copy_(torch.tensor([[0.5, -0.25, 0.375]]))
    model.bias.fill_(0.125)
x = torch.tensor([[0.5, -1.0, 2.0]])
program = torch.export.export(model, (x,))
for node in program.graph.nodes:
    node.meta.pop("stack_trace", None)
program.graph_module.recompile()
torch.export.save(program, "linear.pt2")

prediction = model(x)
print("Before", prediction.item())
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, foreach=False)
torch.nn.functional.huber_loss(prediction, torch.zeros_like(prediction)).backward()
optimizer.step()
print("After ", model(x).item())
