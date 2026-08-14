import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower
from train_static import MLP

model = MLP()
model.load_state_dict(torch.load("static_mlp_fp32.pt"))
model.eval()

example_input = (torch.randn(1, 69),)
exported_program = torch.export.export(model, example_input)
et_program = to_edge_transform_and_lower(
    exported_program, partitioner=[XnnpackPartitioner()]
).to_executorch()

with open("static_mlp_xnnpack.pte", "wb") as f:
    et_program.write_to_file(f)

print("saved static_mlp_xnnpack.pte")