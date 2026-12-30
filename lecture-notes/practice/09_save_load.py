from pathlib import Path

import torch
from torch import nn

model = nn.Linear(2, 2)
with torch.no_grad():
    model.weight.copy_(torch.tensor([[-1., 1.], [1., -1.]]))
    model.bias.copy_(torch.tensor([0.25, -0.25]))

inputs = torch.tensor([[-2., 1.], [1., -2.], [0., 2.]])
model.eval()
with torch.no_grad():
    original_logits = model(inputs)

checkpoint = (
    Path(__file__).resolve().parent / "checkpoints" / "linear_classifier.pt"
)
checkpoint.parent.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), checkpoint)

restored = nn.Linear(2, 2)
weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
restored.load_state_dict(weights)
restored.eval()

with torch.no_grad():
    restored_logits = restored(inputs)

max_difference = (original_logits - restored_logits).abs().max().item()
print("Largest score difference:", max_difference)
torch.testing.assert_close(restored_logits, original_logits)

assert restored is not model
for name, value in model.state_dict().items():
    torch.testing.assert_close(value, restored.state_dict()[name])
