import torch
from torch import nn

class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.hidden = nn.Linear(6, 4)
        self.activation = nn.ReLU()
        self.output = nn.Linear(4, 3)

    def forward(self, images):
        x = self.flatten(images)
        x = self.hidden(x)
        x = self.activation(x)
        return self.output(x)

torch.manual_seed(336)
images = torch.tensor([
    [[[0, 64, 255], [128, 32, 192]]],
    [[[255, 0, 64], [0, 128, 32]]],
], dtype=torch.float32) / 255.0

model = ImageClassifier()
logits = model(images)
print(images.shape, logits.shape)
assert logits.shape == (2, 3)

parameter_count = sum(p.numel() for p in model.parameters())
assert parameter_count == 43

with torch.no_grad():
    flat = images.reshape(2, 6)
    hidden = flat @ model.hidden.weight.T + model.hidden.bias
    activated = hidden.clamp_min(0)
    expected = activated @ model.output.weight.T + model.output.bias

torch.testing.assert_close(logits, expected)
