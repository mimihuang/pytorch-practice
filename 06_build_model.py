"""Build a small image classifier with nn.Module."""

import torch
from torch import nn


class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()

        # TODO 1: Create a Linear layer from 6 input features to 4 hidden features.
        self.hidden = nn.Linear(6, 4)

        # TODO 2: Create a ReLU activation and a Linear layer from 4 to 3.
        self.activation = nn.ReLU()
        self.output = nn.Linear(4, 3)

    def forward(self, images):
        # TODO 3: Flatten the images, apply hidden and ReLU, then return the logits.
        x = self.flatten(images)
        x = self.hidden(x)
        x = self.activation(x)
        x = self.output(x)
        return x


torch.manual_seed(336)
images = torch.tensor(
    [
        [[[0, 64, 255], [128, 32, 192]]],
        [[[255, 0, 64], [0, 128, 32]]],
    ],
    dtype=torch.float32,
) / 255.0
model = ImageClassifier()
print("Input shape:", tuple(images.shape))

if model.hidden is None or model.activation is None or model.output is None:
    print("Fill TODOs 1 and 2 to create the layers.")
else:
    logits = model(images)
    if logits is None:
        print("Fill TODO 3 to connect the layers in forward.")
    else:
        print("Logits shape:", tuple(logits.shape))
        print("Hidden weight shape:", tuple(model.hidden.weight.shape))
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        print("Trainable parameters:", parameter_count)

        assert logits.shape == (2, 3)
        assert parameter_count == 43
        with torch.no_grad():
            flat = images.reshape(2, 6)
            hidden = flat @ model.hidden.weight.T + model.hidden.bias
            expected = hidden.clamp_min(0) @ model.output.weight.T + model.output.bias
        torch.testing.assert_close(logits, expected)
        print("Model checks passed.")
