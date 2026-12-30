"""Save a classifier's weights and load them into a fresh model."""

from pathlib import Path

import torch
from torch import nn


def main():
    model = nn.Linear(2, 2)
    # Known weights for the same two-class rule used in Exercise 08.
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[-1., 1.], [1., -1.]]))
        model.bias.copy_(torch.tensor([0.25, -0.25]))
    model.eval()

    inputs = torch.tensor([[-2., 1.], [1., -2.], [0., 2.]])
    with torch.no_grad():
        original_logits = model(inputs)
    print("Original logits:", original_logits)

    checkpoint = Path(__file__).resolve().parent / "checkpoints" / "linear_classifier.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    # TODO 1: Use torch.save to write model.state_dict() to checkpoint.
    torch.save(model.state_dict(), checkpoint)
    pass
    if not checkpoint.is_file():
        print("Fill TODO 1 to save the weights.")
        return

    # TODO 2: Build a new model with the same architecture.
    global restored
    restored = nn.Linear(2, 2)
    if restored is None:
        print("Fill TODO 2 to create the new model.")
        return
    assert restored is not model

    # TODO 3: Read the weights with torch.load(..., weights_only=True).
    restored_weights = torch.load(checkpoint, weights_only=True)

    # Apply them with restored.load_state_dict(...), then call restored.eval().
    restored.load_state_dict(restored_weights)
    restored.eval()

    assert not restored.training, "Set the restored model to evaluation mode."
    with torch.no_grad():
        restored_logits = restored(inputs)
    print("Restored logits:", restored_logits)
    max_difference = (original_logits - restored_logits).abs().max().item()
    print("Largest score difference:", max_difference)
    assert torch.allclose(restored_logits, original_logits), "Check the loaded weights."
    print("Save and load checks passed.")
    print("Checkpoint:", checkpoint)


if __name__ == "__main__":
    main()
