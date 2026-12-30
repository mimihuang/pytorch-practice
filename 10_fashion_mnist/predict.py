"""Restore a Fashion-MNIST classifier and predict one test image."""

import argparse
from pathlib import Path

import torch

from data import CLASS_NAMES, FashionMNIST
from model import build_model


CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "fashion_mnist.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0, help="Index of the test image.")
    args = parser.parse_args()

    if not CHECKPOINT.is_file():
        parser.error(f"Save model weights with train.py first. Expected: {CHECKPOINT}")

    model = build_model()
    # TODO 1: Read the checkpoint with torch.load and weights_only=True.
    weights = torch.load(CHECKPOINT, weights_only=True)
    if weights is None:
        print("Fill TODO 1 to read the checkpoint.")
        return
    model.load_state_dict(weights)
    model.eval()

    test_set = FashionMNIST(train=False)
    if not 0 <= args.index < len(test_set):
        parser.error(f"Choose --index from 0 to {len(test_set) - 1}.")
    image, label = test_set[args.index]

    # TODO 2: Add a batch dimension in front of the image.
    batch = image.unsqueeze(0)
    if batch is None:
        print("Fill TODO 2 to prepare the input batch.")
        return
    assert batch.shape == (1, 1, 28, 28), "Expected one grayscale image in a batch."
    with torch.no_grad():
        logits = model(batch)

    # TODO 3: Select the highest-scoring class and convert its index to a Python int.
    predicted_id = logits.argmax(dim=1).item()
    if predicted_id is None:
        print("Fill TODO 3 to choose the predicted class.")
        return

    actual_id = label.item()
    print(f"Test image: {args.index}")
    print(f"Logits shape: {tuple(logits.shape)}")
    print(f"Predicted: {CLASS_NAMES[predicted_id]} ({predicted_id})")
    print(f"Actual: {CLASS_NAMES[actual_id]} ({actual_id})")
    print(f"Correct: {predicted_id == actual_id}")


if __name__ == "__main__":
    main()
