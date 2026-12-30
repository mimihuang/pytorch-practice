"""Load a saved classifier and predict the class of two input features."""

import argparse
from pathlib import Path

import torch
from torch import nn


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "linear_classifier.pt"


def build_model() -> nn.Linear:
    """Create the architecture used for both training and inference."""
    return nn.Linear(2, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature_a", type=float)
    parser.add_argument("feature_b", type=float)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}. Run train.py first.")

    model = build_model()
    weights = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(weights)
    model.eval()

    # The outer brackets give one sample a batch dimension.
    features = torch.tensor([[args.feature_a, args.feature_b]], dtype=torch.float32)
    with torch.no_grad():
        logits = model(features)
        prediction = logits.argmax(dim=1).item()

    print(f"Logits: {logits[0].tolist()}")
    print(f"Predicted class: {prediction}")


if __name__ == "__main__":
    main()
