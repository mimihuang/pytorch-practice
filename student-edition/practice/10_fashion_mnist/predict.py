"""Display a test image with its true and predicted class names."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from data import load_images
from model import CHECKPOINT, build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if not CHECKPOINT.exists():
        parser.error("Run train.py first to create best.pt.")
    test_set = load_images(train=False)
    if not 0 <= args.index < len(test_set):
        parser.error(f"Choose an index from 0 through {len(test_set) - 1}.")

    model = build_model()
    weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    image, label = test_set[args.index]
    with torch.no_grad():
        logits = model(image.unsqueeze(0))
    predicted = logits.argmax(dim=1).item()

    actual_name = test_set.classes[label]
    predicted_name = test_set.classes[predicted]
    print(f"Image {args.index} | true {actual_name} | predicted {predicted_name}")
    plt.imshow(image.squeeze(0), cmap="gray", vmin=0, vmax=1)
    plt.title(f"True: {actual_name}     Predicted: {predicted_name}")
    plt.axis("off")
    destination = Path(__file__).with_name(f"prediction_{args.index}.png")
    plt.savefig(destination, bbox_inches="tight")
    print(f"Saved {destination.name}")
    plt.show()


if __name__ == "__main__":
    main()
