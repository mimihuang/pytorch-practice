"""The same network is used for training and prediction."""
from pathlib import Path

from torch import nn

CHECKPOINT = Path(__file__).resolve().parent / "best.pt"


def build_model():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )
