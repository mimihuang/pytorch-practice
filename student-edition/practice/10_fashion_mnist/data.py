"""Load the original splits and set aside validation examples."""
from pathlib import Path

import torch
from torch.utils.data import random_split
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

ROOT = Path(__file__).resolve().parent / "data"


def load_images(train):
    return FashionMNIST(
        root=ROOT,
        train=train,
        transform=ToTensor(),
        download=True,
    )


def split_training_data():
    images = load_images(train=True)
    return random_split(
        images, [54000, 6000],
        generator=torch.Generator().manual_seed(336),
    )
