"""Read Fashion-MNIST's compressed IDX files as PyTorch datasets."""

import gzip
import struct
from pathlib import Path

import torch
from torch.utils.data import Dataset


PROJECT = Path(__file__).resolve().parents[1] / "10_fashion_mnist"
DATA_DIR = PROJECT / "data" / "FashionMNIST" / "raw"
CLASS_NAMES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)


def prepare_image(pixels: torch.Tensor) -> torch.Tensor:
    """Scale pixels and add one channel axis."""
    return pixels.to(torch.float32).unsqueeze(0) / 255.0


def read_images(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as stream:
        magic, count, height, width = struct.unpack(">IIII", stream.read(16))
        pixels = bytearray(stream.read())
    shape_ok = (magic, height, width) == (2051, 28, 28)
    if not shape_ok or len(pixels) != count * height * width:
        raise ValueError(f"Invalid Fashion-MNIST image archive: {path}")
    data = torch.frombuffer(pixels, dtype=torch.uint8)
    return data.reshape(count, height, width)


def read_labels(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as stream:
        magic, count = struct.unpack(">II", stream.read(8))
        labels = bytearray(stream.read())
    if magic != 2049 or len(labels) != count:
        raise ValueError(f"Invalid Fashion-MNIST label archive: {path}")
    return torch.frombuffer(labels, dtype=torch.uint8).to(torch.long)


class FashionMNIST(Dataset):
    def __init__(self, root: Path = DATA_DIR, *, train: bool):
        prefix = "train" if train else "t10k"
        try:
            self.images = read_images(root / f"{prefix}-images-idx3-ubyte.gz")
            self.labels = read_labels(root / f"{prefix}-labels-idx1-ubyte.gz")
        except FileNotFoundError as error:
            raise FileNotFoundError("Run prepare_data.py to download Fashion-MNIST.") from error
        if len(self.images) != len(self.labels):
            raise ValueError("Fashion-MNIST image and label counts differ.")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return prepare_image(self.images[index]), self.labels[index]


if __name__ == "__main__":
    images = FashionMNIST(train=True)
    image, label = images[0]
    print(len(images), image.shape, CLASS_NAMES[label.item()])
