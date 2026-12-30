"""Fashion-MNIST capstone, Part 1: build batches and run a forward pass."""
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from data import CLASS_NAMES, FashionMNIST
from model import build_model


def main() -> None:
    torch.manual_seed(336)
    train_set = FashionMNIST(train=True)
    test_set = FashionMNIST(train=False)
    batch_size = 64
    print(f"Training images: {len(train_set):,}")
    print(f"Test images: {len(test_set):,}")

    # TODO 1: Build the training DataLoader. Shuffle the training examples.
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

    # TODO 2: Build the test DataLoader. Keep its order fixed.
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    if train_loader is None or test_loader is None:
        print("Fill TODOs 1 and 2 to build both DataLoaders.")
        return

    images, labels = next(iter(train_loader))
    test_images, test_labels = next(iter(test_loader))
    print("Training batch:", tuple(images.shape), images.dtype)
    print("Training labels:", tuple(labels.shape), labels.dtype)

    assert len(train_loader.dataset) == 60_000
    assert len(test_loader.dataset) == 10_000
    for batch_images, batch_labels in ((images, labels), (test_images, test_labels)):
        assert batch_images.shape == (batch_size, 1, 28, 28)
        assert batch_images.dtype == torch.float32
        assert 0 <= batch_images.min().item() <= batch_images.max().item() <= 1
        assert batch_labels.shape == (batch_size,)
        assert batch_labels.dtype == torch.long
        assert 0 <= batch_labels.min().item() <= batch_labels.max().item() < len(CLASS_NAMES)
    print("Data checks passed.")


    model = build_model()
    if model is None:
        print("Fill TODO 3 in model.py to build the classifier.")
        return

    model.eval()
    with torch.no_grad():
        logits = model(images)

    print("Logits shape:", tuple(logits.shape))
    assert logits.shape == (batch_size, len(CLASS_NAMES))
    assert torch.isfinite(logits).all().item()
    print("Forward-pass checks passed.")
    model.train()
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    
    total_loss = 0.0
    total_images=0
    for batch_images, batch_labels in train_loader:
        optimizer.zero_grad()
        loss_batch = loss_fn(model(batch_images),batch_labels)
        total_loss += loss_batch.item() * len(batch_labels)
        total_images += len(batch_labels)
        loss_batch.backward()
        optimizer.step()

    print(f"Total training loss: {total_loss / total_images}")
    print(f"Total training images: {total_images}")
    model.eval()
    correct=0
    with torch.no_grad():
        total_loss = 0.0
        total_images=0
        for batch_images, batch_labels in test_loader:
            logits = model(batch_images)
            loss_batch = loss_fn(logits,batch_labels)
            total_loss +=loss_batch.item() * len(batch_labels)
            total_images += len(batch_labels)
            predictions = logits.argmax(dim=1)
            correct += (predictions == batch_labels).sum().item()
    print(f"Total test loss: {total_loss / total_images}")
    print(f"Total training images: {total_images}")
    print(f"Test accuracy: {correct / len(test_loader.dataset) * 100:.2f}%")

    checkpoint = Path(__file__).resolve().parent / "checkpoints" / "fashion_mnist.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    print(f"Saved weights: {checkpoint}")
if __name__ == "__main__":
    main()
