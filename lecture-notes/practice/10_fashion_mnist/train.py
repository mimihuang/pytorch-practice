"""Train on the training split, select by validation loss, then test once."""
import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import load_images, split_training_data
from model import CHECKPOINT, build_model


def train_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    loss_sum = 0.0
    count = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        count += len(labels)
    return loss_sum / count


def evaluate(model, loader, loss_fn, device):
    model.eval()
    loss_sum = 0.0
    count = 0
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss_sum += loss_fn(logits, labels).item() * len(labels)
            predicted = logits.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            count += len(labels)
    return loss_sum / count, correct / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Choose at least one epoch.")
    device = torch.device(args.device)
    torch.manual_seed(336)
    train_set, val_set = split_training_data()
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=64)
    model = build_model().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    history = []
    best_loss = float("inf")
    best_epoch = None
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        history.append((epoch, train_loss, val_loss, val_acc))
        print(f"Epoch {epoch:2}  train {train_loss:.4f}  "
              f"validation {val_loss:.4f}  accuracy {val_acc:.2%}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), CHECKPOINT)

    if best_epoch is None:
        raise RuntimeError("No finite validation loss. Check the inputs and learning rate.")
    with Path(__file__).with_name("history.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_acc"])
        writer.writerows(history)

    state = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model.load_state_dict(state)
    test_loader = DataLoader(load_images(train=False), batch_size=64)
    test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)
    print(f"Selected epoch {best_epoch}  test loss {test_loss:.4f}  "
          f"test accuracy {test_acc:.2%}")


if __name__ == "__main__":
    main()
