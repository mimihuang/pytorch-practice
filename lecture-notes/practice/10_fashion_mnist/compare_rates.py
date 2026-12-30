"""Exercise 10.3. Compare four learning rates on the validation set only."""
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import split_training_data
from model import build_model
from train import evaluate, train_epoch


def run_trial(rate, train_set, val_set):
    # Reset the random stream before every trial, including initialization.
    torch.manual_seed(336)
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=64)
    model = build_model()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=rate)
    rows = []
    for epoch in range(1, 6):
        train_loss = train_epoch(model, train_loader, loss_fn, optimizer, "cpu")
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, "cpu")
        rows.append((rate, epoch, train_loss, val_loss, val_acc))
        print(f"lr={rate:g}  epoch {epoch}  loss {val_loss:.4f}  "
              f"validation accuracy {val_acc:.2%}")

    # Check whether chance-level accuracy hides a preference for one label.
    counts = torch.zeros(10, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for images, _ in val_loader:
            predicted = model(images).argmax(dim=1)
            counts += torch.bincount(predicted, minlength=10)
    print("Predictions by class at epoch 5:", counts.tolist())
    return rows


def main():
    train_set, val_set = split_training_data()
    path = Path(__file__).with_name("learning_rates.csv")
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["rate", "epoch", "train_loss", "val_loss", "val_acc"])
        for rate in (0.001, 0.01, 0.1, 1.0):
            writer.writerows(run_trial(rate, train_set, val_set))
    print(f"Saved {path.name}")


if __name__ == "__main__":
    main()
