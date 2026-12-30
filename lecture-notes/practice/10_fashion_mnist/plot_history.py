"""Plot the measurements produced by train.py."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


def main():
    path = Path(__file__).with_name("history.csv")
    if not path.exists():
        raise SystemExit("Run train.py first to create history.csv.")
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    epochs = [int(row["epoch"]) for row in rows]
    train = [float(row["train_loss"]) for row in rows]
    validation = [float(row["val_loss"]) for row in rows]
    accuracy = [float(row["val_acc"]) for row in rows]
    selected = epochs[validation.index(min(validation))]

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    left.plot(epochs, train, "o-", label="Training", color="#005c58")
    left.plot(epochs, validation, "s--", label="Validation", color="#ad4229")
    left.set_title("Mean cross-entropy")
    left.legend(frameon=False)
    right.plot(epochs, accuracy, "s-", color="#ad4229")
    right.set_title("Validation accuracy")
    right.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    for ax in (left, right):
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.3)
        ax.axvline(selected, color="#4b6570", ls=":", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path.with_name("curves.png"), dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
