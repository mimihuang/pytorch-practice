"""Plot the validation accuracy of every trial in Exercise 10.3."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    source = Path(__file__).with_name("learning_rates.csv")
    if not source.exists():
        raise SystemExit("Run compare_rates.py first.")
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(7.8, 2.95), layout="constrained")
    styles = [("#537592", "o"), ("#775984", "s"),
              ("#005c58", "^"), ("#ad4229", "D")]
    rates = sorted({float(row["rate"]) for row in rows})
    for rate, (color, marker) in zip(rates, styles):
        trial = [row for row in rows if float(row["rate"]) == rate]
        epochs = [int(row["epoch"]) for row in trial]
        scores = [float(row["val_acc"]) for row in trial]
        ax.plot(epochs, scores, label=str(rate), color=color, marker=marker)
    ax.set(xlabel="Epoch", ylabel="Validation accuracy",
           xticks=range(1, 6), ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Learning rate", loc="center left",
              bbox_to_anchor=(1, 0.5), frameon=False)
    fig.savefig(source.with_suffix(".png"), dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
