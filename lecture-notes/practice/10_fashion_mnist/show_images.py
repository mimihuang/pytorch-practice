"""Inspect six training examples before training."""
from pathlib import Path

import matplotlib.pyplot as plt

from data import load_images


def main():
    dataset = load_images(train=True)
    fig, axes = plt.subplots(1, 6, figsize=(9, 2.1), layout="constrained")
    for index, ax in enumerate(axes):
        image, label = dataset[index]
        ax.imshow(image.squeeze(0), cmap="gray", vmin=0, vmax=1)
        ax.set_title(dataset.classes[label], fontsize=11)
        ax.set_axis_off()
    fig.savefig(Path(__file__).with_name("samples.png"), dpi=180)
    plt.show()


if __name__ == "__main__":
    main()
