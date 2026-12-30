"""Train a two-class linear classifier and save its learned weights."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from predict import DEFAULT_CHECKPOINT, build_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    inputs = torch.tensor(
        [
            [-3., 0.], [0., -3.], [-2., 0.], [0., -2.],
            [-1., 2.], [2., -1.], [-3., -2.], [-2., -3.],
            [1., 3.], [3., 1.], [0., 2.], [2., 0.],
        ],
        dtype=torch.float32,
    )
    # Class 1 means the first feature is larger. All other inputs are class 0.
    labels = (inputs[:, 0] > inputs[:, 1]).long()
    loader = DataLoader(
        TensorDataset(inputs, labels),
        batch_size=4,
        shuffle=True,
        generator=torch.Generator().manual_seed(336),
    )

    model = build_model()
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model.train()

    for epoch in range(1, 16):
        total_loss = 0.0
        for batch_inputs, batch_labels in loader:
            optimizer.zero_grad()
            logits = model(batch_inputs)
            loss = loss_fn(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_labels)
        if epoch in (1, 5, 10, 15):
            print(f"Epoch {epoch:2d} | mean training loss: {total_loss / len(loader.dataset):.4f}")

    # The checkpoint contains the learned state. The architecture lives in build_model.
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.checkpoint)
    print(f"Saved weights to {args.checkpoint}")


if __name__ == "__main__":
    main()
