"""Tensor Escape | The Last Train | Miso's coding mission

Run with: python training_mission.py
Requires only Python and PyTorch. No downloads or GPU needed.

Write the body of train_epoch below. You can start with a blank file instead
and paste your function here to check it. No exact variable names are required
inside your function.

Optional reading: PyTorch from Tensors to Inference, Chapters 7 and 8.
"""
import math

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def train_epoch(model, loader, loss_fn, optimizer):
    """Train for one full pass over loader and return the mean loss as a float.

    Put the model into training mode. Use each batch once, including the last
    partial batch. Take exactly one optimizer step per batch. Use only the
    current batch's gradients for its step. The loss function accepts logits,
    and returns the mean over that batch.

    Each sample must count equally in the result. Report the losses computed
    during training, before each corresponding update. For example, if the two
    batches contain 4 and 2 samples and their mean losses are 1.0 and 4.0,
    your function should return 2.0 because the six samples contribute equally.

    The loader yields (features, targets) pairs. Call the supplied model and
    loss_fn. Use the supplied optimizer. Do not create a new model or optimizer.
    """
    # Replace this line with your own training loop.
    raise NotImplementedError("Write train_epoch, save this file, and run it again.")


# The rest of the file checks your solution. You can leave it unchanged.
class CounterSGD(torch.optim.SGD):
    def __init__(self, params, lr):
        super().__init__(params, lr=lr)
        self.count = 0

    def step(self, closure=None):
        self.count += 1
        return super().step(closure)


def expected(x, y, width, rate, weight, bias):
    """An independent calculation for this one linear classifier only."""
    sum_loss = 0.0
    for rows, targets in zip(x.split(width), y.split(width)):
        log_probs = (rows @ weight.T + bias).log_softmax(dim=1)
        sum_loss -= log_probs[torch.arange(len(rows)), targets].sum().item()
        change = log_probs.exp()
        change[torch.arange(len(rows)), targets] -= 1.0
        weight = weight - rate * (change.T @ rows) / len(rows)
        bias = bias - rate * change.mean(dim=0)
    return sum_loss / len(x), weight, bias


def check(seed, size, width, rate):
    torch.manual_seed(seed)
    x = torch.randn(size, 2)
    y = (x[:, 0] > x[:, 1]).long()
    loader = DataLoader(TensorDataset(x, y), batch_size=width, shuffle=False)
    model = nn.Linear(2, 2)
    model.eval()
    opt = CounterSGD(model.parameters(), lr=rate)
    loss_fn = nn.CrossEntropyLoss()
    loss, weight, bias = expected(
        x, y, width, rate, model.weight.detach().clone(), model.bias.detach().clone()
    )
    answer = train_epoch(model, loader, loss_fn, opt)
    if not model.training:
        raise ValueError("Put the model in training mode for this function.")
    if opt.count != len(loader):
        raise ValueError(f"Expected {len(loader)} updates. Observed {opt.count}.")
    if not torch.allclose(model.weight, weight, atol=1e-5) or not torch.allclose(
        model.bias, bias, atol=1e-5
    ):
        raise ValueError("Weights differ. Check the gradients, logits and update order.")
    if not isinstance(answer, float):
        raise ValueError("Return a Python float containing the average loss.")
    if not math.isclose(answer, loss, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError("Mean loss differs. Check how you weight the final batch.")
    print(f"PASS   samples={size}   updates={opt.count}   loss={answer:.4f}")
    return size * 10 + opt.count


def main():
    try:
        a = check(336, 6, 4, 0.1)
        b = check(27, 11, 3, 0.07)
        c = check(58, 4, 4, 0.2)
    except (NotImplementedError, ValueError, RuntimeError, TypeError) as exc:
        print("TRY AGAIN  ", exc)
        return
    print(f"Return to the game with this code: MISO-{(a * 17 + b * 3 + c * 5) % 10000:04d}")


if __name__ == "__main__":
    main()

