"""Compute gradients and make one update by hand."""

import torch


def half_squared_error(prediction, target):
    # TODO 1: Return half of the squared difference.
    return 0.5 * (prediction - target) ** 2


def main():
    x = torch.tensor([1., 2.])
    target = torch.tensor(5.)
    weights = torch.tensor([0., 1.], requires_grad=True)
    bias = torch.tensor(0., requires_grad=True)
    learning_rate = 0.1

    prediction = x @ weights + bias
    print("Initial prediction:", prediction.item())
    loss = half_squared_error(prediction, target)
    if loss is None:
        print("Fill TODO 1 to calculate the loss.")
        return
    print("Initial loss:", loss.item())
    assert torch.allclose(loss, torch.tensor(4.5))

    # TODO 2: Compute the gradients from this loss.
    loss.backward()
    if weights.grad is None or bias.grad is None:
        print("Fill TODO 2 to compute weights.grad and bias.grad.")
        return
    print("Weight gradients:", weights.grad)
    print("Bias gradient:", bias.grad)
    assert torch.allclose(weights.grad, torch.tensor([-3., -6.]))
    assert torch.allclose(bias.grad, torch.tensor(-3.))

    with torch.no_grad():
        # TODO 3: Update each parameter in place with gradient descent.
        weights -= learning_rate * weights.grad
        bias -= learning_rate * bias.grad
        updated_prediction = x @ weights + bias
        updated_loss = half_squared_error(updated_prediction, target)

    print(f"Updated prediction: {updated_prediction.item():.2f}")
    print(f"Updated loss: {updated_loss.item():.2f}")
    assert weights.requires_grad and bias.requires_grad, "Keep the parameters ready for another backward pass."
    assert torch.allclose(updated_loss, torch.tensor(0.72)), "Check the sign and learning rate of both updates."
    print("Autograd checks passed.")


if __name__ == "__main__":
    main()
