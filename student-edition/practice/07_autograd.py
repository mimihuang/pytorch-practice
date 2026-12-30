import torch

def half_squared_error(prediction, target):
    return 0.5 * (prediction - target) ** 2

x = torch.tensor([1., 2.])
target = torch.tensor(5.)
weights = torch.tensor([0., 1.], requires_grad=True)
bias = torch.tensor(0., requires_grad=True)

prediction = x @ weights + bias
loss = half_squared_error(prediction, target)
print(prediction.item(), loss.item())  # 2.0 4.5

loss.backward()
print("Weight gradients:", weights.grad)   # tensor([-3., -6.])
print("Bias gradient:", bias.grad)          # tensor(-3.)

learning_rate = 0.1
with torch.no_grad():
    weights -= learning_rate * weights.grad
    bias -= learning_rate * bias.grad
    updated_prediction = x @ weights + bias
    updated_loss = half_squared_error(updated_prediction, target)

print(f"Updated prediction: {updated_prediction.item():.2f}")
print(f"Updated loss: {updated_loss.item():.2f}")
