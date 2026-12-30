"""Use the first available accelerator for a tiny calculation."""
import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

x = torch.tensor([[1., 2., 3.]], device=device)
model = torch.nn.Linear(3, 2).to(device)
scores = model(x)
print(scores.shape, scores.device)
print(scores.detach().cpu())
