"""Use one weight matrix to score a batch of two inputs."""

import torch

x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
weights = torch.tensor([
    [1., 0., 2., 0.],
    [0., 1., 0., 0.],
    [-1., 0., 0., 1.],
])
bias = torch.tensor([0.5, -1.0, 0.0, 0.25])

# 1. Give each input one score per class using matrix multiplication.
raw_scores = x @ weights

# 2. Add the same bias vector to the scores for each input.
logits = bias+raw_scores

# 3. Find the index of the highest score for each input.
predictions = torch.argmax(logits, dim=1)

if raw_scores is None or logits is None or predictions is None:
    print("Fill all three TODO expressions, then run the file again.")
else:
    print("Logits:", logits)
    print("Logits shape:", logits.shape)
    print("Predictions:", predictions)
    assert logits.shape == (2, 4)
    torch.testing.assert_close(logits[0, 0], torch.tensor(-1.5))
    torch.testing.assert_close(predictions, torch.tensor([3, 2]))
    print("Checks passed.")
