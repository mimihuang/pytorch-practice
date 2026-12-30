import torch

x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
weights = torch.tensor([
    [ 1., 0., 2., 0.],
    [ 0., 1., 0., 0.],
    [-1., 0., 0., 1.],
])
raw_scores = x @ weights

bias = torch.tensor([0.5, -1.0, 0.0, 0.25])
logits = raw_scores + bias
print(logits)

predictions = torch.argmax(logits, dim=1)
print(predictions)                              # tensor([3, 2])

assert logits.shape == (2, 4)
torch.testing.assert_close(logits[0, 0], torch.tensor(-1.5))
assert predictions.tolist() == [3, 2]

scores, positions = logits.max(dim=1)
print(scores.tolist())
print(positions.tolist())
