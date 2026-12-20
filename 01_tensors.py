"""Practice tensor shape and indexing with two rows of numbers."""

import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]])

print("Shape:", x.shape)
print("First row:", x[0, :])

# TODO: Replace None with an indexing expression that takes the second column.
# Hint: ':' selects all entries along an axis. Indices start at 0.
second_column = x[:, 1]
print("Second column:", second_column)
