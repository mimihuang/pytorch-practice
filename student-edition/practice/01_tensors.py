import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]])
print("Shape:", x.shape)

first_row = x[0, :]
second_column = x[:, 1]

print(first_row)       # tensor([1, 2, 3])
print(second_column)   # tensor([2, 5])

one_column = x[:, 1:2]
print(one_column)             # tensor([[2], [5]])
print(one_column.shape)       # torch.Size([2, 1])
print(x.dtype, x.device)      # torch.int64 cpu
