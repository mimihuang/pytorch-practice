import torch

B, T, N, D = 2, 3, 2, 4
x = torch.arange(B * T * N * D).reshape(B, T, N * D)

split_heads = x.reshape(B, T, N, D)
by_head = split_heads.transpose(1, 2)

assert split_heads[0, 2, 1].tolist() == [20, 21, 22, 23]
assert by_head[0, 1, 2].tolist() == [20, 21, 22, 23]

restored = by_head.transpose(1, 2).reshape(B, T, N * D)
assert torch.equal(restored, x)
