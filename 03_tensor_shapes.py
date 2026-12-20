"""Split token features into attention heads and put them back together."""

import torch

small = torch.arange(6).reshape(2, 3)
print("Original matrix:", small)
print("Reshaped matrix:", small.reshape(3, 2))
print("Transposed matrix:", small.transpose(0, 1))

# B: batch size, T: tokens per sequence, H: heads, D: features per head.
B, T, H, D = 2, 3, 2, 4
x = torch.arange(B * T * H * D).reshape(B, T, H * D)
print("Input shape:", tuple(x.shape)) #force this to be a python tuple for printing

# 1. Split the final axis into H and D, keeping all values in order.
split_heads = x.reshape(B,T,H,D)

# 2. Move the head axis before the token axis.
by_head = split_heads.transpose(1,2)

# 3. Undo the axis swap, then combine the two feature axes again.
restored = by_head.transpose(1,2).reshape(B,T,H*D)

if split_heads is not None:
    print("Split shape:", tuple(split_heads.shape))
    assert split_heads.shape == (B, T, H, D)
    assert split_heads[0, 2, 1].tolist() == [20, 21, 22, 23]

if by_head is not None:
    print("By-head shape:", tuple(by_head.shape))
    print("Batch 0, head 1, token 2:", by_head[0, 1, 2])
    assert by_head.shape == (B, H, T, D)
    assert by_head[0, 1, 2].tolist() == [20, 21, 22, 23]
    assert by_head[1, 0, 0].tolist() == [24, 25, 26, 27]

if restored is not None:
    torch.testing.assert_close(restored, x)
    print("Round trip passed.")
