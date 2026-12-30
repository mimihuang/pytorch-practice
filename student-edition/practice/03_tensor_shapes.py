import torch

small = torch.arange(6).reshape(2, 3)
reshaped = small.reshape(3, 2)
transposed = small.transpose(0, 1)

print(reshaped)     # [[0, 1], [2, 3], [4, 5]]
print(transposed)   # [[0, 3], [1, 4], [2, 5]]

images = torch.arange(12).reshape(2, 1, 2, 3)
flat = images.flatten(start_dim=1)
print(flat)

print(images[0, 0, 1, 1].item())
print(flat[0, 4].item())
restored = flat.reshape(images.shape)
assert torch.equal(restored, images)

rows = images.reshape(images.size(0), -1)
assert torch.equal(rows, flat)

swapped = images.transpose(2, 3)
assert swapped.shape == (2, 1, 3, 2)
assert swapped[1, 0, 2, 0] == images[1, 0, 0, 2]
