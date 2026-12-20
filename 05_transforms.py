"""Prepare grayscale images and class labels before batching."""

import torch
from torch.utils.data import DataLoader, Dataset


def prepare_image(image):
    # TODO 1: Convert uint8 pixels to float32 and scale [0, 255] to [0, 1].
    scaled = image.to(torch.float32)/255.0

    # TODO 2: Use unsqueeze to add a channel axis at the front.
    return scaled.unsqueeze(0)


def prepare_label(label):
    return torch.tensor(label, dtype=torch.long)


class GrayImageDataset(Dataset):
    def __init__(self, images, labels, transform=None, target_transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        label = self.labels[index]

        # TODO 3: Apply self.transform to image and self.target_transform to
        # label when the corresponding function is provided.
        if self.transform is not None:
            image=self.transform(image)
        if self.target_transform is not None:
            label=self.target_transform(label)
        return image, label


images = torch.tensor(
    [
        [[0, 64, 255], [128, 32, 192]],
        [[255, 0, 64], [0, 128, 32]],
        [[32, 128, 0], [255, 192, 64]],
    ],
    dtype=torch.uint8,
)
labels = [2, 1, 0]

dataset = GrayImageDataset(
    images, labels, transform=prepare_image, target_transform=prepare_label
)
print("Before transform:", images[0].shape, images[0].dtype, images[0].tolist())

sample = prepare_image(images[0])
if sample is None:
    print("Fill TODO 1 and TODO 2 to prepare the first image.")
else:
    print("After image transform:", sample.shape, sample.dtype, sample.tolist())
    assert sample.shape == (1, 2, 3), "Expected [channels, height, width]."
    assert sample.dtype == torch.float32, "Convert the pixels to float32."
    torch.testing.assert_close(
        sample[0, 1, 0], torch.tensor(128.0 / 255.0)
    )

    image, label = dataset[0]
    torch.testing.assert_close(image, sample, msg="Apply self.transform in __getitem__.")
    torch.testing.assert_close(
        label, torch.tensor(2), msg="Apply self.target_transform in __getitem__."
    )
    batch_images, batch_labels = next(iter(DataLoader(dataset, batch_size=2)))
    print("Batch:", batch_images.shape, "Labels:", batch_labels)
    assert batch_images.shape == (2, 1, 2, 3)
    assert batch_labels.shape == (2,)
    assert batch_labels.dtype == torch.long
    torch.testing.assert_close(batch_labels, torch.tensor([2, 1]))
    print("Transform checks passed.")
