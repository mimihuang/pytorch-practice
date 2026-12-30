"""Define the model shared by training and inference."""

from torch import nn


def build_model() -> nn.Module | None:
    ''' TODO 3: Return an nn.Sequential with Flatten, Linear, ReLU, and Linear.
     Flatten each image to 784 features, then use 128 hidden units and 10 output scores.
    '''
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
