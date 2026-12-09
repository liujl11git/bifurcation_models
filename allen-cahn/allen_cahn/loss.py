"""The paper's relative L2 supervised loss."""

import torch


class LpLoss:
    def __init__(self, size_average=True):
        self.size_average = size_average

    def __call__(self, x, y):
        differences = torch.norm(x.reshape(len(x), -1) - y.reshape(len(y), -1), 2, 1)
        targets = torch.norm(y.reshape(len(y), -1), 2, 1)
        relative = differences / targets
        return relative.mean() if self.size_average else relative.sum()
