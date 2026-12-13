"""Backprop baselines: one global loss whose gradient travels back through every layer.

Two networks are trained this way. The MLP matches the Forward-Forward network layer for layer.
The ConvNet is a single NoProp block without its label input, so it shows what the block
architecture reaches when it is trained end to end.
"""

import torch
import torch.nn.functional as F
from torch import nn

from nobackprop.data import N_CLASSES, Splits
from nobackprop.utils import EpochTimer, batches, evaluate


class MLP(nn.Module):
    def __init__(self, hidden: tuple[int, ...] = (1000, 1000, 1000), n_in: int = 784):
        super().__init__()
        sizes = (n_in, *hidden)
        self.hidden = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        )
        self.out = nn.Linear(sizes[-1], N_CLASSES)

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Hidden activations after the ReLU, one tensor per layer."""
        z, hs = x.flatten(1), []
        for layer in self.hidden:
            z = F.relu(layer(z))
            hs.append(z)
        return hs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.features(x)[-1])


def image_encoder(width: int) -> nn.Sequential:
    """The convolutional image path shared by the ConvNet control and every NoProp block."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 28 -> 14
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14 -> 7
        nn.Flatten(), nn.Linear(32 * 7 * 7, width), nn.BatchNorm1d(width),
    )  # fmt: skip


class ConvNet(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.image_path = image_encoder(width)
        self.fuse = nn.Sequential(nn.Linear(width, width), nn.BatchNorm1d(width), nn.ReLU())
        self.out = nn.Linear(width, N_CLASSES)

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [self.fuse(self.image_path(x))]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.features(x)[-1])


def train_backprop(
    net: nn.Module,
    data: Splits,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    batch_size: int,
    log=print,
) -> tuple[list[float], EpochTimer]:
    """Train `net` with cross-entropy. Returns validation accuracy per epoch and the timer."""
    timer, val_curve = EpochTimer(data.device), []
    for epoch in range(epochs):
        net.train()
        with timer:
            for idx in batches(len(data.x_train), batch_size, data.device):
                loss = F.cross_entropy(net(data.x_train[idx]), data.y_train[idx])
                optimizer.zero_grad()
                loss.backward()  # one loss, sent back through all layers
                optimizer.step()
        net.eval()
        val_curve.append(evaluate(lambda x: net(x).argmax(1), data.x_val, data.y_val))
        log(f"  epoch {epoch + 1}: val acc {val_curve[-1]:.4f}  ({timer.seconds[-1]:.1f} s)")
    return val_curve, timer
