"""MNIST as plain tensors on the training device, with a fixed train/validation split.

The whole dataset fits on the device, so batches are index slices and no DataLoader is needed.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

N_CLASSES = 10


@dataclass
class Splits:
    """Images are float tensors [N, 1, 28, 28] in [0, 1]. Labels are int64 [N]."""

    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor

    @property
    def device(self) -> torch.device:
        return self.x_train.device


def load_mnist(root: str | Path, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one official MNIST split. It is downloaded on first use and cached as a tensor file."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cache = root / f"mnist_{'train' if train else 'test'}.pt"
    if not cache.exists():
        from torchvision.datasets import MNIST

        ds = MNIST(str(root), train=train, download=True)
        torch.save({"x": ds.data.unsqueeze(1), "y": ds.targets}, cache)
    d = torch.load(cache)
    return d["x"].float() / 255.0, d["y"].long()


def load_splits(
    root: str | Path = "data",
    device: torch.device | str = "cpu",
    n_train: int = 55_000,
    split_seed: int = 0,
) -> Splits:
    """Split the 60,000 official training images into train and validation with a fixed permutation.

    The official 10,000 test images are kept apart and are only used for the final numbers.
    """
    x_all, y_all = load_mnist(root, train=True)
    x_test, y_test = load_mnist(root, train=False)
    perm = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(split_seed))
    train_idx, val_idx = perm[:n_train], perm[n_train:]
    return Splits(
        x_all[train_idx].to(device),
        y_all[train_idx].to(device),
        x_all[val_idx].to(device),
        y_all[val_idx].to(device),
        x_test.to(device),
        y_test.to(device),
    )


def synthetic_splits(
    n_train: int = 512, n_val: int = 128, n_test: int = 128, seed: int = 0
) -> Splits:
    """Small random stand-in for MNIST with the same shapes, for tests that must not download.

    Each class has its own fixed pattern plus noise, so a model can learn something from it.
    """
    g = torch.Generator().manual_seed(seed)
    patterns = torch.rand(N_CLASSES, 1, 28, 28, generator=g)

    def make(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.randint(0, N_CLASSES, (n,), generator=g)
        x = (0.7 * patterns[y] + 0.3 * torch.rand(n, 1, 28, 28, generator=g)).clamp(0, 1)
        return x, y

    return Splits(*make(n_train), *make(n_val), *make(n_test))
