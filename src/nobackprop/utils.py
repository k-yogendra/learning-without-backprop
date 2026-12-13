"""Small helpers shared by the training loops: device choice, batching, timing, evaluation."""

import time
from collections.abc import Callable, Iterator

import numpy as np
import torch
from torch import nn


def pick_device(name: str | None = None) -> torch.device:
    """Use the named device, or the best one available (CUDA, then Apple MPS, then CPU)."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def batches(n: int, batch_size: int, device: torch.device) -> Iterator[torch.Tensor]:
    """Yield shuffled index tensors covering 0..n-1. The last partial batch is dropped."""
    idx = torch.randperm(n, device=device)
    for i in range(0, n - batch_size + 1, batch_size):
        yield idx[i : i + batch_size]


def sync(device: torch.device) -> None:
    """Wait for queued GPU work to finish, so that a timer measures the work and not the queue."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class EpochTimer:
    """Seconds per epoch for the training steps only. Evaluation is left out."""

    def __init__(self, device: torch.device):
        self.device = device
        self.seconds: list[float] = []

    def __enter__(self) -> "EpochTimer":
        sync(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        sync(self.device)
        self.seconds.append(time.perf_counter() - self._t0)

    @property
    def mean(self) -> float:
        return float(np.mean(self.seconds))


def accuracy(pred: torch.Tensor, y: torch.Tensor) -> float:
    return (pred == y).float().mean().item()


@torch.no_grad()
def evaluate(
    predict: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, y: torch.Tensor, chunk=1000
) -> float:
    """Accuracy of `predict` on (x, y), computed in chunks to bound memory."""
    preds = torch.cat([predict(x[i : i + chunk]) for i in range(0, len(x), chunk)])
    return accuracy(preds, y)


def count_params(*modules: nn.Module) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())
