"""NoProp in discrete time (Li, Teh and Pascanu, 2025) for MNIST.

A chain z_0 -> z_1 -> ... -> z_T starts as Gaussian noise and ends as the clean label vector.
Block t receives the image and the noisy label z_{t-1} and predicts the clean label. In training
the noisy label is sampled from a closed formula, so a block never needs another block's output
and no gradient passes between blocks.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nobackprop.backprop import image_encoder
from nobackprop.data import N_CLASSES, Splits
from nobackprop.utils import EpochTimer, accuracy, batches, evaluate


class NoiseSchedule:
    """Cosine schedule. alpha_bar[t] is the share of clean label in z_t.

    It rises from about 0 at t = 0 (pure noise) to about 1 at t = T (clean label).
    """

    def __init__(self, n_steps: int = 10, eta: float = 0.1, s: float = 0.008):
        self.n_steps = n_steps
        t = torch.arange(n_steps + 1, dtype=torch.float64)
        alpha_bar = torch.cos(((n_steps - t) / n_steps + s) / (1 + s) * math.pi / 2) ** 2
        self.alpha_bar = alpha_bar.clamp(1e-4, 0.9999)
        snr = self.alpha_bar / (1 - self.alpha_bar)
        # Weight of block t's loss, stored at index t - 1.
        self.loss_weight = n_steps / (2 * eta) * (snr[1:] - snr[:-1])

    def add_noise(self, u: torch.Tensor, t: int) -> torch.Tensor:
        """Sample z_t given the clean label vector u."""
        ab = self.alpha_bar[t].item()
        return math.sqrt(ab) * u + math.sqrt(1 - ab) * torch.randn_like(u)

    def posterior(self, t: int) -> tuple[float, float, float]:
        """Coefficients (a, b, c) of the step z_t = a * u_hat + b * z_{t-1} + sqrt(c) * noise."""
        ab_t, ab_prev = self.alpha_bar[t].item(), self.alpha_bar[t - 1].item()
        alpha = ab_prev / ab_t
        a = math.sqrt(ab_t) * (1 - alpha) / (1 - ab_prev)
        b = math.sqrt(alpha) * (1 - ab_t) / (1 - ab_prev)
        c = (1 - ab_t) * (1 - alpha) / (1 - ab_prev)
        return a, b, c


class NoPropBlock(nn.Module):
    """A small CNN reads the image, a small MLP reads the noisy label, and the two are fused."""

    def __init__(self, width: int = 128):
        super().__init__()
        self.image_path = image_encoder(width)
        self.label_path = nn.Sequential(
            nn.Linear(N_CLASSES, width), nn.BatchNorm1d(width), nn.ReLU()
        )
        self.fuse = nn.Sequential(nn.Linear(2 * width, width), nn.BatchNorm1d(width), nn.ReLU())
        self.out = nn.Linear(width, N_CLASSES)

    def forward(self, x_img: torch.Tensor, z_prev: torch.Tensor):
        """Returns (logits, u_hat, hidden). u_hat is the block's guess of the clean label vector.

        The class embeddings are the one-hot vectors, so u_hat = softmax(logits) is a point in
        their convex hull, as in the paper.
        """
        hidden = self.fuse(torch.cat([self.image_path(x_img), self.label_path(z_prev)], 1))
        logits = self.out(hidden)
        return logits, F.softmax(logits, 1), hidden


class NoProp(nn.Module):
    """T independent blocks plus a linear read-out of the final state z_T."""

    def __init__(self, n_blocks: int = 10, eta: float = 0.1, width: int = 128):
        super().__init__()
        self.schedule = NoiseSchedule(n_blocks, eta)
        self.blocks = nn.ModuleList(NoPropBlock(width) for _ in range(n_blocks))
        self.readout = nn.Linear(N_CLASSES, N_CLASSES)

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    @torch.no_grad()
    def chain(self, x: torch.Tensor, stochastic: bool = True):
        """Run the denoising chain from noise. Returns all states, block logits and features."""
        self.eval()
        z = torch.randn(len(x), N_CLASSES, device=x.device)
        states, logits_all, hidden_all = [z], [], []
        for t in range(1, self.n_blocks + 1):
            logits, u_hat, hidden = self.blocks[t - 1](x, z)
            a, b, c = self.schedule.posterior(t)
            z = a * u_hat + b * z
            if stochastic:
                z = z + math.sqrt(c) * torch.randn_like(z)
            states.append(z)
            logits_all.append(logits)
            hidden_all.append(hidden)
        return states, logits_all, hidden_all

    def predict(self, x: torch.Tensor, stochastic: bool = True) -> torch.Tensor:
        states, _, _ = self.chain(x, stochastic)
        return self.readout(states[-1]).argmax(1)

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Hidden features of every block inside the deterministic chain."""
        return self.chain(x, stochastic=False)[2]


def noprop_train_step(
    model: NoProp,
    block_optimizers: list[torch.optim.Optimizer],
    readout_optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
) -> list[float]:
    """One update of every block and of the read-out. Returns each block's unweighted error.

    Each block gets its own noisy label, its own forward pass and its own backward pass.
    """
    schedule = model.schedule
    u = F.one_hot(y, N_CLASSES).float()
    errors = []
    for t in range(1, model.n_blocks + 1):
        z_prev = schedule.add_noise(u, t - 1)
        _, u_hat, _ = model.blocks[t - 1](x, z_prev)
        mse = ((u_hat - u) ** 2).sum(1).mean()
        loss = schedule.loss_weight[t - 1].item() * mse
        block_optimizers[t - 1].zero_grad()
        loss.backward()  # stays inside block t
        block_optimizers[t - 1].step()
        errors.append(mse.item())
    # The read-out learns to classify a sample of the final state z_T.
    loss_out = F.cross_entropy(model.readout(schedule.add_noise(u, schedule.n_steps)), y)
    readout_optimizer.zero_grad()
    loss_out.backward()
    readout_optimizer.step()
    return errors


@torch.no_grad()
def per_block_accuracy(model: NoProp, x: torch.Tensor, y: torch.Tensor):
    """Accuracy of each block's own logits, fed pure noise and fed its proper input in the chain."""
    _, logits_chain, _ = model.chain(x)
    in_chain = [accuracy(lg.argmax(1), y) for lg in logits_chain]
    alone = []
    for block in model.blocks:
        logits, _, _ = block(x, torch.randn(len(x), N_CLASSES, device=x.device))
        alone.append(accuracy(logits.argmax(1), y))
    return alone, in_chain


def train_noprop(
    model: NoProp,
    data: Splits,
    epochs: int,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    readout_lr: float = 1e-2,
    log=print,
) -> tuple[list[float], np.ndarray, EpochTimer]:
    """Train with one AdamW optimiser per block.

    Returns validation accuracy per epoch, the denoising error per epoch and block, and the timer.
    """
    block_optimizers = [
        torch.optim.AdamW(b.parameters(), lr=lr, weight_decay=weight_decay) for b in model.blocks
    ]
    readout_optimizer = torch.optim.AdamW(
        model.readout.parameters(), lr=readout_lr, weight_decay=weight_decay
    )
    timer, val_curve, block_errors = EpochTimer(data.device), [], []
    for epoch in range(epochs):
        model.train()
        epoch_errors, steps = np.zeros(model.n_blocks), 0
        with timer:
            for idx in batches(len(data.x_train), batch_size, data.device):
                epoch_errors += noprop_train_step(
                    model, block_optimizers, readout_optimizer, data.x_train[idx], data.y_train[idx]
                )
                steps += 1
        block_errors.append(epoch_errors / steps)
        val_curve.append(evaluate(model.predict, data.x_val, data.y_val))
        log(f"  epoch {epoch + 1}: val acc {val_curve[-1]:.4f}  ({timer.seconds[-1]:.1f} s)")
    return val_curve, np.array(block_errors), timer
