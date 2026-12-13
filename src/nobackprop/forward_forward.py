"""The Forward-Forward algorithm (Hinton, 2022) for supervised MNIST.

Every layer has its own objective. It should give a high "goodness" to positive data, an image
carrying its correct label, and a low goodness to negative data, the same image carrying a wrong
label. No gradient crosses a layer boundary.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from nobackprop.data import N_CLASSES, Splits
from nobackprop.utils import EpochTimer, batches, evaluate

Goodness = Callable[[torch.Tensor], torch.Tensor]


# --- Inputs: the label is written into the first ten pixels of the image -------------------------


def overlay_label(x_flat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Replace the first ten pixels of each flattened image by a one-hot code of `y`."""
    x = x_flat.clone()
    x[:, :N_CLASSES] = 0.0
    x[torch.arange(len(x), device=x.device), y] = 1.0
    return x


def overlay_neutral(x_flat: torch.Tensor) -> torch.Tensor:
    """Put 0.1 into all ten label pixels, so the input says nothing about its class."""
    x = x_flat.clone()
    x[:, :N_CLASSES] = 0.1
    return x


def wrong_labels(y: torch.Tensor) -> torch.Tensor:
    """A random label for each sample that is guaranteed to differ from `y`."""
    return (y + torch.randint(1, N_CLASSES, y.shape, device=y.device)) % N_CLASSES


def hybrid_images(x_img: torch.Tensor) -> torch.Tensor:
    """Unsupervised negatives from the paper's section 3.2: two images blended by a blobby mask.

    Shown for illustration. The experiments train with the supervised label negatives.
    """
    mask = (torch.rand(len(x_img), 1, 28, 28, device=x_img.device) > 0.5).float()
    for _ in range(4):  # repeated 3x3 blurring turns pixel noise into large blobs
        mask = F.avg_pool2d(mask, 3, stride=1, padding=1)
    mask = (mask > 0.5).float()
    other = x_img[torch.randperm(len(x_img), device=x_img.device)]
    return x_img * mask + other * (1 - mask)


# --- Goodness functions and the layer loss -------------------------------------------------------


def make_goodness(name: str, sparse_lambda: float = 0.5) -> Goodness:
    """The three goodness functions that are compared.

    sum_sq      sum of squared activities, as in the paper
    neg_sum_sq  its negative, so positive data should make the layer quiet
    sparse      sum of squares minus an L1 penalty, which favours activity in few units
    """
    if name == "sum_sq":
        return lambda h: (h**2).sum(1)
    if name == "neg_sum_sq":
        return lambda h: -(h**2).sum(1)
    if name == "sparse":
        return lambda h: (h**2).sum(1) - sparse_lambda * h.abs().sum(1)
    raise ValueError(f"unknown goodness function: {name}")


GOODNESS_NAMES = ("sum_sq", "neg_sum_sq", "sparse")


def threshold(name: str, width: int) -> float:
    """The threshold is the layer width, so 'good' means a mean squared activity above 1."""
    return -float(width) if name == "neg_sum_sq" else float(width)


def ff_loss(g_pos: torch.Tensor, g_neg: torch.Tensor, theta: float) -> torch.Tensor:
    """Logistic loss that pushes positive goodness above theta and negative goodness below it."""
    return F.softplus(theta - g_pos).mean() + F.softplus(g_neg - theta).mean()


def rms_normalize(h: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Scale each activity vector to unit root mean square.

    The next layer then sees only the direction of the vector. Without this it could read the
    goodness of the layer below from the vector's length and learn nothing new.
    """
    return h / (h.pow(2).mean(1, keepdim=True).sqrt() + eps)


# --- Network, training and inference -------------------------------------------------------------


class FFNet(nn.Module):
    def __init__(self, hidden: tuple[int, ...] = (1000, 1000, 1000), n_in: int = 784):
        super().__init__()
        sizes = (n_in, *hidden)
        self.layers = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        )

    def forward(self, x_flat: torch.Tensor) -> list[torch.Tensor]:
        """Activities of every layer. Each layer receives a normalised, detached input."""
        z, hs = rms_normalize(x_flat), []
        for layer in self.layers:
            h = F.relu(layer(z))
            hs.append(h)
            z = rms_normalize(h).detach()  # the gradient stops here
        return hs


def ff_train_step(
    net: FFNet,
    optimizers: list[torch.optim.Optimizer],
    goodness: Goodness,
    thetas: list[float],
    x_flat: torch.Tensor,
    y: torch.Tensor,
) -> list[float]:
    """One local update of every layer. Returns the loss of each layer.

    The layers are updated one after the other on the way up. A layer's graph is released before
    the next layer runs, so only one layer's activations are ever held for a backward pass.
    """
    n = len(x_flat)
    x_pos = overlay_label(x_flat, y)
    x_neg = overlay_label(x_flat, wrong_labels(y))
    z = rms_normalize(torch.cat([x_pos, x_neg]))
    losses = []
    for layer, opt, theta in zip(net.layers, optimizers, thetas, strict=True):
        h = F.relu(layer(z))
        g = goodness(h)
        loss = ff_loss(g[:n], g[n:], theta)
        opt.zero_grad()
        loss.backward()  # reaches this layer's weights only
        opt.step()
        losses.append(loss.item())
        z = rms_normalize(h).detach()
    return losses


@torch.no_grad()
def ff_scores(net: FFNet, x: torch.Tensor, goodness: Goodness) -> torch.Tensor:
    """Goodness of every layer for every candidate label, as a tensor [N, n_layers, 10]."""
    x = x.flatten(1)
    scores = torch.zeros(len(x), len(net.layers), N_CLASSES, device=x.device)
    for c in range(N_CLASSES):
        label = torch.full((len(x),), c, device=x.device)
        for i, h in enumerate(net(overlay_label(x, label))):
            scores[:, i, c] = goodness(h)
    return scores


def ff_predict(net: FFNet, x: torch.Tensor, goodness: Goodness, layers=None) -> torch.Tensor:
    """Try all ten labels and return the one with the largest goodness summed over `layers`.

    By default the first layer is skipped, as in the paper.
    """
    layers = list(range(1, len(net.layers))) if layers is None else layers
    return ff_scores(net, x, goodness)[:, layers, :].sum(1).argmax(1)


def ff_features(net: FFNet):
    """Layer activities on neutral inputs, which carry no label information."""
    return lambda x: net(overlay_neutral(x.flatten(1)))


@torch.no_grad()
def pos_neg_goodness(net: FFNet, goodness: Goodness, x: torch.Tensor, y: torch.Tensor):
    """Per-layer goodness of inputs with the true label and of inputs with a wrong label."""
    x = x.flatten(1)
    pos = [goodness(h).cpu() for h in net(overlay_label(x, y))]
    neg = [goodness(h).cpu() for h in net(overlay_label(x, wrong_labels(y)))]
    return pos, neg


def train_ff(
    net: FFNet,
    data: Splits,
    goodness_name: str,
    epochs: int,
    batch_size: int = 100,
    lr: float = 1e-3,
    sparse_lambda: float = 0.5,
    log=print,
) -> tuple[list[float], EpochTimer]:
    """Train every layer with its own Adam optimiser. Returns validation accuracy per epoch."""
    goodness = make_goodness(goodness_name, sparse_lambda)
    optimizers = [torch.optim.Adam(layer.parameters(), lr=lr) for layer in net.layers]
    thetas = [threshold(goodness_name, layer.out_features) for layer in net.layers]
    timer, val_curve = EpochTimer(data.device), []
    for epoch in range(epochs):
        with timer:
            for idx in batches(len(data.x_train), batch_size, data.device):
                x, y = data.x_train[idx].flatten(1), data.y_train[idx]
                ff_train_step(net, optimizers, goodness, thetas, x, y)
        acc = evaluate(lambda x: ff_predict(net, x, goodness), data.x_val, data.y_val)
        val_curve.append(acc)
        log(f"  epoch {epoch + 1}: val acc {acc:.4f}  ({timer.seconds[-1]:.1f} s)")
    return val_curve, timer
