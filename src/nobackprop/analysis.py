"""Measurements that are applied to every model in the same way.

Representation quality per layer (linear probe, class separation, sparsity) and the memory that
autograd has to hold for one backward pass.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F

from nobackprop.data import N_CLASSES, Splits
from nobackprop.utils import accuracy

FeatureFn = Callable[[torch.Tensor], list[torch.Tensor]]


def ridge_probe(z_fit, y_fit, z_eval, y_eval, lam: float = 1e-3) -> float:
    """Accuracy of a linear classifier fitted on frozen features in closed form.

    Ridge regression onto one-hot targets has no learning rate to tune, so every layer of every
    model gets exactly the same probe.
    """

    def with_bias(z):
        z = z.detach().cpu().double()
        return torch.cat([z, torch.ones(len(z), 1, dtype=torch.float64)], 1)

    zf, ze = with_bias(z_fit), with_bias(z_eval)
    targets = F.one_hot(y_fit.cpu(), N_CLASSES).double()
    gram = zf.T @ zf
    reg = lam * gram.diagonal().mean() * torch.eye(gram.shape[0], dtype=torch.float64)
    weights = torch.linalg.solve(gram + reg, zf.T @ targets)
    return accuracy((ze @ weights).argmax(1), y_eval.cpu())


def class_separation(z: torch.Tensor, y: torch.Tensor) -> float:
    """Mean distance between class centres over the mean distance of a sample to its own centre."""
    z, y = z.detach().float().cpu(), y.cpu()
    centres = torch.stack([z[y == c].mean(0) for c in range(N_CLASSES)])
    within = (z - centres[y]).norm(dim=1).mean()
    between = torch.pdist(centres).mean()
    return (between / within).item()


@torch.no_grad()
def layer_analysis(feature_fn: FeatureFn, data: Splits, n_fit: int = 10_000) -> list[dict]:
    """Probe accuracy, class separation and sparsity for every layer that `feature_fn` returns.

    Probes are fitted on the first `n_fit` training images and scored on the validation set.
    """
    fit_x, fit_y = data.x_train[:n_fit], data.y_train[:n_fit]
    rows = []
    for z_fit, z_eval in zip(feature_fn(fit_x), feature_fn(data.x_val), strict=True):
        rows.append(
            {
                "probe_acc": ridge_probe(z_fit, fit_y, z_eval, data.y_val),
                "separation": class_separation(z_eval, data.y_val),
                "sparsity": (z_eval == 0).float().mean().item(),
            }
        )
    return rows


def retained_bytes(loss: torch.Tensor) -> int:
    """Bytes of activations that autograd keeps alive so that `loss.backward()` can run.

    Walks the graph behind `loss` and adds up every saved tensor once, by its storage. Weights are
    left out, because they exist whether or not a backward pass is pending. Call this on the CPU
    after the forward pass and before the backward pass.
    """
    nodes, stack = [], [loss.grad_fn]
    seen = set()
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        nodes.append(node)
        stack.extend(parent for parent, _ in node.next_functions)

    def storage_of(t: torch.Tensor):
        return t.untyped_storage()

    weights = {storage_of(n.variable).data_ptr() for n in nodes if hasattr(n, "variable")}
    counted: dict[int, int] = {}
    for node in nodes:
        for name in dir(node):
            if not name.startswith("_saved_"):
                continue
            try:
                value = getattr(node, name)
            except RuntimeError:  # the graph has already been freed
                continue
            for t in value if isinstance(value, (tuple, list)) else (value,):
                if not torch.is_tensor(t):
                    continue
                storage = storage_of(t)
                if storage.data_ptr() not in weights:
                    counted[storage.data_ptr()] = storage.nbytes()
    return sum(counted.values())
