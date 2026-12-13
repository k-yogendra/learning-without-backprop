import torch
import torch.nn.functional as F

from nobackprop.analysis import class_separation, layer_analysis, retained_bytes, ridge_probe
from nobackprop.backprop import MLP
from nobackprop.data import synthetic_splits


def clusters(spread: float, n_per_class: int = 40, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(10).repeat_interleave(n_per_class)
    centres = torch.eye(10) * 5
    return centres[y] + spread * torch.randn(len(y), 10, generator=g), y


def test_ridge_probe_solves_a_linearly_separable_problem():
    z, y = clusters(spread=0.3)
    z_eval, y_eval = clusters(spread=0.3, seed=1)
    assert ridge_probe(z, y, z_eval, y_eval) > 0.99


def test_ridge_probe_is_at_chance_on_noise():
    g = torch.Generator().manual_seed(0)
    z, y = torch.randn(2000, 20, generator=g), torch.randint(0, 10, (2000,), generator=g)
    assert ridge_probe(z[:1000], y[:1000], z[1000:], y[1000:]) < 0.2


def test_class_separation_is_larger_for_tighter_clusters():
    tight, y = clusters(spread=0.2)
    loose, _ = clusters(spread=2.0)
    assert class_separation(tight, y) > class_separation(loose, y)


def test_layer_analysis_returns_one_row_per_layer():
    data = synthetic_splits()
    net = MLP(hidden=(16, 16))
    rows = layer_analysis(net.features, data, n_fit=256)
    assert len(rows) == 2
    assert set(rows[0]) == {"probe_acc", "separation", "sparsity"}


def test_retained_bytes_counts_the_input_and_every_hidden_layer_of_an_mlp():
    """Backprop through an MLP must hold the input and all hidden activations, and not much more."""
    batch, hidden = 8, (100, 100, 100)
    net = MLP(hidden)
    loss = F.cross_entropy(net(torch.rand(batch, 1, 28, 28)), torch.randint(0, 10, (batch,)))
    activations = batch * (784 + sum(hidden)) * 4  # float32
    measured = retained_bytes(loss)
    assert activations <= measured <= activations * 1.05


def test_retained_bytes_grows_with_depth_under_backprop():
    x, y = torch.rand(8, 1, 28, 28), torch.randint(0, 10, (8,))
    shallow = retained_bytes(F.cross_entropy(MLP((64,))(x), y))
    deep = retained_bytes(F.cross_entropy(MLP((64, 64, 64, 64))(x), y))
    assert deep > shallow
