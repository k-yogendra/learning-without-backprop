import torch

from nobackprop.forward_forward import (
    GOODNESS_NAMES,
    FFNet,
    ff_loss,
    ff_predict,
    ff_train_step,
    make_goodness,
    overlay_label,
    overlay_neutral,
    rms_normalize,
    threshold,
    wrong_labels,
)


def test_wrong_labels_never_equal_the_true_label():
    y = torch.randint(0, 10, (20_000,))
    wrong = wrong_labels(y)
    assert (wrong != y).all()
    assert wrong.min() >= 0 and wrong.max() <= 9


def test_overlay_label_writes_a_one_hot_code_and_keeps_the_rest():
    x = torch.rand(5, 784)
    y = torch.tensor([0, 3, 9, 3, 7])
    out = overlay_label(x, y)
    assert torch.equal(out[:, :10], torch.eye(10)[y])
    assert torch.equal(out[:, 10:], x[:, 10:])
    assert not torch.equal(out, x), "the input must not be changed in place"


def test_overlay_neutral_is_the_same_for_every_class():
    out = overlay_neutral(torch.rand(4, 784))
    assert torch.allclose(out[:, :10], torch.full((4, 10), 0.1))


def test_rms_normalize_gives_unit_root_mean_square():
    h = torch.randn(8, 50) * 7
    rms = rms_normalize(h).pow(2).mean(1).sqrt()
    assert torch.allclose(rms, torch.ones(8), atol=1e-5)


def test_loss_is_low_when_positives_are_above_and_negatives_below_threshold():
    good = ff_loss(torch.tensor([20.0]), torch.tensor([0.0]), theta=10.0)
    bad = ff_loss(torch.tensor([0.0]), torch.tensor([20.0]), theta=10.0)
    assert good < 0.01 < bad


def test_negated_goodness_has_a_negated_threshold():
    h = torch.rand(3, 6)
    assert torch.allclose(make_goodness("neg_sum_sq")(h), -make_goodness("sum_sq")(h))
    assert threshold("neg_sum_sq", 6) == -threshold("sum_sq", 6)


def test_a_layer_loss_reaches_only_that_layer():
    """The property that makes the rule local: no gradient crosses a layer boundary."""
    net = FFNet(hidden=(32, 32, 32))
    hs = net(torch.rand(16, 784))
    for i, h in enumerate(hs):
        net.zero_grad()
        (h**2).sum().backward()
        for j, layer in enumerate(net.layers):
            has_grad = layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
            assert has_grad == (i == j)


def test_train_step_updates_every_layer_and_predict_returns_labels():
    torch.manual_seed(0)
    net = FFNet(hidden=(32, 32))
    before = [layer.weight.clone() for layer in net.layers]
    opts = [torch.optim.Adam(layer.parameters(), lr=1e-2) for layer in net.layers]
    goodness = make_goodness("sum_sq")
    x, y = torch.rand(16, 784), torch.randint(0, 10, (16,))
    losses = ff_train_step(net, opts, goodness, [32.0, 32.0], x, y)
    assert len(losses) == 2
    assert all(
        not torch.equal(b, layer.weight) for b, layer in zip(before, net.layers, strict=True)
    )
    pred = ff_predict(net, x.view(16, 1, 28, 28), goodness)
    assert pred.shape == (16,) and pred.min() >= 0 and pred.max() <= 9


def test_all_goodness_functions_return_one_value_per_sample():
    h = torch.rand(7, 12)
    for name in GOODNESS_NAMES:
        assert make_goodness(name)(h).shape == (7,)
