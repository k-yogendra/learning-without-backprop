import math

import torch

from nobackprop.noprop import NoiseSchedule, NoProp, NoPropBlock, noprop_train_step


def test_schedule_goes_from_noise_to_clean_label():
    s = NoiseSchedule(10)
    assert (s.alpha_bar[1:] > s.alpha_bar[:-1]).all()
    assert s.alpha_bar[0] < 0.01 and s.alpha_bar[-1] > 0.99
    assert (s.loss_weight > 0).all()


def test_posterior_step_reproduces_the_forward_marginal():
    """If u_hat is exact and z_{t-1} follows q(z_{t-1} | u), then z_t must follow q(z_t | u)."""
    s = NoiseSchedule(10)
    for t in range(1, 11):
        a, b, c = s.posterior(t)
        ab_t, ab_prev = s.alpha_bar[t].item(), s.alpha_bar[t - 1].item()
        assert math.isclose(a + b * math.sqrt(ab_prev), math.sqrt(ab_t), rel_tol=1e-9)
        assert math.isclose(b**2 * (1 - ab_prev) + c, 1 - ab_t, rel_tol=1e-9)


def test_add_noise_matches_the_schedule():
    torch.manual_seed(0)
    s = NoiseSchedule(10)
    u = torch.ones(200_000, 1)
    z = s.add_noise(u, 4)
    ab = s.alpha_bar[4].item()
    assert abs(z.mean().item() - math.sqrt(ab)) < 0.01
    assert abs(z.var().item() - (1 - ab)) < 0.01


def test_block_prediction_lies_in_the_convex_hull_of_the_class_vectors():
    block = NoPropBlock(width=16)
    logits, u_hat, hidden = block(torch.rand(4, 1, 28, 28), torch.randn(4, 10))
    assert logits.shape == (4, 10) and hidden.shape == (4, 16)
    assert (u_hat >= 0).all() and torch.allclose(u_hat.sum(1), torch.ones(4), atol=1e-5)


def test_a_block_loss_reaches_only_that_block():
    model = NoProp(n_blocks=3, width=16)
    x, u = torch.rand(8, 1, 28, 28), torch.eye(10)[torch.randint(0, 10, (8,))]
    _, u_hat, _ = model.blocks[1](x, model.schedule.add_noise(u, 1))
    ((u_hat - u) ** 2).sum().backward()
    for i, block in enumerate(model.blocks):
        grads = [p.grad for p in block.parameters()]
        assert all(g is not None for g in grads) == (i == 1)
        assert all(g is None for g in grads) == (i != 1)


def test_train_step_and_chain_shapes():
    torch.manual_seed(0)
    model = NoProp(n_blocks=3, width=16)
    block_opts = [torch.optim.AdamW(b.parameters(), lr=1e-3) for b in model.blocks]
    readout_opt = torch.optim.AdamW(model.readout.parameters(), lr=1e-2)
    x, y = torch.rand(8, 1, 28, 28), torch.randint(0, 10, (8,))
    model.train()
    errors = noprop_train_step(model, block_opts, readout_opt, x, y)
    assert len(errors) == 3 and all(e >= 0 for e in errors)
    states, logits, hidden = model.chain(x)
    assert len(states) == 4 and len(logits) == 3 and len(hidden) == 3
    assert model.predict(x).shape == (8,)


def test_deterministic_chain_depends_only_on_the_starting_noise():
    model = NoProp(n_blocks=3, width=16)
    x = torch.rand(8, 1, 28, 28)
    torch.manual_seed(1)
    first = model.chain(x, stochastic=False)[0][-1]
    torch.manual_seed(1)
    second = model.chain(x, stochastic=False)[0][-1]
    assert torch.equal(first, second)
