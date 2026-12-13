"""Runs the whole comparison: every model, every seed, the same data and the same measurements.

The output is one JSON file with every reported number, plus a small array file with the raw
values behind the figures that need a trained model.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nobackprop.analysis import layer_analysis, retained_bytes
from nobackprop.backprop import MLP, ConvNet, train_backprop
from nobackprop.config import Config
from nobackprop.data import N_CLASSES, Splits
from nobackprop.forward_forward import (
    GOODNESS_NAMES,
    FFNet,
    ff_features,
    ff_loss,
    ff_predict,
    hybrid_images,
    make_goodness,
    overlay_label,
    overlay_neutral,
    pos_neg_goodness,
    rms_normalize,
    threshold,
    train_ff,
    wrong_labels,
)
from nobackprop.noprop import NoProp, per_block_accuracy, train_noprop
from nobackprop.utils import count_params, evaluate, seed_everything


def run_seed(seed: int, cfg: Config, data: Splits, log=print) -> tuple[dict, dict]:
    """Train and analyse every model once. Returns (numbers, raw arrays for the figures)."""
    device, out, arrays = data.device, {}, {}

    def test_acc(predict) -> float:
        return evaluate(predict, data.x_test, data.y_test)

    # Backprop MLP, the same layers as the Forward-Forward network.
    log(f"[seed {seed}] backprop MLP")
    seed_everything(seed)
    mlp = MLP(cfg.hidden).to(device)
    opt = torch.optim.Adam(mlp.parameters(), lr=cfg.mlp_lr)
    curve, timer = train_backprop(mlp, data, opt, cfg.epochs, cfg.mlp_batch, log)
    out["bp_mlp"] = {
        "test_acc": test_acc(lambda x: mlp(x).argmax(1)),
        "val_curve": curve,
        "params": count_params(mlp),
        "s_per_epoch": timer.mean,
        "layers": layer_analysis(mlp.features, data, cfg.n_probe_fit),
    }

    # Backprop CNN, one NoProp block without the label input, trained end to end.
    log(f"[seed {seed}] backprop CNN")
    seed_everything(seed)
    cnn = ConvNet(cfg.block_width).to(device)
    opt = torch.optim.AdamW(cnn.parameters(), lr=cfg.block_lr, weight_decay=cfg.block_weight_decay)
    curve, timer = train_backprop(cnn, data, opt, cfg.epochs, cfg.block_batch, log)
    out["bp_cnn"] = {
        "test_acc": test_acc(lambda x: cnn(x).argmax(1)),
        "val_curve": curve,
        "params": count_params(cnn),
        "s_per_epoch": timer.mean,
        "layers": layer_analysis(cnn.features, data, cfg.n_probe_fit),
    }

    # Forward-Forward, once per goodness function.
    out["ff"] = {}
    for name in GOODNESS_NAMES:
        log(f"[seed {seed}] Forward-Forward, goodness = {name}")
        seed_everything(seed)
        net = FFNet(cfg.hidden).to(device)
        goodness = make_goodness(name, cfg.sparse_lambda)
        curve, timer = train_ff(
            net, data, name, cfg.epochs, cfg.mlp_batch, cfg.mlp_lr, cfg.sparse_lambda, log
        )
        out["ff"][name] = {
            "test_acc": test_acc(lambda x, n=net, g=goodness: ff_predict(n, x, g)),
            "val_curve": curve,
            "per_layer_val": [
                evaluate(
                    lambda x, n=net, g=goodness, i=i: ff_predict(n, x, g, layers=[i]),
                    data.x_val,
                    data.y_val,
                )
                for i in range(len(net.layers))
            ],
            "params": count_params(net),
            "s_per_epoch": timer.mean,
            "layers": layer_analysis(ff_features(net), data, cfg.n_probe_fit),
        }
        pos, neg = pos_neg_goodness(net, goodness, data.x_val, data.y_val)
        arrays[f"goodness_pos_{name}"] = torch.stack(pos).numpy()
        arrays[f"goodness_neg_{name}"] = torch.stack(neg).numpy()

    # NoProp.
    log(f"[seed {seed}] NoProp, T = {cfg.n_blocks}")
    seed_everything(seed)
    model = NoProp(cfg.n_blocks, cfg.eta, cfg.block_width).to(device)
    curve, block_errors, timer = train_noprop(
        model,
        data,
        cfg.epochs,
        cfg.block_batch,
        cfg.block_lr,
        cfg.block_weight_decay,
        cfg.readout_lr,
        log,
    )
    alone, in_chain = per_block_accuracy(model, data.x_val, data.y_val)
    out["noprop"] = {
        "test_acc": test_acc(model.predict),
        "test_acc_det": test_acc(lambda x: model.predict(x, stochastic=False)),
        "val_curve": curve,
        "acc_alone": alone,
        "acc_chain": in_chain,
        "block_errors": block_errors.tolist(),
        "params": count_params(model),
        "s_per_epoch": timer.mean,
        "layers": layer_analysis(model.features, data, cfg.n_probe_fit),
    }
    states, _, _ = model.chain(data.x_val[:1])
    arrays["chain_states"] = torch.stack(states)[:, 0].cpu().numpy()
    arrays["chain_true_class"] = np.array(data.y_val[0].item())

    # The four kinds of Forward-Forward input, for the illustration.
    x0, y0 = data.x_train[:1].flatten(1), data.y_train[:1]
    y_wrong = wrong_labels(y0)
    arrays["input_examples"] = (
        torch.cat(
            [
                overlay_label(x0, y0),
                overlay_label(x0, y_wrong),
                overlay_neutral(x0),
                hybrid_images(data.x_train[:2])[:1].flatten(1),
            ]
        )
        .view(4, 28, 28)
        .cpu()
        .numpy()
    )
    arrays["input_labels"] = np.array([y0.item(), y_wrong.item()])
    return out, arrays


def measure_memory(cfg: Config, batch: int = 32) -> dict:
    """Bytes per training image that autograd holds for one backward pass of each method.

    Measured on the CPU from the autograd graph, so it does not depend on the GPU or its allocator.
    """
    torch.manual_seed(0)
    x = torch.rand(batch, 1, 28, 28)
    y = torch.randint(0, N_CLASSES, (batch,))

    def per_image(loss: torch.Tensor) -> float:
        return retained_bytes(loss) / batch

    mlp = MLP(cfg.hidden)
    cnn = ConvNet(cfg.block_width)
    out = {
        "bp_mlp": per_image(F.cross_entropy(mlp(x), y)),
        "bp_cnn": per_image(F.cross_entropy(cnn(x), y)),
    }

    # Forward-Forward holds one layer at a time. Report the largest layer.
    net, goodness = FFNet(cfg.hidden), make_goodness("sum_sq")
    x_flat = x.flatten(1)
    z = rms_normalize(torch.cat([overlay_label(x_flat, y), overlay_label(x_flat, wrong_labels(y))]))
    per_layer = []
    for layer in net.layers:
        h = F.relu(layer(z))
        g = goodness(h)
        per_layer.append(per_image(ff_loss(g[:batch], g[batch:], threshold("sum_sq", len(h[0])))))
        z = rms_normalize(h).detach()
    out["ff"] = max(per_layer)
    out["ff_per_layer"] = per_layer

    # NoProp holds one block at a time.
    model = NoProp(cfg.n_blocks, cfg.eta, cfg.block_width)
    u = F.one_hot(y, N_CLASSES).float()
    _, u_hat, _ = model.blocks[0](x, model.schedule.add_noise(u, 0))
    out["noprop"] = per_image(((u_hat - u) ** 2).sum(1).mean())

    # The same chain of blocks, if one loss at the end were sent back through all of them.
    z = torch.randn(batch, N_CLASSES)
    for t in range(1, model.n_blocks + 1):
        _, u_hat, _ = model.blocks[t - 1](x, z)
        a, b, _ = model.schedule.posterior(t)
        z = a * u_hat + b * z
    out["noprop_chain_end_to_end"] = per_image(F.cross_entropy(model.readout(z), y))
    return out


def run_experiment(
    cfg: Config, data: Splits, seeds: list[int], out_dir: str | Path = "results", log=print
) -> dict:
    """Run every seed and write results.json and figure_data.npz into `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "settings": {
            **cfg.to_dict(),
            "seeds": list(seeds),
            "device": str(data.device),
            "torch": torch.__version__,
            "n_val": len(data.x_val),
            "n_test": len(data.x_test),
        },
        "memory_bytes_per_image": measure_memory(cfg),
        "runs": {},
    }
    for i, seed in enumerate(seeds):
        numbers, arrays = run_seed(seed, cfg, data, log)
        results["runs"][str(seed)] = numbers
        if i == 0:  # the illustrative figures use the first seed
            np.savez_compressed(out_dir / "figure_data.npz", **arrays)
        with open(out_dir / "results.json", "w") as f:  # rewritten after every seed
            json.dump(results, f, indent=1)
    return results
