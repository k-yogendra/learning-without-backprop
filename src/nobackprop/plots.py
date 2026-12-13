"""Draws every figure of the report from results.json and figure_data.npz.

Colour follows the model in every figure. Backprop references are grey or black and dashed.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from nobackprop.forward_forward import GOODNESS_NAMES, threshold  # noqa: E402
from nobackprop.noprop import NoiseSchedule  # noqa: E402
from nobackprop.summary import (  # noqa: E402
    BLUE,
    GRAY,
    INK,
    MODELS,
    ORANGE,
    RED,
    Model,
    mean_sd,
    memory_kb,
    per_seed,
    per_seed_layers,
    relative_time,
)

GRID = "#e4e4e4"
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", [BLUE, "#ececec", RED])
BLOCK_RAMP = LinearSegmentedColormap.from_list("light_to_dark_blue", ["#b9d6f6", "#0c3f7f"])


def use_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": GRAY,
            "axes.edgecolor": "#b5b5b5",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 2,
            "lines.markersize": 6,
        }
    )


def _line(ax, x, values, m: Model, label=None):
    """Mean over seeds with a band of one standard deviation. `values` is [seed, x]."""
    mean, sd = values.mean(0), values.std(0, ddof=1) if len(values) > 1 else 0 * values[0]
    ax.plot(
        x,
        mean,
        color=m.color,
        marker=m.marker,
        ls="--" if m.dashed else "-",
        markeredgecolor="white",
        markeredgewidth=1,
        label=label or m.label,
    )
    ax.fill_between(x, mean - sd, mean + sd, color=m.color, alpha=0.15, lw=0)


def _save(fig, out_dir: Path, name: str) -> Path:
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_inputs(arrays, out_dir: Path) -> Path:
    y_true, y_wrong = arrays["input_labels"]
    titles = [
        f"Positive (label {y_true})",
        f"Negative (label {y_wrong})",
        "Neutral (0.1 in all ten)",
        "Hybrid negative",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.6))
    for ax, image, title in zip(axes, arrays["input_examples"], titles, strict=True):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=9, fontweight="normal", loc="center")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    return _save(fig, out_dir, "ff_inputs.png")


def plot_goodness(arrays, results, out_dir: Path) -> Path:
    hidden = results["settings"]["hidden"]
    fig, axes = plt.subplots(3, len(hidden), figsize=(10.5, 7))
    for r, name in enumerate(GOODNESS_NAMES):
        pos, neg = arrays[f"goodness_pos_{name}"], arrays[f"goodness_neg_{name}"]
        for i, width in enumerate(hidden):
            ax = axes[r, i]
            bins = np.linspace(min(pos[i].min(), neg[i].min()), max(pos[i].max(), neg[i].max()), 60)
            ax.hist(pos[i], bins, color=BLUE, alpha=0.75, label="Positive (true label)")
            ax.hist(neg[i], bins, color=ORANGE, alpha=0.75, label="Negative (wrong label)")
            ax.axvline(threshold(name, width), color=INK, ls="--", lw=1.2, label="Threshold")
            ax.set_title(f"{name}, layer {i + 1}")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            if i == 0:
                ax.set_ylabel("Validation images")
            if r == 2:
                ax.set_xlabel("Goodness")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    return _save(fig, out_dir, "ff_goodness.png")


def plot_schedule(results, out_dir: Path) -> Path:
    s = results["settings"]
    schedule = NoiseSchedule(s["n_blocks"], s["eta"])
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3))
    axes[0].plot(schedule.alpha_bar.numpy(), color=RED, marker="o", markeredgecolor="white")
    axes[0].set_title("Share of clean label in the state")
    axes[0].set_xlabel("Step t")
    axes[1].semilogy(
        range(1, s["n_blocks"] + 1),
        schedule.loss_weight.numpy(),
        color=RED,
        marker="o",
        markeredgecolor="white",
    )
    axes[1].set_title("Loss weight of block t")
    axes[1].set_xlabel("Block t")
    fig.tight_layout()
    return _save(fig, out_dir, "noprop_schedule.png")


def plot_noprop(arrays, results, out_dir: Path) -> Path:
    s = results["settings"]
    n_blocks, noprop = s["n_blocks"], MODELS[-1]
    blocks = np.arange(1, n_blocks + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    alone = Model("noprop", "Label input is pure noise", GRAY, "o", True, "")
    _line(axes[0], blocks, per_seed(results, "noprop", "acc_alone") * 100, alone)
    _line(
        axes[0], blocks, per_seed(results, "noprop", "acc_chain") * 100, noprop, "Inside the chain"
    )
    axes[0].set_title("Accuracy of each block's own prediction (%)")
    axes[0].set_xlabel("Block t")
    axes[0].set_xticks(blocks)
    axes[0].legend(loc="lower left")

    errors = per_seed(results, "noprop", "block_errors").mean(0)  # [epoch, block]
    epochs = np.arange(1, len(errors) + 1)
    for t in range(n_blocks):
        axes[1].plot(epochs, errors[:, t], color=BLOCK_RAMP(t / (n_blocks - 1)), lw=1.6)
    for t in (0, n_blocks - 1):
        axes[1].annotate(
            f"Block {t + 1}",
            (epochs[-1], errors[-1, t]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
        )
    axes[1].set_yscale("log")
    axes[1].set_title("Denoising error per block (log scale)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_xlim(1, epochs[-1] + 1.6)

    states = arrays["chain_states"]
    image = axes[2].imshow(states.T, aspect="auto", cmap=DIVERGING, vmin=-1.5, vmax=1.5)
    axes[2].set_title(f"State along the chain, an image of class {arrays['chain_true_class']}")
    axes[2].set_xlabel("Step t (0 = noise)")
    axes[2].set_ylabel("Class dimension")
    axes[2].set_yticks(range(states.shape[1]))
    axes[2].grid(False)
    fig.colorbar(image, ax=axes[2], pad=0.02)
    fig.tight_layout()
    return _save(fig, out_dir, "noprop_chain.png")


def plot_training(results, out_dir: Path) -> Path:
    epochs = np.arange(1, results["settings"]["epochs"] + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, group, title in zip(
        axes,
        (MODELS[:4], MODELS[4:]),
        ("Fully connected networks", "Convolutional networks"),
        strict=True,
    ):
        for m in group:
            _line(ax, epochs, per_seed(results, m.key, "val_curve") * 100, m)
        ax.set_title(f"{title}, validation accuracy (%)")
        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs)
        ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, out_dir, "training_curves.png")


def plot_depth(results, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    panels = (
        ("probe_acc", "Linear probe accuracy (%)", 100),
        ("separation", "Class separation", 1),
    )
    for ax, (field, title, scale) in zip(axes, panels, strict=True):
        for m in MODELS:
            if m.key == "bp_cnn":  # one feature layer, drawn as a reference line
                value = per_seed_layers(results, m.key, field).mean() * scale
                ax.axhline(value, color=m.color, ls=":", lw=1.6, label=m.label)
                continue
            values = per_seed_layers(results, m.key, field) * scale
            _line(ax, np.arange(1, values.shape[1] + 1), values, m)
        ax.set_title(title)
        ax.set_xlabel("Layer (fully connected) or block (NoProp)")
        ax.set_xticks(range(1, results["settings"]["n_blocks"] + 1))
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, out_dir, "depth.png")


def plot_comparison(results, out_dir: Path) -> Path:
    order = MODELS[::-1]  # first model on top
    rows = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), sharey=True)

    for row, m in zip(rows, order, strict=True):
        acc = per_seed(results, m.key, "test_acc") * 100
        mean, sd = mean_sd(acc)
        axes[0].scatter(acc, np.full_like(acc, row), s=14, color=m.color, alpha=0.35, lw=0)
        axes[0].errorbar(
            mean, row, xerr=sd, fmt=m.marker, color=m.color, ms=8, mec="white", mew=1.2, capsize=3
        )
        axes[0].annotate(
            f"{mean:.2f}", (mean + sd, row), xytext=(8, 0), textcoords="offset points", va="center"
        )
        t_mean, t_sd = mean_sd(relative_time(results, m.key))
        kb = memory_kb(results, m.key)
        for ax, value, err in ((axes[1], t_mean, t_sd), (axes[2], kb, None)):
            ax.barh(row, value, xerr=err, height=0.55, color=m.color, error_kw={"ecolor": GRAY})
            ax.annotate(
                f"{value:.1f}",
                (value + (err or 0), row),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
            )

    axes[0].set_title("Test accuracy (%)")
    axes[1].set_title("Time per epoch (backprop MLP = 1)")
    axes[2].set_title("Held for one backward pass (kB per image)")
    axes[0].set_yticks(rows, [m.label for m in order])
    axes[0].tick_params(axis="y", colors=INK, length=0)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    lo, hi = axes[0].get_xlim()
    axes[0].set_xlim(lo, hi + 0.14 * (hi - lo))  # room for the value labels
    for ax in axes:
        ax.grid(axis="y", visible=False)
    for ax in axes[1:]:
        ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
        ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    return _save(fig, out_dir, "comparison.png")


def make_figures(results: dict, arrays, out_dir: str | Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_style()
    return [
        plot_inputs(arrays, out_dir),
        plot_goodness(arrays, results, out_dir),
        plot_schedule(results, out_dir),
        plot_noprop(arrays, results, out_dir),
        plot_training(results, out_dir),
        plot_depth(results, out_dir),
        plot_comparison(results, out_dir),
    ]
