"""Command line entry point.

nobackprop train     train every model for every seed and write results/results.json
nobackprop figures   redraw the figures and the summary tables from the saved results
"""

import argparse
import json
from pathlib import Path

import numpy as np

from nobackprop.config import Config


def _figures(out_dir: Path) -> None:
    from nobackprop.plots import make_figures
    from nobackprop.summary import write_summary

    results = json.loads((out_dir / "results.json").read_text())
    arrays = np.load(out_dir / "figure_data.npz")
    for path in make_figures(results, arrays, out_dir / "figures"):
        print("wrote", path)
    print("wrote", write_summary(results, out_dir))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="nobackprop", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train and analyse every model")
    train.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    train.add_argument("--epochs", type=int, default=Config.epochs)
    train.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    train.add_argument("--data", default="data", help="folder for the MNIST download")
    train.add_argument("--out", default="results", help="folder for results and figures")

    figures = sub.add_parser("figures", help="redraw figures and tables from saved results")
    figures.add_argument("--out", default="results")

    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    if args.command == "train":
        from nobackprop.data import load_splits
        from nobackprop.experiment import run_experiment
        from nobackprop.utils import pick_device

        cfg = Config(epochs=args.epochs)
        device = pick_device(args.device)
        print(f"device: {device}")
        data = load_splits(args.data, device, cfg.n_train, cfg.split_seed)
        run_experiment(cfg, data, args.seeds, out_dir)
    _figures(out_dir)


if __name__ == "__main__":
    main()
