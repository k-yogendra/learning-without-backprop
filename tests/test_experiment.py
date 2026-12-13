import json

import numpy as np

from nobackprop.config import Config
from nobackprop.data import synthetic_splits
from nobackprop.experiment import measure_memory, run_experiment
from nobackprop.plots import make_figures
from nobackprop.summary import MODELS, get, summary_markdown

TINY = Config(epochs=1, hidden=(32, 32, 32), n_blocks=3, block_width=16, n_probe_fit=256)


def test_local_rules_hold_less_than_the_end_to_end_chain():
    mem = measure_memory(TINY, batch=8)
    assert mem["noprop"] < mem["noprop_chain_end_to_end"]
    assert len(mem["ff_per_layer"]) == 3


def test_whole_pipeline_on_synthetic_data(tmp_path):
    """Train, save, reload, tabulate and plot, end to end, in a few seconds on the CPU."""
    data = synthetic_splits()
    run_experiment(TINY, data, seeds=[0, 1], out_dir=tmp_path, log=lambda *_: None)

    results = json.loads((tmp_path / "results.json").read_text())
    assert set(results["runs"]) == {"0", "1"}
    for m in MODELS:
        run = get(results["runs"]["0"], m.key)
        assert 0.0 <= run["test_acc"] <= 1.0
        assert len(run["val_curve"]) == 1
    assert len(results["runs"]["0"]["noprop"]["acc_alone"]) == 3

    table = summary_markdown(results)
    assert all(m.label in table for m in MODELS)

    arrays = np.load(tmp_path / "figure_data.npz")
    paths = make_figures(results, arrays, tmp_path / "figures")
    assert len(paths) == 7 and all(p.exists() and p.stat().st_size > 0 for p in paths)
