# Learning without backprop

[![CI](https://github.com/k-yogendra/learning-without-backprop/actions/workflows/ci.yml/badge.svg)](https://github.com/k-yogendra/learning-without-backprop/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Two ways to train a neural network without sending a gradient through the whole network, built
from scratch in PyTorch and measured against backprop baselines of matched size.

- Forward-Forward ([Hinton, 2022](https://arxiv.org/abs/2212.13345)). Every layer learns on its
  own to tell real data from fake data.
- NoProp ([Li, Teh and Pascanu, 2025](https://arxiv.org/abs/2503.24322)). Every block learns on
  its own to remove noise from a noisy copy of the label.

The full write-up is in [docs/report.md](docs/report.md).

## Results

Five seeds per model, ten epochs each, on MNIST. Values are the mean ± standard deviation over
seeds.

| Model | Trained independently | Parameters | Test accuracy (%) | Time per epoch (backprop MLP = 1) | Held for backward pass (kB per image) |
|---|---|---:|---:|---:|---:|
| Backprop MLP | 1 network | 2.80 M | 98.04 ± 0.08 | 1.0 | 14.8 |
| Forward-Forward, `sum_sq` | 3 layers | 2.79 M | 96.50 ± 0.20 | 3.2 ± 0.2 | 15.6 |
| Forward-Forward, `neg_sum_sq` | 3 layers | 2.79 M | 96.83 ± 0.14 | 3.3 ± 0.2 | 15.6 |
| Forward-Forward, `sparse` | 3 layers | 2.79 M | 96.86 ± 0.31 | 3.6 ± 0.3 | 15.6 |
| Backprop CNN | 1 network | 0.22 M | 98.81 ± 0.13 | 1.3 ± 0.1 | 133.9 |
| NoProp, noisy chain | 10 blocks | 2.42 M | 98.83 ± 0.06 | 28.4 ± 2.0 | 135.5 |
| NoProp, deterministic chain | 10 blocks | 2.42 M | 99.24 ± 0.07 | same model | same model |

![Accuracy, time and memory of all models](results/figures/comparison.png)

What the numbers say.

- Forward-Forward is 1.2 to 1.5 points below a backprop MLP with the same layers, in all five
  seeds. Which goodness function it uses changes the result by about 0.3 points.
- NoProp matches a backprop CNN built from one of its own blocks, and beats it by 0.4 points when
  the sampling noise is left out at test time. Its lead over the MLP comes mostly from the
  convolutional blocks.
- Neither rule builds a feature hierarchy. Forward-Forward layers do not get easier to read with
  depth, and the last NoProp blocks mostly copy their label input.
- Local training holds one unit in memory at a time. One NoProp block holds 9.8 times less than
  the same ten blocks trained end to end. A three-layer Forward-Forward network saves nothing,
  because it stores a positive and a negative pass.
- Local training costs time. Forward-Forward takes about 3 times and NoProp about 28 times as long
  per epoch as the backprop MLP.

![Inside the NoProp chain](results/figures/noprop_chain.png)

Early NoProp blocks classify the image on their own. Late blocks receive an almost clean label in
training and learn to pass it on (left). At test time the chain turns noise into a one-hot label
(right).

All numbers come from [results/results.json](results/results.json). The tables in
[results/summary.md](results/summary.md) and every figure are generated from that file.

## How the two rules work

| | Backprop | Forward-Forward | NoProp |
|---|---|---|---|
| Objective | One loss at the output | One goodness loss per layer | One denoising loss per block |
| What crosses a layer boundary in training | Activations forward, gradients backward | Activations forward | Nothing |
| Optimisers | 1 | 1 per layer | 1 per block |
| Inference | 1 pass | 1 pass per candidate label | 1 pass per block |

In Forward-Forward the label is written into the first ten pixels of the image. In the paper's
version a layer should be active for an image with its true label and quiet for the same image
with a wrong label. Its
output is normalised and detached before the next layer sees it, so no gradient crosses layers.

In NoProp block t receives the image and a noisy label and predicts the clean label. In training
the noisy label comes from a closed formula, so the blocks never exchange anything. At test time
the blocks are chained and turn pure noise into a label step by step.

## Quick start

The project uses [uv](https://docs.astral.sh/uv/). MNIST is downloaded on the first run.

```bash
git clone https://github.com/k-yogendra/learning-without-backprop.git
cd learning-without-backprop
uv sync
```

Run the tests, which need no data and no GPU.

```bash
uv run pytest
```

Train every model for five seeds and write the numbers, tables and figures to `results/`.

```bash
uv run nobackprop train
```

Run a quick single-seed check.

```bash
uv run nobackprop train --seeds 0 --epochs 2 --out results_quick
```

Redraw the figures and tables from the saved results without training.

```bash
uv run nobackprop figures
```

With pip instead of uv, `pip install -e .` installs the same `nobackprop` command.

## Use it as a library

```python
from nobackprop.data import load_splits
from nobackprop.forward_forward import FFNet, ff_predict, make_goodness, train_ff
from nobackprop.utils import evaluate, pick_device

data = load_splits("data", pick_device())
net = FFNet(hidden=(1000, 1000, 1000)).to(data.device)
train_ff(net, data, goodness_name="neg_sum_sq", epochs=10)

goodness = make_goodness("neg_sum_sq")
print(evaluate(lambda x: ff_predict(net, x, goodness), data.x_test, data.y_test))
```

## Layout

```text
src/nobackprop/
  forward_forward.py   label overlay, goodness functions, layer-local training, inference
  noprop.py            noise schedule, block, independent block training, denoising chain
  backprop.py          the MLP and CNN baselines
  analysis.py          linear probe, class separation, memory held by autograd
  experiment.py        runs every model and seed and writes results.json
  summary.py           builds the result tables from results.json
  plots.py             draws every figure from the saved results
  cli.py               the nobackprop command
tests/                 unit tests of the properties that make the rules local
results/               results.json, summary.md and the figures in the report
docs/report.md         the full write-up
```

## What the tests check

The tests run on the CPU in a few seconds on synthetic data.

- A Forward-Forward layer's loss produces a gradient in that layer and in no other.
- A NoProp block's loss produces a gradient in that block and in no other.
- Negative labels never equal the true label.
- The denoising step reproduces the forward noise process when the prediction is exact.
- Backprop through an MLP holds the input and every hidden layer in memory, measured from the
  autograd graph.
- The whole pipeline runs end to end, from training to figures.

## References

1. G. Hinton. The Forward-Forward Algorithm: Some Preliminary Investigations. arXiv:2212.13345, 2022.
2. Q. Li, Y. W. Teh and R. Pascanu. NoProp: Training Neural Networks without Full
   Back-propagation or Full Forward-propagation. arXiv:2503.24322, 2025.
3. A. Shah and V. Tripathi. In Search of Goodness: Large Scale Benchmarking of Goodness Functions
   for the Forward-Forward Algorithm. arXiv:2511.18567, 2025.

## License

MIT. See [LICENSE](LICENSE).
