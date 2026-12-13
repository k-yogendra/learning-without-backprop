# Learning without backprop

Forward-Forward and NoProp against matched backprop baselines on MNIST

Yogendra Kumar, December 2026

## Summary

Two learning rules that send no gradient through the whole network were implemented from scratch
and compared with backprop on MNIST, with five seeds per model and ten epochs of training.

- Forward-Forward reaches 96.5 to 96.9 % test accuracy. That is 1.2 to 1.5 points below a backprop
  MLP with the same layers (98.04 %), in all five seeds.
- The choice of goodness function matters little. Two alternatives are about 0.3 points ahead of
  the paper's sum of squares, each in four of five seeds.
- NoProp reaches 98.83 % with a noisy chain and 99.24 % with a deterministic chain. One of its
  blocks trained alone by backprop reaches 98.81 %. Most of NoProp's lead over the MLP therefore
  comes from its convolutional blocks and not from the learning rule.
- Neither rule builds a feature hierarchy. Forward-Forward layers do not become more linearly
  readable with depth. Late NoProp blocks mostly copy their label input.
- The local rules hold one unit in memory at a time. For NoProp this is 9.8 times less than the
  same chain trained end to end. For a three-layer Forward-Forward network it saves nothing.
- The price is time. Forward-Forward takes about 3 times and NoProp about 28 times as long per
  epoch as the backprop MLP.

## 1. Why look beyond backprop

Backprop trains a network with one error signal. The loss is computed at the output and its
gradient is sent back through every layer. This works very well, and it has three properties that
are costly in hardware and unlikely in a brain.

- Weight transport. The backward pass reuses the forward weights. A neuron has no access to the
  weights of the synapses downstream of it.
- Locking. No layer can update until the forward pass has reached the output and the backward
  pass has come back.
- Memory. Every layer's activations must be kept until the backward pass reaches that layer, so
  memory grows with depth.

Local learning rules give each layer or block its own objective, computed from what is available
at that layer. This study implements two of them from scratch and measures what they gain and what
they give up.

- Forward-Forward (Hinton, 2022) replaces the backward pass with a second forward pass on fake
  data. Each layer learns to tell real data from fake data.
- NoProp (Li, Teh and Pascanu, 2025) trains each block to remove noise from a noisy copy of the
  label. A block never needs another block's output during training.

## 2. Methods

### 2.1 Data and protocol

All models use MNIST with one fixed split of the 60,000 official training images into 55,000 for
training and 5,000 for validation. The 10,000 official test images are read once per trained
model, after training ends. Every model trains for 10 epochs with no augmentation. Each
configuration is run with five seeds, and tables give the mean and the standard deviation over
seeds. The seed sets the initial weights, the batch order and all sampled noise. The split is the
same for every seed.

### 2.2 Backprop baselines

Two networks are trained with cross-entropy and ordinary backprop.

- The MLP has layers 784 → 1000 → 1000 → 1000 → 10 with ReLU. It is trained with Adam at a
  learning rate of 0.001 and a batch size of 100. It is the reference for Forward-Forward, which
  uses the same three hidden layers.
- The CNN is a single NoProp block without the label input. It is trained with the block's own
  optimiser settings. It shows what the block architecture reaches on its own, so that NoProp is
  not credited for the advantage that convolutions have over an MLP on images.

### 2.3 Forward-Forward

The label is written into the image. The first ten pixels are replaced by a one-hot code of the
label. A positive example is an image with its correct label. A negative example is the same image
with a random wrong label. A neutral example has 0.1 in all ten label pixels and is used whenever
features should not depend on a label.

![The four kinds of Forward-Forward input](../results/figures/ff_inputs.png)

*Figure 1. A positive, a negative and a neutral input, and a hybrid image of the kind the paper
uses as unsupervised negative data. The label sits in the first ten pixels of the top row. The
experiments use the label negatives.*

Each layer has a goodness $G$, a single number computed from its activities $h$. The layer is
trained with the logistic loss

$$\mathcal{L} = \mathrm{softplus}(\theta - G_{\text{pos}}) + \mathrm{softplus}(G_{\text{neg}} - \theta)$$

where the threshold $\theta$ equals the layer width. Three goodness functions are compared.

| Name | Goodness | Meaning |
|---|---|---|
| `sum_sq` | $\sum_i h_i^2$ | Real data should excite the layer. This is the paper's choice. |
| `neg_sum_sq` | $-\sum_i h_i^2$ | Real data should leave the layer quiet. |
| `sparse` | $\sum_i h_i^2 - 0.5 \sum_i \lvert h_i \rvert$ | Real data should excite few units strongly. |

Before a layer's activity is passed on, it is scaled to unit root mean square and detached from
the autograd graph. The scaling hides the goodness of the layer below, which would otherwise be
readable from the length of the vector. The detaching is what makes the rule local. Each layer has
its own Adam optimiser, and a unit test checks that a layer's loss produces no gradient in any
other layer.

To classify an image the network runs once per candidate label and picks the label with the
largest goodness summed over layers 2 and 3, as in the paper.

### 2.4 NoProp

The label $y$ is a one-hot vector $u_y$. A chain of states $z_0, z_1, \dots, z_T$ with $T = 10$
starts as Gaussian noise and ends as the clean label. Block $t$ receives the image and the noisy
state $z_{t-1}$ and predicts $u_y$. In training the noisy state is sampled directly as

$$z_{t-1} = \sqrt{\bar\alpha_{t-1}}\,u_y + \sqrt{1 - \bar\alpha_{t-1}}\,\epsilon$$

so block $t$ needs nothing from any other block. The share of clean label $\bar\alpha_t$ follows a
cosine schedule that rises from about 0 at $t = 0$ to about 1 at $t = T$. The loss of block $t$ is
the squared error of its prediction, weighted by the change in signal-to-noise ratio across the
step, as in the paper.

![NoProp noise schedule and loss weights](../results/figures/noprop_schedule.png)

*Figure 2. Left, the share of clean label in the state at each step. Right, the weight on each
block's loss.*

A block has a small CNN for the image (two 3×3 convolutions with 16 and 32 channels, each followed
by max pooling, then a 128-unit layer) and a small MLP for the noisy label. Their outputs are
joined and mapped to ten logits. The block's prediction is the softmax of the logits, which is a
point in the convex hull of the class vectors. Each block has 0.24 M parameters and its own AdamW
optimiser. A linear read-out is trained to classify the final state.

At test time the chain starts from noise. Each step combines the block's prediction with the
previous state using the posterior coefficients of the paper's Eq. 3. Two variants are reported,
one that adds the posterior noise at every step and one that leaves it out.

### 2.5 Measurements

- Test accuracy, once per trained model.
- Linear probe accuracy per layer. A ridge classifier is fitted in closed form on frozen features
  of 10,000 training images and scored on the validation set. It has no learning rate, so every
  layer of every model gets the same probe.
- Class separation per layer, the mean distance between class centres divided by the mean distance
  of a sample to its own centre.
- Memory held for one backward pass. After a forward pass the autograd graph is walked and the
  sizes of all saved tensors are added up, leaving out the weights. This is done on the CPU for
  the largest unit that a method sends one gradient through. That is the whole network for
  backprop, one layer for Forward-Forward and one block for NoProp.
- Training time per epoch, for the training steps only.

## 3. Results

All numbers are means over five seeds, with the standard deviation after the ± sign. They come
from [`results/results.json`](../results/results.json), and the tables are copied from the
generated [`results/summary.md`](../results/summary.md).

### 3.1 Accuracy and cost

| Model | Trained independently | Parameters | Test accuracy (%) | Time per epoch (backprop MLP = 1) | Held for backward pass (kB per image) |
|---|---|---:|---:|---:|---:|
| Backprop MLP | 1 network | 2.80 M | 98.04 ± 0.08 | 1.0 | 14.8 |
| Forward-Forward, `sum_sq` | 3 layers | 2.79 M | 96.50 ± 0.20 | 3.2 ± 0.2 | 15.6 |
| Forward-Forward, `neg_sum_sq` | 3 layers | 2.79 M | 96.83 ± 0.14 | 3.3 ± 0.2 | 15.6 |
| Forward-Forward, `sparse` | 3 layers | 2.79 M | 96.86 ± 0.31 | 3.6 ± 0.3 | 15.6 |
| Backprop CNN | 1 network | 0.22 M | 98.81 ± 0.13 | 1.3 ± 0.1 | 133.9 |
| NoProp, noisy chain | 10 blocks | 2.42 M | 98.83 ± 0.06 | 28.4 ± 2.0 | 135.5 |
| NoProp, deterministic chain | 10 blocks | 2.42 M | 99.24 ± 0.07 | same model | same model |

*Table 1. Test accuracy, training time and memory. The time column is the ratio to the backprop
MLP within the same run. The memory column is what autograd holds for one backward pass of the
largest unit that is trained as a whole.*

![Accuracy, time and memory of all models](../results/figures/comparison.png)

*Figure 3. Left, test accuracy with one faint point per seed and the mean with its standard
deviation. Middle, training time per epoch relative to the backprop MLP. Right, memory held for
one backward pass.*

Forward-Forward is below the backprop MLP in every seed and for every goodness function. The gap
is 1.54 ± 0.26 points for `sum_sq`, 1.21 ± 0.09 for `neg_sum_sq` and 1.18 ± 0.33 for `sparse`.

NoProp with the noisy chain is level with the backprop CNN. The paired difference is
+0.02 ± 0.14 points, and NoProp is ahead in two of five seeds. With the deterministic chain it is
ahead by 0.43 ± 0.10 points in all five seeds. NoProp uses ten blocks for this, so it has eleven
times the parameters of the CNN and takes about 23 times as long per epoch.

![Validation accuracy during training](../results/figures/training_curves.png)

*Figure 4. Validation accuracy per epoch. Bands show one standard deviation over seeds. The two
panels have different vertical scales.*

Forward-Forward is still improving after ten epochs, while the backprop MLP has levelled off
(Figure 4). The paper trains for 60 epochs. NoProp starts below the backprop CNN and reaches it by
epoch 10.

### 3.2 Forward-Forward

![Goodness of positive and negative data per layer](../results/figures/ff_goodness.png)

*Figure 5. Goodness of validation images with their true label and with a wrong label, per layer
and goodness function, for seed 0. The dashed line is the threshold.*

Every goodness function separates positive from negative data in every layer (Figure 5). For
seed 0, between 93 and 99 % of the images fall on the correct side of the threshold, depending on
the layer and the function. The layer objective is therefore easy to meet. What limits accuracy is
what the layers learn about the digit while meeting it.

| Model | Probe accuracy (%) | Class separation | Zero activities (%) | Layer alone (%) |
|---|---|---|---|---|
| Backprop MLP | 97.3 / 98.2 / 98.2 | 1.00 / 2.11 / 3.17 | 92 / 83 / 82 | n/a |
| Forward-Forward, `sum_sq` | 97.0 / 96.6 / 96.6 | 0.87 / 1.43 / 2.31 | 82 / 92 / 84 | 96.4 / 96.3 / 95.1 |
| Forward-Forward, `neg_sum_sq` | 96.7 / 97.0 / 97.1 | 1.02 / 1.95 / 2.16 | 76 / 89 / 82 | 96.4 / 96.7 / 96.1 |
| Forward-Forward, `sparse` | 97.0 / 97.0 / 96.5 | 0.88 / 1.31 / 2.52 | 81 / 88 / 85 | 96.3 / 96.5 / 95.8 |

*Table 2. Measures for layers 1 / 2 / 3 on the validation set. Features are taken on neutral
inputs. "Layer alone" is the accuracy when only that layer's goodness is used to classify.*

- With backprop the probe accuracy rises from 97.3 to 98.2 % between layers 1 and 3. With the
  paper's `sum_sq` it falls from 97.0 to 96.6 %, and the third layer is the weakest classifier on
  its own.
- `neg_sum_sq` is the only variant whose probe accuracy rises with depth, and only by 0.4 points.
- `neg_sum_sq` and `sparse` are ahead of `sum_sq` on test accuracy by 0.33 ± 0.28 and
  0.36 ± 0.36 points, each in four of five seeds. With five seeds this is a hint, not a result.
- The `sparse` goodness did not make the code sparser. About the same share of activities is zero
  as with `sum_sq`.
- Class separation grows with depth for all variants and stays below backprop at layer 3.

### 3.3 NoProp

![Inside the NoProp chain](../results/figures/noprop_chain.png)

*Figure 6. Left, validation accuracy of each block's own prediction when its label input is pure
noise and when it sits inside the chain. Middle, denoising error of each block during training,
from block 1 (light) to block 10 (dark). Right, the state along the chain for one image, from
noise at step 0 to a clean one-hot vector at step 10.*

| Block | Alone (%) | In chain (%) | Probe accuracy (%) | Class separation |
|---:|---:|---:|---:|---:|
| 1 | 98.7 | 98.8 | 98.8 | 2.93 |
| 2 | 98.7 | 98.8 | 98.7 | 2.95 |
| 3 | 99.0 | 99.0 | 98.9 | 2.92 |
| 4 | 98.7 | 98.8 | 98.8 | 2.97 |
| 5 | 98.6 | 98.7 | 98.8 | 3.01 |
| 6 | 98.4 | 98.7 | 98.9 | 3.10 |
| 7 | 97.7 | 98.8 | 99.1 | 3.25 |
| 8 | 92.8 | 98.8 | 99.2 | 3.75 |
| 9 | 62.9 | 98.8 | 99.2 | 5.00 |
| 10 | 16.4 | 98.7 | 99.2 | 8.43 |

*Table 3. Per block, on the validation set. "Alone" feeds the block pure noise as its label input.
"In chain" feeds it the state passed down the noisy chain. The backprop CNN has a probe accuracy of
98.8 % and a class separation of 2.75.*

- Blocks 1 to 7 are complete classifiers on their own, at 97.7 % or more from pure noise. Their
  label input carries little signal, so they must read the image.
- Blocks 9 and 10 fall to 62.9 and 16.4 % on their own. Their label input is almost clean in
  training, so they learn to pass it on. Their denoising error is the lowest from the first epoch
  (Figure 6, middle).
- Inside the chain every block is at about 98.8 %. The early blocks settle the class and the late
  blocks keep it.
- Class separation in the hidden features grows from 2.9 to 8.4 in the last blocks, because the
  label enters those features almost directly.
- Leaving out the sampling noise at test time adds 0.41 ± 0.07 points in all five seeds.

### 3.4 Representations across depth

![Probe accuracy and class separation against depth](../results/figures/depth.png)

*Figure 7. Linear probe accuracy and class separation per layer or block. The dotted line is the
backprop CNN, which has one feature layer.*

Figure 7 puts the three rules side by side. Backprop shows the familiar hierarchy, where each
layer is easier to read than the one below. Forward-Forward layers are all about equally readable.
NoProp blocks start at the level of the backprop CNN, and the rise at the end reflects the label
input and not better image features.

## 4. Discussion

### 4.1 What the local rules buy

Memory is the clearest gain, and it depends on depth. Backprop holds every layer until the
backward pass returns. A local rule holds one unit.

- One NoProp block holds 135.5 kB per image. The same ten blocks trained end to end with one loss
  hold 1,327 kB, which is 9.8 times more.
- A Forward-Forward layer holds 15.6 kB per image, slightly more than the whole three-layer
  backprop MLP at 14.8 kB. Forward-Forward runs a positive and a negative pass, so it stores each
  layer twice. By this count it starts to save memory from the fourth hidden layer of this width.

The second gain is independence. Forward-Forward layers exchange only forward activations.
NoProp blocks exchange nothing during training, so they could be trained on separate machines and
put together afterwards. This study trains them in one process and does not test that.

The costs are time and inference passes. Forward-Forward processes every image twice in training
and needs one pass per candidate label at test time. NoProp trains every block on every batch.

### 4.2 Depth means different things

In a backprop network depth means abstraction. In Forward-Forward every layer solves the same
real-or-fake task on a normalised copy of the layer below, so the layers behave like similar
detectors stacked on each other. This is why the paper sums the goodness of several layers. In
NoProp depth means refinement steps. All blocks solve the same denoising task at different noise
levels. The early ones classify the image and the late ones pass the label on.

This also explains where NoProp's accuracy comes from. A single block trained by backprop is as
accurate as the noisy chain. The chain adds 0.4 points only when its sampling noise is removed, and
it needs ten blocks to do so.

### 4.3 Biological plausibility

| Constraint | Backprop | Forward-Forward | NoProp |
|---|---|---|---|
| Needs the forward weights on the way back | Yes | No | Not between blocks, yes inside a block |
| A layer waits for the rest of the network | Yes | No | No |
| Each unit has its own objective | No | Yes, goodness | Yes, denoising error |
| Extra phase or signal | A backward pass | A pass on negative data | The clean label at every block |

Forward-Forward removes weight transport and locking for the whole network. It needs the label
inside the input and a source of negative data. NoProp removes all traffic between blocks, but
each block still runs backprop inside and needs the clean label as its target. Neither is a model
of the cortex. Both show that a global error signal is not needed to train a good classifier at
this scale.

## 5. Limitations

- One dataset, small networks and ten epochs. The papers report 98.64 % for Forward-Forward with
  four layers of 2000 units after 60 epochs, and 99.47 % for NoProp with larger blocks after
  100 epochs.
- No hyperparameter was tuned. All models use the settings in
  [`config.py`](../src/nobackprop/config.py).
- Forward-Forward uses random wrong labels as negatives. The paper also describes harder
  negatives that are chosen by the model, which are not used here.
- Five seeds give a rough standard deviation. Differences of a few tenths of a point between
  goodness functions are not settled.
- The laptop was running other jobs during training. Times are therefore given as ratios within a
  run, and the raw seconds in `results/summary.md` are higher than on an idle machine.
- The memory figure is the activations that autograd holds, measured on the CPU. It is not the
  peak memory of the process.

## 6. Reproducing

```bash
uv sync
uv run pytest                # 24 tests on the CPU, no data needed
uv run nobackprop train      # all models, five seeds, writes results/
uv run nobackprop figures    # redraws figures and tables from results/results.json
```

The run above used PyTorch 2.15 on an Apple-silicon laptop with the MPS backend. Results on other
hardware will differ in the last digits.

## References

1. G. Hinton. The Forward-Forward Algorithm: Some Preliminary Investigations. arXiv:2212.13345, 2022.
2. Q. Li, Y. W. Teh and R. Pascanu. NoProp: Training Neural Networks without Full
   Back-propagation or Full Forward-propagation. arXiv:2503.24322, 2025.
3. A. Shah and V. Tripathi. In Search of Goodness: Large Scale Benchmarking of Goodness Functions
   for the Forward-Forward Algorithm. arXiv:2511.18567, 2025.
