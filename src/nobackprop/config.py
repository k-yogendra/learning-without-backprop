"""Settings shared by every model in the comparison."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Config:
    # Training budget, the same for every model.
    epochs: int = 10
    n_train: int = 55_000  # the remaining 5,000 training images are the validation set
    split_seed: int = 0  # fixes the train/validation split for every run

    # Fully connected networks (backprop MLP and Forward-Forward).
    hidden: tuple[int, ...] = (1000, 1000, 1000)
    mlp_batch: int = 100
    mlp_lr: float = 1e-3
    sparse_lambda: float = 0.5  # weight of the L1 term in the "sparse" goodness

    # NoProp and the convolutional backprop control, which share one block design.
    n_blocks: int = 10  # T, the number of denoising steps
    eta: float = 0.1  # the paper's loss-weight hyperparameter
    block_width: int = 128
    block_batch: int = 128
    block_lr: float = 1e-3
    block_weight_decay: float = 1e-3
    readout_lr: float = 1e-2

    # Representation analysis.
    n_probe_fit: int = 10_000  # training images used to fit the linear probes

    def to_dict(self) -> dict:
        return asdict(self)
