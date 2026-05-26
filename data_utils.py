"""
data_utils.py
=============
Dataset loading helpers shared across all three search modes.

Public API
----------
  get_dataset_stats(dataset)       → (mean, std) tuples for normalisation
  load_dataset(dataset, data_root) → (train_ds, test_ds)
  build_init_pool(dataset, pool_size, data_root)
      → (x_pool: FloatTensor, y_pool: LongTensor)
  sample_init_x(pool_x, pool_y, target_labels, seed)
      → FloatTensor (N, *input_shape)  matched to target_labels
  denormalise(x, dataset)  → numpy HWC in [0,1] for display
"""

from __future__ import annotations
import random
from typing import Optional, Tuple

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset


# ──────────────────────────────────────────────────────────────────────────────
# Dataset metadata
# ──────────────────────────────────────────────────────────────────────────────

_STATS = {
    "mnist":   ((0.1307,),                  (0.3081,)),
    "cifar10": ((0.4914, 0.4822, 0.4465),   (0.2470, 0.2435, 0.2616)),
}

_INPUT_SHAPE = {
    "mnist":   (1, 28, 28),
    "cifar10": (3, 32, 32),
}

_NUM_CLASSES = {
    "mnist":   10,
    "cifar10": 10,
}

_CLASS_NAMES = {
    "mnist":   [str(i) for i in range(10)],
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer",
                "dog", "frog", "horse", "ship", "truck"],
}


def get_dataset_stats(dataset: str) -> Tuple[tuple, tuple]:
    return _STATS[dataset]


def get_input_shape(dataset: str) -> Tuple[int, ...]:
    return _INPUT_SHAPE[dataset]


def get_num_classes(dataset: str) -> int:
    return _NUM_CLASSES[dataset]


def get_class_names(dataset: str):
    return _CLASS_NAMES[dataset]


# ──────────────────────────────────────────────────────────────────────────────
# Dataset loading
# ──────────────────────────────────────────────────────────────────────────────

def load_dataset(dataset: str, data_root: str = "./data", train: bool = True):
    """Return a torchvision dataset (with std normalisation transform)."""
    mean, std = _STATS[dataset]
    if dataset == "mnist":
        tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        cls = torchvision.datasets.MNIST
    elif dataset == "cifar10":
        if train:
            tf = T.Compose([
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])
        else:
            tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        cls = torchvision.datasets.CIFAR10
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return cls(data_root, train=train, download=True, transform=tf)


def build_init_pool(dataset: str,
                    pool_size: int = 500,
                    data_root: str = "./data",
                    seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Load `pool_size` normalised samples from the *training* split.

    Returns
    -------
    x_pool : FloatTensor (M, *input_shape)  — normalised, on CPU
    y_pool : LongTensor  (M,)               — integer class labels
    """
    ds = load_dataset(dataset, data_root, train=True)
    # Use test-time (no-augmentation) transform for stable init
    mean, std = _STATS[dataset]
    if dataset == "mnist":
        tf_clean = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        ds_clean = torchvision.datasets.MNIST(data_root, train=True,
                                               download=True, transform=tf_clean)
    else:
        tf_clean = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        ds_clean = torchvision.datasets.CIFAR10(data_root, train=True,
                                                 download=True, transform=tf_clean)

    rng = random.Random(seed)
    indices = rng.sample(range(len(ds_clean)), min(pool_size, len(ds_clean)))
    subset = Subset(ds_clean, indices)
    loader = DataLoader(subset, batch_size=pool_size, shuffle=False, num_workers=0)
    x_pool, y_pool = next(iter(loader))
    return x_pool.float(), y_pool.long()


def sample_init_x(pool_x: torch.Tensor,
                  pool_y: Optional[torch.Tensor],
                  target_labels: torch.Tensor,
                  seed: int = 0) -> torch.Tensor:
    """
    Draw N = len(target_labels) samples from pool_x.

    Sampling is WITHOUT REPLACEMENT within each class: an earlier
    version drew independently per target with `torch.randint`, which
    produced duplicate synthetic SVs whenever multiple targets shared
    the same label (birthday paradox: collisions scale as N²/M).
    Now each class gets a fresh `torch.randperm` over its candidate
    indices and we walk that permutation, only falling back to with-
    replacement when the class pool is genuinely smaller than the
    requested count for that class.

    If `pool_y` is provided, each drawn sample is class-matched to the
    corresponding target label (with the same per-class no-replacement
    guarantee).  If `pool_y` is None, draws uniformly without replacement
    from the whole pool.

    Returns FloatTensor (N, *input_shape).
    """
    torch.manual_seed(seed)
    M = pool_x.size(0)
    N = target_labels.size(0)

    if pool_y is None:
        # Whole-pool sampling without replacement; with replacement only
        # if N exceeds the pool size.
        if M >= N:
            idx = torch.randperm(M)[:N].tolist()
        else:
            idx = (torch.randperm(M).tolist()
                   + torch.randint(M, (N - M,)).tolist())
        return pool_x[idx].float()

    pool_y_cpu = pool_y.cpu()
    tgt_cpu    = target_labels.cpu().tolist()

    # Group target POSITIONS (not the label values) by their requested class.
    targets_by_class: dict[int, list[int]] = {}
    for i, lbl in enumerate(tgt_cpu):
        targets_by_class.setdefault(int(lbl), []).append(i)

    indices: list[Optional[int]] = [None] * N

    for lbl, positions in targets_by_class.items():
        cands = (pool_y_cpu == lbl).nonzero(as_tuple=False).squeeze(1)
        n_need = len(positions)

        if cands.numel() == 0:
            # No samples of this class — fall back to a random non-class
            # sample (without replacement among themselves).
            extras = torch.randperm(M)[:n_need].tolist()
            picks  = extras
        elif cands.numel() >= n_need:
            # Plenty: shuffle the class candidates and take the first n_need.
            perm  = torch.randperm(cands.numel())[:n_need]
            picks = cands[perm].tolist()
        else:
            # Not enough class samples — use them all once, then top up with
            # replacement from the same class.
            base   = cands[torch.randperm(cands.numel())].tolist()
            extras = cands[torch.randint(cands.numel(),
                                          (n_need - cands.numel(),))].tolist()
            picks  = base + extras

        for pos, pick in zip(positions, picks):
            indices[pos] = int(pick)

    return pool_x[indices].float()


# ──────────────────────────────────────────────────────────────────────────────
# Display helpers
# ──────────────────────────────────────────────────────────────────────────────

def filter_to_classes(x: torch.Tensor,
                       y: torch.Tensor,
                       class_a: int,
                       class_b: int
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Restrict an (x, y) tensor pair to the two specified classes and
    remap the labels to {0, 1}:  class_a → 0,  class_b → 1.

    Used by run_search.py's --classes flag to turn a K-way dataset into
    a binary classification subset before any of the SV / coreset logic
    runs.
    """
    mask = (y == class_a) | (y == class_b)
    x_f  = x[mask]
    y_old = y[mask]
    y_new = torch.where(y_old == class_a,
                         torch.zeros_like(y_old),
                         torch.ones_like(y_old)).long()
    return x_f, y_new


def filter_dataset_to_classes(dataset, class_a: int, class_b: int):
    """
    Return a TensorDataset of (x_normalised, y_remapped) restricted to
    the two specified classes, with labels remapped to {0, 1}.

    Loads the entire dataset into memory in one pass — fine for MNIST
    and CIFAR-10 (tens of MB to a few hundred MB).
    """
    from torch.utils.data import DataLoader, TensorDataset
    loader = DataLoader(dataset, batch_size=4096, shuffle=False,
                         num_workers=2, pin_memory=False)
    xs, ys = [], []
    for xb, yb in loader:
        xs.append(xb)
        ys.append(yb)
    full_x = torch.cat(xs)
    full_y = torch.cat(ys)
    x_f, y_f = filter_to_classes(full_x, full_y, class_a, class_b)
    return TensorDataset(x_f, y_f)


def denormalise(x: torch.Tensor, dataset: str) -> np.ndarray:
    """
    Undo dataset normalisation and return HWC numpy array in [0,1].

    x : (C, H, W)  CPU tensor
    """
    mean, std = _STATS[dataset]
    m = torch.tensor(mean).view(-1, 1, 1)
    s = torch.tensor(std).view(-1, 1, 1)
    img = (x * s + m).clamp(0, 1)
    img = img.permute(1, 2, 0).numpy()
    if img.shape[-1] == 1:
        img = img.squeeze(-1)
    return img
