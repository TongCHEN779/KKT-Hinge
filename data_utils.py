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
import os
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
    "mnist":         ((0.1307,),                 (0.3081,)),
    "fashionmnist":  ((0.2860,),                 (0.3530,)),
    "cifar10":       ((0.4914, 0.4822, 0.4465),  (0.2470, 0.2435, 0.2616)),
    "cifar100":      ((0.5071, 0.4865, 0.4409),  (0.2673, 0.2564, 0.2762)),
    "svhn":          ((0.4377, 0.4438, 0.4728),  (0.1980, 0.2010, 0.1970)),
    "tinyimagenet":  ((0.4802, 0.4481, 0.3975),  (0.2770, 0.2691, 0.2821)),
    "imagenet":      ((0.485,  0.456,  0.406),   (0.229,  0.224,  0.225)),
}

_INPUT_SHAPE = {
    "mnist":         (1, 28, 28),
    "fashionmnist":  (1, 28, 28),
    "cifar10":       (3, 32, 32),
    "cifar100":      (3, 32, 32),
    "svhn":          (3, 32, 32),
    "tinyimagenet":  (3, 64, 64),
    "imagenet":      (3, 224, 224),
}

_NUM_CLASSES = {
    "mnist":         10,
    "fashionmnist":  10,
    "cifar10":       10,
    "cifar100":      100,
    "svhn":          10,
    "tinyimagenet":  200,
    "imagenet":      1000,
}

_CLASS_NAMES = {
    "mnist":   [str(i) for i in range(10)],
    "fashionmnist": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                     "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer",
                "dog", "frog", "horse", "ship", "truck"],
    "cifar100":     [f"c{i}" for i in range(100)],   # placeholder names
    "svhn":         [str(i) for i in range(10)],
    "tinyimagenet": [f"n{i}" for i in range(200)],   # placeholder; resolved
                                                     # from wnids.txt at load
    "imagenet":     [f"n{i}" for i in range(1000)],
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

def _ensure_tinyimagenet_val(base_dir: str) -> None:
    """
    TinyImageNet ships val/ as a flat directory of images + a
    val_annotations.txt file.  ImageFolder needs val/<class>/*.JPEG, so
    on first access we reorganise the structure in place (moving each
    image into a class subdirectory).  Idempotent: re-runs are no-ops.
    """
    import os
    import shutil
    val_dir       = os.path.join(base_dir, "val")
    annotations   = os.path.join(val_dir,  "val_annotations.txt")
    images_dir    = os.path.join(val_dir,  "images")

    # Already organised?  Look for any wnid-style subdirectory.
    existing_class_dirs = [d for d in os.listdir(val_dir)
                            if os.path.isdir(os.path.join(val_dir, d))
                            and d.startswith("n") and d[1:].isdigit()]
    if existing_class_dirs:
        return

    if not os.path.isfile(annotations):
        raise FileNotFoundError(
            f"TinyImageNet val_annotations.txt missing at {annotations!r}; "
            f"did the unzip succeed?")
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(
            f"TinyImageNet val/images/ missing at {images_dir!r}; "
            f"did the unzip succeed?")

    print(f"[tinyimagenet] reorganising val/ into class folders "
          f"(one-time, ~10K images) …")
    with open(annotations) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            img_name, class_name = parts[0], parts[1]
            src     = os.path.join(images_dir, img_name)
            dst_dir = os.path.join(val_dir,    class_name)
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, img_name)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.move(src, dst)
    # Remove the now-empty images/ directory if it ended up empty.
    try:
        os.rmdir(images_dir)
    except OSError:
        pass
    print(f"[tinyimagenet] reorganisation complete.")


def load_dataset(dataset: str, data_root: str = "./data", train: bool = True):
    """Return a torchvision dataset (with std normalisation transform)."""
    mean, std = _STATS[dataset]

    # ── 28×28 grayscale digits / fashion ──────────────────────────────────
    if dataset == "mnist":
        tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        return torchvision.datasets.MNIST(
            data_root, train=train, download=True, transform=tf)
    if dataset == "fashionmnist":
        # FashionMNIST benefits from mild augmentation on the train side;
        # no horizontal flip (it would mirror garments which doesn't help).
        if train:
            tf = T.Compose([
                T.RandomCrop(28, padding=2),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])
        else:
            tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        return torchvision.datasets.FashionMNIST(
            data_root, train=train, download=True, transform=tf)

    # ── 32×32 RGB CIFAR family + SVHN ──────────────────────────────────────
    if dataset in ("cifar10", "cifar100"):
        if train:
            tf = T.Compose([
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])
        else:
            tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        cls = (torchvision.datasets.CIFAR10 if dataset == "cifar10"
                                            else torchvision.datasets.CIFAR100)
        return cls(data_root, train=train, download=True, transform=tf)

    if dataset == "svhn":
        # SVHN: digits in natural photographs.  No horizontal flip
        # (the digits are not horizontally symmetric); mild RandomCrop is
        # fine for regularisation.
        if train:
            tf = T.Compose([
                T.RandomCrop(32, padding=4),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])
        else:
            tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        # SVHN has 'train' / 'test' / 'extra' splits via the `split` kwarg,
        # not `train`.  Use the standard 'train' / 'test' splits here.
        split = "train" if train else "test"
        return torchvision.datasets.SVHN(
            data_root, split=split, download=True, transform=tf)

    # ── TinyImageNet ───────────────────────────────────────────────────────
    # 200 classes, 64×64 RGB.  Download from
    #   http://cs231n.stanford.edu/tiny-imagenet-200.zip
    # and extract to data_root/tiny-imagenet-200/.  The official val/ split
    # is in a flat directory with a val_annotations.txt mapping; we
    # reorganise it once on first access into ImageFolder layout.
    if dataset == "tinyimagenet":
        import os
        base_dir = os.path.join(data_root, "tiny-imagenet-200")
        if not os.path.isdir(base_dir):
            raise FileNotFoundError(
                f"TinyImageNet not found at {base_dir!r}.  Download with:\n"
                f"    wget http://cs231n.stanford.edu/tiny-imagenet-200.zip "
                f"-P {data_root}\n"
                f"    unzip {data_root}/tiny-imagenet-200.zip -d {data_root}/"
            )
        if train:
            tf = T.Compose([
                T.RandomCrop(64, padding=4),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])
            return torchvision.datasets.ImageFolder(
                os.path.join(base_dir, "train"), transform=tf)
        # Test/val side: ensure the flat val/ layout has been reorganised.
        _ensure_tinyimagenet_val(base_dir)
        tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        return torchvision.datasets.ImageFolder(
            os.path.join(base_dir, "val"), transform=tf)

    # ── ImageNet ───────────────────────────────────────────────────────────
    # Standard PyTorch convention: data_root contains `train/<class>/*.JPEG`
    # and `val/<class>/*.JPEG` directories.  torchvision does NOT auto-
    # download ImageNet (license).  The user must obtain the dataset
    # separately.
    if dataset == "imagenet":
        if train:
            tf = T.Compose([
                T.RandomResizedCrop(224),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])
        else:
            tf = T.Compose([
                T.Resize(256),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])
        import os
        split_dir = os.path.join(data_root, "train" if train else "val")
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(
                f"ImageNet directory {split_dir!r} not found.  ImageNet "
                f"must be downloaded manually from https://image-net.org; "
                f"point --data_root at a folder containing `train/` and "
                f"`val/` subdirectories with one folder per class.")
        return torchvision.datasets.ImageFolder(split_dir, transform=tf)

    raise ValueError(f"Unknown dataset: {dataset}")


def load_dataset_timm(dataset: str, data_root: str = "./data", train: bool = True,
                      image_size: int = 224):
    """Return a dataset with the DETERMINISTIC timm/ImageNet eval transform.

    A checkpoint trained via train_hinge.py --pretrained / --scratch_timm is a TimmModel that
    expects images resized to `image_size` with ImageNet normalisation (and grayscale expanded to
    3 channels).  `load_dataset` above uses each dataset's NATIVE resolution/normalisation, so
    scoring a timm `<dataset>_res.pt` through it produces meaningless logits.  This loader mirrors
    the eval pipeline of train_hinge.get_dataloaders(pretrained=True) but with NO augmentation
    (Resize+CenterCrop only), so scores are deterministic.
    """
    imagenet_mean, imagenet_std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    ops = [T.Resize(image_size + 32), T.CenterCrop(image_size),
           T.ToTensor(), T.Normalize(imagenet_mean, imagenet_std)]
    if dataset in ("mnist", "fashionmnist"):
        ops.insert(0, T.Grayscale(num_output_channels=3))
    tf = T.Compose(ops)

    if dataset == "mnist":
        return torchvision.datasets.MNIST(data_root, train=train, download=True, transform=tf)
    if dataset == "fashionmnist":
        return torchvision.datasets.FashionMNIST(data_root, train=train, download=True, transform=tf)
    if dataset == "cifar10":
        return torchvision.datasets.CIFAR10(data_root, train=train, download=True, transform=tf)
    if dataset == "cifar100":
        return torchvision.datasets.CIFAR100(data_root, train=train, download=True, transform=tf)
    if dataset == "svhn":
        return torchvision.datasets.SVHN(data_root, split="train" if train else "test",
                                         download=True, transform=tf)
    if dataset == "tinyimagenet":
        base_dir = os.path.join(data_root, "tiny-imagenet-200")
        _ensure_tinyimagenet_val(base_dir)
        sub = "train" if train else "val"
        return torchvision.datasets.ImageFolder(os.path.join(base_dir, sub), transform=tf)
    if dataset == "imagenet":
        split_dir = os.path.join(data_root, "train" if train else "val")
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"ImageNet directory {split_dir!r} not found.")
        return torchvision.datasets.ImageFolder(split_dir, transform=tf)
    raise ValueError(f"Unknown dataset: {dataset}")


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
    # Build a clean (no-augmentation) transform pipeline so the pool is
    # stable across calls.
    mean, std = _STATS[dataset]
    if dataset in ("mnist", "fashionmnist"):
        tf_clean = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        cls = (torchvision.datasets.MNIST if dataset == "mnist"
                                          else torchvision.datasets.FashionMNIST)
        ds_clean = cls(data_root, train=True, download=True, transform=tf_clean)
    elif dataset in ("cifar10", "cifar100"):
        tf_clean = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        cls = (torchvision.datasets.CIFAR10 if dataset == "cifar10"
                                            else torchvision.datasets.CIFAR100)
        ds_clean = cls(data_root, train=True, download=True, transform=tf_clean)
    elif dataset == "svhn":
        tf_clean = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        ds_clean = torchvision.datasets.SVHN(
            data_root, split="train", download=True, transform=tf_clean)
    elif dataset == "tinyimagenet":
        import os
        base_dir = os.path.join(data_root, "tiny-imagenet-200")
        if not os.path.isdir(base_dir):
            raise FileNotFoundError(
                f"TinyImageNet not found at {base_dir!r} — see "
                f"load_dataset for download instructions.")
        tf_clean = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        ds_clean = torchvision.datasets.ImageFolder(
            os.path.join(base_dir, "train"), transform=tf_clean)
    elif dataset == "imagenet":
        tf_clean = T.Compose([
            T.Resize(256), T.CenterCrop(224),
            T.ToTensor(), T.Normalize(mean, std),
        ])
        import os
        ds_clean = torchvision.datasets.ImageFolder(
            os.path.join(data_root, "train"), transform=tf_clean)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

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


# ─────────────────────────── array-adapter dataset (App2) ───────────────────────────
# App2's batch trainer wants the whole split in RAM as (N, H, W, C) float [0,255] numpy arrays
# (plus one-hot labels), not a torchvision Dataset.  UniversalDataset builds exactly that from the
# same torchvision sources this module already uses, so App1 (tensor loaders above) and App2
# (this adapter) share one data file.  Grayscale is expanded to 3 channels; tinyimagenet loads via
# ImageFolder from <data_root>/tiny-imagenet-200/{train,val} (same layout App1 uses).
_ARRAY_DATA_ROOT = os.environ.get(
    "DSV_DATA_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
_TINY = ("tinyimagenet", "tiny-imagenet", "tiny_imagenet")


class UniversalDataset:
    def __init__(self, dataset_name, normalize=False, data_root=None):
        self.name = dataset_name.lower()
        self.data_dir = os.path.join(data_root or _ARRAY_DATA_ROOT, self.name)

        if self.name == "mnist":
            ds_class = torchvision.datasets.MNIST
            transform = T.Compose([T.ToTensor(), T.Lambda(lambda x: x.repeat(3, 1, 1))])
        elif self.name in ["fashionmnist", "fashion_mnist"]:
            ds_class = torchvision.datasets.FashionMNIST
            transform = T.Compose([T.ToTensor(), T.Lambda(lambda x: x.repeat(3, 1, 1))])
        elif self.name == "svhn":
            ds_class = torchvision.datasets.SVHN
            transform = T.ToTensor()
        elif self.name == "cifar10":
            ds_class = torchvision.datasets.CIFAR10
            transform = T.ToTensor()
        elif self.name == "cifar100":
            ds_class = torchvision.datasets.CIFAR100
            transform = T.ToTensor()
        elif self.name in _TINY:
            ds_class = torchvision.datasets.ImageFolder      # 64x64 RGB, ImageFolder layout
            transform = T.ToTensor()
        elif self.name == "imagenet":
            ds_class = torchvision.datasets.ImageNet
            transform = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])
        else:
            raise ValueError(f"Dataset {self.name} is not supported.")

        try:
            if self.name in _TINY:
                base = os.path.join(data_root or _ARRAY_DATA_ROOT, "tiny-imagenet-200")
                train_dir, val_dir = os.path.join(base, "train"), os.path.join(base, "val")
                if not (os.path.isdir(train_dir) and os.path.isdir(val_dir)):
                    raise RuntimeError(
                        f"tiny-imagenet-200 not found under {base}. Prepare it once via App1 "
                        f"(train_hinge.py --dataset tinyimagenet ...), which builds train/ and a "
                        f"per-class val/ folder.")
                train_data = ds_class(root=train_dir, transform=transform)
                test_data = ds_class(root=val_dir, transform=transform)
            elif self.name == "svhn":
                train_data = ds_class(root=self.data_dir, split='train', download=True, transform=transform)
                test_data = ds_class(root=self.data_dir, split='test', download=True, transform=transform)
            else:
                train_data = ds_class(root=self.data_dir, train=True, download=True, transform=transform)
                test_data = ds_class(root=self.data_dir, train=False, download=True, transform=transform)
        except Exception as e:
            raise RuntimeError(f"Failed to load {self.name}. If using ImageNet, ensure it is "
                               f"manually downloaded. Error: {e}")

        self.x_train = self._extract_features(train_data)
        self.x_test = self._extract_features(test_data)
        if self.name == "svhn":
            self.y_train = np.array(train_data.labels)
            self.y_test = np.array(test_data.labels)
        else:
            self.y_train = np.array(train_data.targets)
            self.y_test = np.array(test_data.targets)

        self.n_classes = len(np.unique(self.y_train))
        self.y_train_labels = np.eye(self.n_classes)[self.y_train]
        self.y_test_labels = np.eye(self.n_classes)[self.y_test]
        if normalize:
            self.normalize_dataset()

    def _extract_features(self, dataset_obj):
        if self.name == "imagenet":
            print("Warning: ImageNet loaded. Using raw dataset references instead of RAM arrays.")
            return dataset_obj
        loader = torch.utils.data.DataLoader(dataset_obj, batch_size=len(dataset_obj), shuffle=False)
        data = next(iter(loader))[0].numpy()
        data = np.transpose(data, (0, 2, 3, 1))              # (N,C,H,W) -> (N,H,W,C), scaled to [0,255]
        return (data * 255.0).astype(np.float32)

    def normalize_dataset(self):
        if self.name != "imagenet":
            self.x_train = (self.x_train - np.mean(self.x_train)) / (np.std(self.x_train) + 1e-7)
            self.x_test = (self.x_test - np.mean(self.x_test)) / (np.std(self.x_test) + 1e-7)
