"""
dsv_models.py  --  SHARED model architectures for all DSV apps.

Lives at the DSV root so both App1_coreset (training + coreset retraining) and
App2_pruning_curriculum (pruned-dataset + curriculum training) build the *same*
networks via `build_model(dataset)`.  Depends only on torch / torchvision (timm
is imported lazily, only for `--pretrained`).

Every model exposes the project interface:
    .phi(x)      -> feature map (B, D)
    .classifier  -> nn.Linear(D, K, bias=False)
    .w_L         -> classifier weight (K, D)
    model(x)     -> logits (B, K)

Dataset -> architecture:
    mnist, fashionmnist          -> MNISTNet            (28x28)
    cifar10, cifar100, svhn      -> CIFAR10Net          (32x32)
    tinyimagenet                 -> TinyImageNetResNet  (64x64, 200 cls)
    imagenet                     -> ImageNetResNet      (224x224, 1000 cls)
    (any, pretrained=True)       -> TimmModel(arch)

`in_channels` is configurable: App1 feeds 1-channel MNIST, whereas App2
standardises grayscale to 3 channels (its Inception curriculum needs RGB), so
App2 builds MNISTNet(in_channels=3).  Everything else is identical.
"""
from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn


# ── dataset metadata (kept here so this module is standalone) ──────────────────
_NUM_CLASSES = {
    "mnist": 10, "fashionmnist": 10, "cifar10": 10, "cifar100": 100,
    "svhn": 10, "tinyimagenet": 200, "imagenet": 1000,
}
_DEFAULT_FEATURE_DIM = {
    "mnist": 128, "fashionmnist": 128,
    "cifar10": 256, "cifar100": 256, "svhn": 256,
    "tinyimagenet": 512, "imagenet": 512,
}
_DATASET_ALIASES = {
    "fashion": "fashionmnist", "fashion_mnist": "fashionmnist", "fmnist": "fashionmnist",
    "tiny-imagenet": "tinyimagenet", "tiny_imagenet": "tinyimagenet",
    "tinyimagenet200": "tinyimagenet", "tin": "tinyimagenet",
    "imagenet1k": "imagenet", "in1k": "imagenet",
}


def _canon(dataset: str) -> str:
    d = str(dataset).strip().lower()
    return _DATASET_ALIASES.get(d, d)


def num_classes_for(dataset: str) -> int:
    return _NUM_CLASSES[_canon(dataset)]


# ── architectures ─────────────────────────────────────────────────────────────
class MNISTNet(nn.Module):
    """Small ConvNet for 28x28 images."""

    def __init__(self, num_classes: int = 10, feature_dim: int = 128,
                 in_channels: int = 1):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, feature_dim), nn.ReLU(),
        )
        self.classifier = nn.Linear(feature_dim, num_classes, bias=False)
        self.num_classes = num_classes
        self.feature_dim = feature_dim

    def phi(self, x): return self.feature_extractor(x)
    def forward(self, x): return self.classifier(self.phi(x))
    @property
    def w_L(self): return self.classifier.weight


class CIFAR10Net(nn.Module):
    """Wider ConvNet for 32x32 images.  Same interface as MNISTNet."""

    def __init__(self, num_classes: int = 10, feature_dim: int = 256,
                 in_channels: int = 3):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, feature_dim), nn.ReLU(),
        )
        self.classifier = nn.Linear(feature_dim, num_classes, bias=False)
        self.num_classes = num_classes
        self.feature_dim = feature_dim

    def phi(self, x): return self.feature_extractor(x)
    def forward(self, x): return self.classifier(self.phi(x))
    @property
    def w_L(self): return self.classifier.weight


class TimmModel(nn.Module):
    """Wrap any timm backbone with the project's .phi / .classifier / .w_L interface.
    Loads a (optionally pretrained) backbone via timm.create_model(num_classes=0) and
    attaches a fresh bias-free head.  Inputs are expected ImageNet-normalised."""

    def __init__(self, arch: str = "resnet18", num_classes: int = 10,
                 pretrained: bool = True, feature_dim: Optional[int] = None):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError("TimmModel requires the `timm` package.  Install it with\n"
                              "    pip install timm") from e
        self.feature_extractor = timm.create_model(
            arch, pretrained=pretrained, num_classes=0, global_pool="avg")
        in_dim = self.feature_extractor.num_features
        if feature_dim is not None and feature_dim != in_dim:
            self.proj = nn.Sequential(nn.Linear(in_dim, feature_dim, bias=False), nn.ReLU())
            self.feature_dim = feature_dim
        else:
            self.proj = nn.Identity()
            self.feature_dim = in_dim
        self.classifier = nn.Linear(self.feature_dim, num_classes, bias=False)
        self.num_classes = num_classes
        self.arch = arch

    def phi(self, x): return self.proj(self.feature_extractor(x))
    def forward(self, x): return self.classifier(self.phi(x))
    @property
    def w_L(self): return self.classifier.weight


class TinyImageNetResNet(nn.Module):
    """ResNet-18 adapted to TinyImageNet (200 classes, 64x64 RGB): 3x3-stride-1 stem,
    no initial max-pool.  Same .phi / .classifier / .w_L interface."""

    def __init__(self, num_classes: int = 200, feature_dim: int = 512,
                 pretrained: bool = False):
        super().__init__()
        import torchvision.models as tvm
        base = tvm.resnet18(weights="DEFAULT" if pretrained else None)
        base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()
        self.feature_extractor = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4,
            base.avgpool, nn.Flatten(),
        )
        in_dim = base.fc.in_features
        if feature_dim != in_dim:
            self.feature_extractor.add_module("proj", nn.Linear(in_dim, feature_dim, bias=False))
            self.feature_extractor.add_module("relu_proj", nn.ReLU())
            self.feature_dim = feature_dim
        else:
            self.feature_dim = in_dim
        self.classifier = nn.Linear(self.feature_dim, num_classes, bias=False)
        self.num_classes = num_classes

    def phi(self, x): return self.feature_extractor(x)
    def forward(self, x): return self.classifier(self.phi(x))
    @property
    def w_L(self): return self.classifier.weight


class ImageNetResNet(nn.Module):
    """torchvision ResNet-18 (standard 224x224 stem), bias-free head, .phi exposes the
    post-avgpool features.  Same interface as the rest."""

    def __init__(self, num_classes: int = 1000, feature_dim: int = 512,
                 pretrained: bool = False):
        super().__init__()
        import torchvision.models as tvm
        base = tvm.resnet18(weights="DEFAULT" if pretrained else None)
        self.feature_extractor = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4,
            base.avgpool, nn.Flatten(),
        )
        in_dim = base.fc.in_features
        if feature_dim != in_dim:
            self.feature_extractor.add_module("proj", nn.Linear(in_dim, feature_dim, bias=False))
            self.feature_extractor.add_module("relu_proj", nn.ReLU())
            self.feature_dim = feature_dim
        else:
            self.feature_dim = in_dim
        self.classifier = nn.Linear(self.feature_dim, num_classes, bias=False)
        self.num_classes = num_classes

    def phi(self, x): return self.feature_extractor(x)
    def forward(self, x): return self.classifier(self.phi(x))
    @property
    def w_L(self): return self.classifier.weight


class BinaryRestrictedModel(nn.Module):
    """Restrict a K-class model to a binary (a, b) problem: forward returns logits[:, [a, b]],
    sharing the base feature extractor.  `w_L` is a 2-row leaf tensor."""

    def __init__(self, base: nn.Module, class_a: int, class_b: int):
        super().__init__()
        if class_a == class_b:
            raise ValueError(f"must specify two distinct labels, got ({class_a}, {class_b})")
        self.base = base
        self.class_a = int(class_a)
        self.class_b = int(class_b)
        self.feature_extractor = base.feature_extractor
        self.classifier = nn.Linear(base.feature_dim, 2, bias=False)
        with torch.no_grad():
            self.classifier.weight.copy_(base.classifier.weight[[class_a, class_b]])
        self.num_classes = 2
        self.feature_dim = base.feature_dim

    def phi(self, x): return self.base.phi(x)
    def forward(self, x): return self.classifier(self.phi(x))
    @property
    def w_L(self): return self.classifier.weight


# ── factory ───────────────────────────────────────────────────────────────────
def build_model(dataset: str, num_classes: Optional[int] = None,
                feature_dim: Optional[int] = None, pretrained: bool = False,
                arch: str = "resnet18", in_channels: Optional[int] = None) -> nn.Module:
    """Instantiate (uninitialised weights) the right architecture for `dataset`.
    `in_channels` overrides the input channels (App2 passes 3 for its 3-channel pipeline)."""
    dataset = _canon(dataset)
    if num_classes is None:
        num_classes = _NUM_CLASSES[dataset]
    if feature_dim is None:
        feature_dim = _DEFAULT_FEATURE_DIM.get(dataset, 256)

    if pretrained:
        return TimmModel(arch=arch, num_classes=num_classes,
                         pretrained=False, feature_dim=None)
    if dataset in ("mnist", "fashionmnist"):
        ic = 1 if in_channels is None else in_channels
        return MNISTNet(num_classes=num_classes, feature_dim=feature_dim, in_channels=ic)
    if dataset in ("cifar10", "cifar100", "svhn"):
        ic = 3 if in_channels is None else in_channels
        return CIFAR10Net(num_classes=num_classes, feature_dim=feature_dim, in_channels=ic)
    if dataset == "tinyimagenet":
        return TinyImageNetResNet(num_classes=num_classes, feature_dim=feature_dim)
    if dataset == "imagenet":
        return ImageNetResNet(num_classes=num_classes, feature_dim=feature_dim)
    raise ValueError(
        f"build_model: unknown dataset {dataset!r}. Supported: mnist, fashionmnist, "
        f"cifar10, cifar100, svhn, tinyimagenet, imagenet (or pretrained=True for timm).")
