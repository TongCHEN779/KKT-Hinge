"""
train_hinge.py
==============
Train MNISTNet / CIFAR10Net with a choice of classification loss.
The final linear layer weights w_L and the feature extractor w_{1:L-1} are
kept as separate sub-modules so the inverse-SVM search can operate on them.

Supported losses (--loss)
--------------------------
  hinge      Crammer-Singer multiclass hinge  (default; best for SVM search)
  ce         Vanilla cross-entropy
  ce_ls      Cross-entropy with label smoothing (--label_smoothing, default 0.1)
  focal      Focal loss  (--focal_gamma, default 2.0)

Usage
-----
    python train_hinge.py --dataset mnist   --loss hinge --epochs 15  --save checkpoints/mnist.pt
    python train_hinge.py --dataset cifar10 --loss ce    --epochs 40  --save checkpoints/cifar10_ce.pt
    python train_hinge.py --dataset cifar10 --loss focal --focal_gamma 2.0 --save checkpoints/cifar10_focal.pt
    python train_hinge.py --dataset mnist   --loss ce_ls --label_smoothing 0.1 --save checkpoints/mnist_ls.pt
"""

import argparse
import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


# ──────────────────────────────────────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────────────────────────────────────

from dsv_models import (MNISTNet, CIFAR10Net, TinyImageNetResNet,
                        ImageNetResNet, TimmModel, BinaryRestrictedModel)


# ──────────────────────────────────────────────────────────────────────────────
# Loss functions
# ──────────────────────────────────────────────────────────────────────────────

def multiclass_hinge_loss(logits: torch.Tensor, targets: torch.Tensor,
                          margin: float = 1.0) -> torch.Tensor:
    """Crammer-Singer multiclass hinge loss."""
    B = logits.size(0)
    correct = logits[torch.arange(B), targets].unsqueeze(1)
    margins = (logits - correct + margin).clamp(min=0)
    margins[torch.arange(B), targets] = 0.0
    return margins.sum(dim=1).mean()


def focal_loss(logits: torch.Tensor, targets: torch.Tensor,
               gamma: float = 2.0) -> torch.Tensor:
    """
    Focal loss: FL(p_t) = −(1 − p_t)^γ · log(p_t)
    Down-weights easy examples so training focuses on hard ones.
    gamma=0 recovers std cross-entropy.
    """
    log_p   = F.log_softmax(logits, dim=1)                       # (B, K)
    log_pt  = log_p[torch.arange(logits.size(0)), targets]       # (B,)
    pt      = log_pt.exp()
    return (-(1 - pt) ** gamma * log_pt).mean()


def make_loss_fn(loss_name: str,
                 label_smoothing: float = 0.1,
                 focal_gamma: float = 2.0,
                 hinge_margin: float = 1.0):
    """
    Return a callable  loss(logits, targets) → scalar.

    loss_name choices
    -----------------
    hinge   Crammer-Singer multiclass hinge
    ce      Cross-entropy (no smoothing)
    ce_ls   Cross-entropy with label smoothing
    focal   Focal loss
    """
    if loss_name == "hinge":
        return lambda logits, y: multiclass_hinge_loss(logits, y, hinge_margin)
    elif loss_name == "ce":
        _ce = nn.CrossEntropyLoss()
        return lambda logits, y: _ce(logits, y)
    elif loss_name == "ce_ls":
        _ce_ls = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        return lambda logits, y: _ce_ls(logits, y)
    elif loss_name == "focal":
        return lambda logits, y: focal_loss(logits, y, focal_gamma)
    else:
        raise ValueError(f"Unknown loss: {loss_name!r}. "
                         f"Choose from hinge | ce | ce_ls | focal")


# ──────────────────────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────────────────────

def get_dataloaders(dataset: str, batch_size: int, data_root: str = "./data",
                     pretrained: bool = False,
                     image_size: int = 224):
    """
    Build (train_loader, test_loader) for the requested dataset.

    Two modes:
      pretrained=False (default): delegate to data_utils.load_dataset, which
          uses the dataset's native normalisation and input size.  Suitable
          for from-scratch training of MNISTNet / CIFAR10Net etc.

      pretrained=True: override the transform pipeline so all images are
          resized to (image_size, image_size), have ImageNet normalisation
          applied (mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
          and grayscale inputs are expanded to 3 channels.  Required for
          fine-tuning timm pretrained backbones.
    """
    from data_utils import load_dataset
    if not pretrained:
        train_ds = load_dataset(dataset, data_root, train=True)
        test_ds  = load_dataset(dataset, data_root, train=False)
        num_workers = 8 if dataset == "imagenet" else 2
        return (DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=True),
                DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True))

    # ── Pretrained / fine-tuning mode ─────────────────────────────────────
    # Override the dataset's native transform pipeline with the standard
    # ImageNet recipe so timm pretrained models get input they're trained on.
    import torchvision
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std  = (0.229, 0.224, 0.225)

    train_ops = [
        transforms.Resize(image_size + 32),
        transforms.RandomResizedCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ]
    test_ops  = [
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ]
    # Grayscale → 3 channels for MNIST / FashionMNIST.
    if dataset in ("mnist", "fashionmnist"):
        train_ops.insert(0, transforms.Grayscale(num_output_channels=3))
        test_ops.insert(0,  transforms.Grayscale(num_output_channels=3))

    train_tf = transforms.Compose(train_ops)
    test_tf  = transforms.Compose(test_ops)

    if dataset == "mnist":
        train_ds = torchvision.datasets.MNIST(data_root, train=True,
                                                download=True, transform=train_tf)
        test_ds  = torchvision.datasets.MNIST(data_root, train=False,
                                                download=True, transform=test_tf)
    elif dataset == "fashionmnist":
        train_ds = torchvision.datasets.FashionMNIST(data_root, train=True,
                                                download=True, transform=train_tf)
        test_ds  = torchvision.datasets.FashionMNIST(data_root, train=False,
                                                download=True, transform=test_tf)
    elif dataset == "cifar10":
        train_ds = torchvision.datasets.CIFAR10(data_root, train=True,
                                                download=True, transform=train_tf)
        test_ds  = torchvision.datasets.CIFAR10(data_root, train=False,
                                                download=True, transform=test_tf)
    elif dataset == "cifar100":
        train_ds = torchvision.datasets.CIFAR100(data_root, train=True,
                                                download=True, transform=train_tf)
        test_ds  = torchvision.datasets.CIFAR100(data_root, train=False,
                                                download=True, transform=test_tf)
    elif dataset == "svhn":
        train_ds = torchvision.datasets.SVHN(data_root, split="train",
                                                download=True, transform=train_tf)
        test_ds  = torchvision.datasets.SVHN(data_root, split="test",
                                                download=True, transform=test_tf)
    elif dataset == "tinyimagenet":
        from data_utils import _ensure_tinyimagenet_val
        base_dir = os.path.join(data_root, "tiny-imagenet-200")
        _ensure_tinyimagenet_val(base_dir)
        train_ds = torchvision.datasets.ImageFolder(
            os.path.join(base_dir, "train"), transform=train_tf)
        test_ds = torchvision.datasets.ImageFolder(
            os.path.join(base_dir, "val"), transform=test_tf)
    elif dataset == "imagenet":
        train_ds = torchvision.datasets.ImageFolder(
            os.path.join(data_root, "train"), transform=train_tf)
        test_ds = torchvision.datasets.ImageFolder(
            os.path.join(data_root, "val"), transform=test_tf)
    else:
        raise ValueError(f"Unknown dataset for pretrained mode: {dataset!r}")

    num_workers = 8 if dataset in ("imagenet", "tinyimagenet") else 4
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                        num_workers=num_workers, pin_memory=True),
            DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True))


# ──────────────────────────────────────────────────────────────────────────────
# Train / eval loops
# ──────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, device, loss_fn, grad_clip: float = 0.0):
    """One epoch of standard training with `loss_fn` on clean inputs.
    Returns (mean_loss, train_accuracy)."""
    model.train()
    total_loss = correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += x.size(0)
    return correct / total


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset",         default="mnist",
                        choices=["mnist", "fashionmnist", "cifar10",
                                  "cifar100", "svhn",
                                  "tinyimagenet", "imagenet"])
    # ── Pretrained / fine-tuning mode ─────────────────────────────────────
    parser.add_argument("--pretrained", action="store_true",
                        help="Load a timm pretrained backbone and fine-tune.  "
                             "Switches the input pipeline to ImageNet "
                             "normalisation, resizes to --image_size, and "
                             "uses --arch to select the backbone.  "
                             "Recommended for larger / harder datasets where "
                             "from-scratch training is hard to tune.")
    parser.add_argument("--arch", default="resnet18",
                        help="(--pretrained) timm model name.  Examples: "
                             "resnet18, resnet50, convnext_tiny, "
                             "vit_base_patch16_224.")
    parser.add_argument("--image_size", type=int, default=224,
                        help="(--pretrained) input image size after the "
                             "resize/crop pipeline.  ResNet/ConvNeXt accept "
                             "any size; ViT typically requires 224.")
    parser.add_argument("--freeze_backbone", action="store_true",
                        help="(--pretrained) freeze the timm backbone and "
                             "train only the new classifier head.  Fastest "
                             "fine-tuning option, but typically gives "
                             "lower clean accuracy than full fine-tuning.")
    parser.add_argument("--epochs",          type=int,   default=15)
    parser.add_argument("--batch_size",      type=int,   default=256)
    parser.add_argument("--lr",              type=float, default=1e-3)
    parser.add_argument("--wd",              type=float, default=1e-4)
    parser.add_argument("--feature_dim",     type=int,   default=128)
    parser.add_argument("--save",            default="checkpoints/model.pt")
    parser.add_argument("--data_root",       default="./data")
    # ── loss options ────────────────────────────────────────────────────────
    parser.add_argument("--loss",            default="hinge",
                        choices=["hinge", "ce", "ce_ls", "focal"],
                        help="hinge: Crammer-Singer  ce: cross-entropy  "
                             "ce_ls: CE+label-smoothing  focal: focal loss")
    parser.add_argument("--hinge_margin",    type=float, default=1.0,
                        help="(hinge) margin parameter")
    parser.add_argument("--label_smoothing", type=float, default=0.1,
                        help="(ce_ls) label smoothing factor ∈ [0,1)")
    parser.add_argument("--focal_gamma",     type=float, default=2.0,
                        help="(focal) focusing parameter γ ≥ 0")

    # ── General training stability ────────────────────────────────────────
    parser.add_argument("--grad_clip", type=float, default=0.0,
                        help="Global L2 gradient-clipping threshold.  "
                             "0 = off.  Try 1.0 if training is unstable.")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}   Loss: {args.loss}")
    if args.grad_clip > 0:
        print(f"  grad clip: ‖g‖₂ ≤ {args.grad_clip}")

    from data_utils import get_num_classes
    num_classes = get_num_classes(args.dataset)

    if args.pretrained:
        # Fine-tuning: timm backbone with ImageNet normalisation.
        print(f"  [pretrained] arch={args.arch}  image_size={args.image_size}"
              + ("  (backbone frozen)" if args.freeze_backbone else ""))
        model = TimmModel(arch=args.arch,
                            num_classes=num_classes,
                            pretrained=True,
                            feature_dim=None).to(device)
        if args.freeze_backbone:
            for p in model.feature_extractor.parameters():
                p.requires_grad_(False)
    else:
        # From-scratch: dataset-specific hand-rolled architecture.
        #   mnist / fashionmnist           → MNISTNet
        #   cifar10 / cifar100 / svhn      → CIFAR10Net
        #   tinyimagenet                   → TinyImageNetResNet
        #   imagenet                       → ImageNetResNet
        if args.dataset in ("mnist", "fashionmnist"):
            ModelCls = MNISTNet
        elif args.dataset in ("cifar10", "cifar100", "svhn"):
            ModelCls = CIFAR10Net
        elif args.dataset == "tinyimagenet":
            ModelCls = TinyImageNetResNet
        elif args.dataset == "imagenet":
            ModelCls = ImageNetResNet
        else:
            raise ValueError(f"Unknown dataset: {args.dataset}")
        model = ModelCls(num_classes=num_classes,
                           feature_dim=args.feature_dim).to(device)

    loss_fn   = make_loss_fn(args.loss, args.label_smoothing,
                             args.focal_gamma, args.hinge_margin)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    train_loader, test_loader = get_dataloaders(
        args.dataset, args.batch_size, args.data_root,
        pretrained=args.pretrained, image_size=args.image_size)

    os.makedirs(os.path.dirname(args.save) if os.path.dirname(args.save) else ".", exist_ok=True)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, device,
                                      loss_fn, grad_clip=args.grad_clip)
        te_acc = evaluate(model, test_loader, device)
        scheduler.step()
        print(f"Epoch {epoch:3d} | loss={tr_loss:.4f}  "
              f"train={tr_acc:.4f}  test={te_acc:.4f}")

        if te_acc > best_acc:
            best_acc = te_acc
            torch.save({"model_state": model.state_dict(), "args": vars(args),
                        "epoch": epoch, "best_acc": best_acc}, args.save)

    print(f"\nBest test accuracy: {best_acc:.4f}  →  {args.save}")


if __name__ == "__main__":
    main()
