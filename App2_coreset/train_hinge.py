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

from dsv_models import (MNISTNet, CIFAR10Net, CIFAR100Net, TinyImageNetResNet,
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


def train_subset(dataset, train_indices=None, net="dsv", epochs=40, batch_size=128, lr=1e-3, wd=1e-4,
                 loss="ce", data_root="./data", feature_dim=None, seed=0, device=None,
                 num_workers=2, grad_clip=0.0, label_smoothing=0.1, focal_gamma=2.0,
                 hinge_margin=1.0, image_size=224, arch="resnet18", verbose=True):
    """Train a net on a SUBSET of the training set and return (model, history).

    `net` selects the architecture (and its input pipeline):
      dsv             -> the from-scratch DSV net (build_model), native data_utils transforms;
      resnet_scratch  -> a raw (random-init) timm ResNet, ImageNet-resize/normalise pipeline;
      resnet_finetune -> an ImageNet-pretrained timm ResNet, same pipeline.
    `train_indices` selects a subset of the training split (None = full); indices align with App1's
    per-sample scores regardless of the transform.  history is a list of per-epoch dicts
    {epoch, loss, train_acc, test_acc}."""
    from dsv_models import build_model, TimmModel
    from data_utils import load_dataset, load_dataset_timm, get_num_classes
    from torch.utils.data import Subset

    torch.manual_seed(seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = get_num_classes(dataset)

    if net == "dsv":
        model = build_model(dataset, num_classes=num_classes, feature_dim=feature_dim).to(dev)
        full_train = load_dataset(dataset, data_root, train=True)
        test_ds = load_dataset(dataset, data_root, train=False)
    elif net in ("resnet_scratch", "resnet_finetune"):
        model = TimmModel(arch=arch, num_classes=num_classes,
                          pretrained=(net == "resnet_finetune"), feature_dim=None).to(dev)
        full_train = load_dataset_timm(dataset, data_root, train=True, image_size=image_size)
        test_ds = load_dataset_timm(dataset, data_root, train=False, image_size=image_size)
    else:
        raise ValueError(f"net must be dsv/resnet_scratch/resnet_finetune, got {net!r}")

    train_ds = Subset(full_train, list(map(int, train_indices))) if train_indices is not None else full_train
    tl = DataLoader(train_ds, batch_size=min(batch_size, max(1, len(train_ds))),
                    shuffle=True, num_workers=num_workers, pin_memory=True)
    vl = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=num_workers, pin_memory=True)

    loss_fn = make_loss_fn(loss, label_smoothing, focal_gamma, hinge_margin)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = []
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, tl, opt, dev, loss_fn, grad_clip=grad_clip)
        te_acc = evaluate(model, vl, dev)
        sch.step()
        history.append({"epoch": epoch, "loss": tr_loss, "train_acc": tr_acc, "test_acc": te_acc})
        if verbose:
            print(f"  epoch {epoch:3d}/{epochs}  loss={tr_loss:.4f}  train={tr_acc:.4f}  test={te_acc:.4f}")
    return model, history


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
    parser.add_argument("--scratch_timm", action="store_true",
                        help="Train a timm backbone at RANDOM init (raw, no ImageNet weights), with "
                             "the same resize/ImageNet-norm pipeline as --pretrained.  Default arch "
                             "resnet18 for EVERY dataset; saves to checkpoints/<ds>_res.pt.")
    parser.add_argument("--pretrained_timm", action="store_true",
                        help="Fine-tune an ImageNet-PRETRAINED timm backbone on the dataset.  Default "
                             "arch resnet18 for EVERY dataset (raw-vs-finetuned comparison at equal "
                             "capacity); saves to checkpoints/<ds>_finetune.pt.")
    parser.add_argument("--arch", default=None,
                        help="(--pretrained / --scratch_timm / --pretrained_timm) timm model name; "
                             "overrides the per-mode default.  Examples: resnet18, resnet50, "
                             "convnext_tiny, vit_base_patch16_224.")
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
    parser.add_argument("--feature_dim",     type=int,   default=None,
                        help="penultimate width for from-scratch nets.  Default None -> each net's "
                             "own default (MNISTNet 128, CIFAR10Net 256, CIFAR100Net/TinyImageNet "
                             "ResNet-50 native 2048).  Set explicitly to force a projection bottleneck.")
    parser.add_argument("--save",            default=None,
                        help="Checkpoint path.  Default depends on mode: <ds>_res.pt (scratch_timm), "
                             "<ds>_finetune.pt (pretrained_timm), <ds>_ce.pt (from-scratch).")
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

    # ── resolve timm mode / arch / save-path defaults ─────────────────────────
    is_timm         = args.pretrained or args.scratch_timm or args.pretrained_timm
    load_pretrained = args.pretrained or args.pretrained_timm     # ImageNet weights vs random init
    # timm modes (scratch_timm / pretrained_timm / pretrained) fix resnet18 for EVERY dataset, so
    # raw-vs-finetuned features are compared at the same capacity.  (The from-scratch hand-rolled
    # nets are unaffected: CIFAR100Net / TinyImageNetResNet stay ResNet-50.)  Explicit --arch wins.
    if args.arch is None:
        args.arch = "resnet18"
    if args.save is None:                       # per-mode default checkpoint name
        if args.scratch_timm:       tag = "_res"
        elif args.pretrained_timm:  tag = "_finetune"
        else:                       tag = "_ce"
        args.save = os.path.join("checkpoints", f"{args.dataset}{tag}.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}   Loss: {args.loss}")
    if args.grad_clip > 0:
        print(f"  grad clip: ‖g‖₂ ≤ {args.grad_clip}")

    from data_utils import get_num_classes
    num_classes = get_num_classes(args.dataset)

    if is_timm:
        # timm backbone (ImageNet-normalised, resized to --image_size).  pretrained/pretrained_timm
        # load ImageNet weights; scratch_timm is the SAME backbone at RANDOM init.
        wtag = "pretrained" if load_pretrained else "random-init"
        print(f"  [timm {wtag}] arch={args.arch}  image_size={args.image_size}"
              + ("  (backbone frozen)" if args.freeze_backbone else ""))
        model = TimmModel(arch=args.arch,
                            num_classes=num_classes,
                            pretrained=load_pretrained,
                            feature_dim=None).to(device)
        if args.freeze_backbone:
            for p in model.feature_extractor.parameters():
                p.requires_grad_(False)
    else:
        # From-scratch: dataset-specific hand-rolled architecture.
        #   mnist / fashionmnist           → MNISTNet
        #   cifar10 / svhn                 → CIFAR10Net
        #   cifar100                       → CIFAR100Net (ResNet-50 for 32x32, 2048-d)
        #   tinyimagenet                   → TinyImageNetResNet
        #   imagenet                       → ImageNetResNet
        if args.dataset in ("mnist", "fashionmnist"):
            ModelCls = MNISTNet
        elif args.dataset == "cifar100":
            ModelCls = CIFAR100Net
        elif args.dataset in ("cifar10", "svhn"):
            ModelCls = CIFAR10Net
        elif args.dataset == "tinyimagenet":
            ModelCls = TinyImageNetResNet
        elif args.dataset == "imagenet":
            ModelCls = ImageNetResNet
        else:
            raise ValueError(f"Unknown dataset: {args.dataset}")
        # feature_dim=None -> let each net use its own default (MNISTNet 128, CIFAR10Net 256,
        # CIFAR100Net / TinyImageNetResNet native 2048); an explicit --feature_dim overrides.
        fd_kwargs = {} if args.feature_dim is None else {"feature_dim": args.feature_dim}
        model = ModelCls(num_classes=num_classes, **fd_kwargs).to(device)

    loss_fn   = make_loss_fn(args.loss, args.label_smoothing,
                             args.focal_gamma, args.hinge_margin)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    train_loader, test_loader = get_dataloaders(
        args.dataset, args.batch_size, args.data_root,
        pretrained=is_timm, image_size=args.image_size)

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
