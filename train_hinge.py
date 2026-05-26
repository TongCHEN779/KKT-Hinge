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

class MNISTNet(nn.Module):
    """Small ConvNet for MNIST.
    Exposes:
        .phi(x)              → feature map  (B, feature_dim)
        .feature_extractor   → nn.Module for w_{1:L-1}
        .classifier          → nn.Linear (bias-free) for w_L
        .w_L                 → classifier.weight  (K, D)
    """

    def __init__(self, num_classes: int = 10, feature_dim: int = 128):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, feature_dim), nn.ReLU(),
        )
        # self.feature_extractor = nn.Sequential(
        #     nn.Linear(28*28, 256), nn.ReLU(),
        #     nn.Linear(256, 256), nn.ReLU(),
        #     nn.Linear(256, feature_dim), nn.ReLU(),
        # )
        self.classifier = nn.Linear(feature_dim, num_classes, bias=False)
        self.num_classes = num_classes
        self.feature_dim = feature_dim

    def phi(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.phi(x))

    @property
    def w_L(self) -> torch.Tensor:
        return self.classifier.weight


class BinaryRestrictedModel(nn.Module):
    """
    Restrict a multi-class hinge-trained model to a BINARY classification
    problem on classes (a, b).

    The forward pass returns logits[:, [a, b]] so the wrapper acts as a
    2-class classifier.  `w_L` exposes the corresponding two rows of the
    base classifier's weight matrix, and `phi(x)` shares the (frozen)
    feature extractor.  This lets every downstream piece of the pipeline
    (proxy, SV searcher, retraining gauges) treat the problem as binary
    without retraining the underlying network.

    Note: the base model was trained on K classes, so the two extracted
    logits are not optimally calibrated for the A-vs-B problem on their
    own — but the SVM analysis is still well-defined and informative.
    For a clean binary classifier, train a fresh K=2 model with
    `train_hinge.py --num_classes 2` on the filtered subset.
    """

    def __init__(self, base: nn.Module, class_a: int, class_b: int):
        super().__init__()
        if class_a == class_b:
            raise ValueError(f"--classes must specify two distinct labels, "
                             f"got ({class_a}, {class_b})")
        self.base    = base
        self.class_a = int(class_a)
        self.class_b = int(class_b)
        self.feature_extractor = base.feature_extractor
        # Materialise a 2-row classifier so `.w_L` is a leaf tensor of
        # shape (2, D) — required by the searcher's KKT losses.
        self.classifier = nn.Linear(base.feature_dim, 2, bias=False)
        with torch.no_grad():
            self.classifier.weight.copy_(
                base.classifier.weight[[class_a, class_b]])
        self.num_classes = 2
        self.feature_dim = base.feature_dim

    def phi(self, x: torch.Tensor) -> torch.Tensor:
        return self.base.phi(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.phi(x))

    @property
    def w_L(self) -> torch.Tensor:
        return self.classifier.weight


class CIFAR10Net(nn.Module):
    """Wider ConvNet for CIFAR-10.  Same interface as MNISTNet."""

    def __init__(self, num_classes: int = 10, feature_dim: int = 256):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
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

    def phi(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.phi(x))

    @property
    def w_L(self) -> torch.Tensor:
        return self.classifier.weight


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

def get_dataloaders(dataset: str, batch_size: int, data_root: str = "./data"):
    if dataset == "mnist":
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_ds = torchvision.datasets.MNIST(data_root, train=True,  download=True, transform=tf)
        test_ds  = torchvision.datasets.MNIST(data_root, train=False, download=True, transform=tf)
    elif dataset == "cifar10":
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        test_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        train_ds = torchvision.datasets.CIFAR10(data_root, train=True,  download=True, transform=train_tf)
        test_ds  = torchvision.datasets.CIFAR10(data_root, train=False, download=True, transform=test_tf)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True),
            DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True))


# ──────────────────────────────────────────────────────────────────────────────
# Train / eval loops
# ──────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, device, loss_fn,
                 # ── adversarial training ─────────────────────────────────
                 adv_train: bool       = False,
                 dataset:   str        = "mnist",
                 adv_eps:   float      = 8.0 / 255,
                 adv_alpha: float      = 2.0 / 255,
                 adv_steps: int        = 7,
                 # ── alternative defenses (overrides loss_fn) ─────────────
                 defense:     str   = "none",
                 defense_beta: float = 6.0,
                 # ── c-based margin regulariser ───────────────────────────
                 margin_reg_weight: float = 0.0,
                 margin_reg_sigma:  float = 1.0,
                 margin_reg_target: float = 1.0,
                 margin_reg_mode:   str   = "hinge",
                 margin_reg_form:   str   = "output",
                 margin_reg_adv_steps: int = 5,
                 # ── stability ────────────────────────────────────────────
                 grad_clip: float      = 0.0,
                 ):
    """
    One epoch of training with one of several adversarial-training
    defenses (PGD-AT / TRADES / MART / Fast-AT) and/or the c-style
    margin regulariser.

    Defense dispatch:
      * `defense="none"`    : standard training with `loss_fn` on clean x
                              (or PGD-perturbed x if adv_train=True; this
                              is the legacy `--adv_train` PGD-AT path).
      * `defense="pgd_at"`  : equivalent to adv_train=True, defense="none".
      * `defense="trades"`  : TRADES (Zhang et al. 2019) — natural CE +
                              β·KL between clean and adversarial outputs.
                              `loss_fn` is IGNORED.
      * `defense="mart"`    : MART (Wang et al. 2020) — boosted BCE +
                              β·misclassification-weighted KL.  `loss_fn`
                              ignored.
      * `defense="fast_at"` : Fast AT (Wong et al. 2020) — single-step
                              FGSM with uniform random init.  `loss_fn`
                              ignored.

    The margin regulariser is orthogonal to the defense choice: it can
    be combined with any of them.
    """
    from adversarial import (pgd_attack, margin_proxy_loss,
                              lipschitz_margin_loss, adversarial_margin_loss)
    from defenses    import trades_loss, mart_loss, fast_at_loss

    # Defense aliasing: --adv_train is the legacy way of selecting PGD-AT.
    if adv_train and defense == "none":
        defense = "pgd_at"

    model.train()
    total_loss = clean_correct = rob_correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_clean = x

        optimizer.zero_grad()

        # ── Dispatch on defense ────────────────────────────────────────────
        if defense == "trades":
            loss   = trades_loss(model, x_clean, y, dataset,
                                  beta=defense_beta,
                                  eps=adv_eps, alpha=adv_alpha,
                                  steps=adv_steps)
            # Track robust accuracy on the same x_adv that TRADES uses;
            # easiest: recompute logits on a fresh PGD attack for the
            # accuracy metric only.  Skip to save a forward pass — use
            # clean accuracy as the running stat instead, and rely on the
            # periodic robust-accuracy eval below.
            with torch.no_grad():
                logits = model(x_clean)
        elif defense == "mart":
            loss = mart_loss(model, x_clean, y, dataset,
                              beta=defense_beta,
                              eps=adv_eps, alpha=adv_alpha,
                              steps=adv_steps)
            with torch.no_grad():
                logits = model(x_clean)
        elif defense == "fast_at":
            loss = fast_at_loss(model, x_clean, y, dataset,
                                 eps=adv_eps,
                                 alpha=1.25 * adv_eps)
            with torch.no_grad():
                logits = model(x_clean)
        elif defense == "pgd_at":
            x = pgd_attack(model, x_clean, y, dataset,
                            eps=adv_eps, alpha=adv_alpha, steps=adv_steps,
                            random_start=True)
            logits = model(x)
            loss   = loss_fn(logits, y)
        else:                              # "none" — standard training
            logits = model(x_clean)
            loss   = loss_fn(logits, y)

        # ── c-style margin regulariser (orthogonal to defense) ───────────
        # `margin_reg_form` selects which margin to constrain:
        #   output     — raw logit-space margin (original; gradient-masks
        #                under AutoAttack for large target_margin).
        #   lipschitz  — input-space margin via local Lipschitz normalisation
        #                (gradient-mask-resistant; target = ε in input space).
        #   adversarial — margin computed on PGD-perturbed inputs
        #                (TRADES-style; gradient-mask-resistant).
        if margin_reg_weight > 0:
            if margin_reg_form == "output":
                reg = margin_proxy_loss(
                    logits, y,
                    sigma          = margin_reg_sigma,
                    target_margin  = margin_reg_target,
                    mode           = margin_reg_mode,
                )
            elif margin_reg_form == "lipschitz":
                reg = lipschitz_margin_loss(
                    model, x_clean, y,
                    target_margin  = margin_reg_target,
                    mode           = margin_reg_mode,
                )
            elif margin_reg_form == "adversarial":
                reg = adversarial_margin_loss(
                    model, x_clean, y, dataset,
                    target_margin  = margin_reg_target,
                    mode           = margin_reg_mode,
                    eps            = adv_eps,
                    alpha          = adv_alpha,
                    steps          = margin_reg_adv_steps,
                )
            else:
                raise ValueError(
                    f"margin_reg_form must be output / lipschitz / "
                    f"adversarial, got {margin_reg_form!r}")
            loss = loss + margin_reg_weight * reg

        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        # In pgd_at the cached `logits` is on the perturbed input → counts as
        # robust accuracy on the training batch; we must do one extra
        # forward on x_clean to track clean accuracy.  In trades/mart/
        # fast_at, `logits` is already on x_clean, so it counts as clean
        # accuracy and we use it as both clean and "robust" running stat
        # (the genuine robust accuracy comes from the periodic robust eval).
        if defense == "pgd_at":
            rob_correct += (logits.argmax(1) == y).sum().item()
            was_training = model.training
            model.eval()
            with torch.no_grad():
                clean_correct += (model(x_clean).argmax(1) == y).sum().item()
            if was_training:
                model.train()
        else:
            clean_correct += (logits.argmax(1) == y).sum().item()
            rob_correct = clean_correct
        total += x.size(0)
    return (total_loss / total,
            clean_correct / total,
            rob_correct   / total)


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
    parser.add_argument("--dataset",         default="mnist", choices=["mnist", "cifar10"])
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

    # ── Direction 3: adversarial training (PGD-K inner loop) ──────────────
    parser.add_argument("--adv_train",   action="store_true",
                        help="Replace each training batch with its PGD-K "
                             "adversarial perturbation (Madry et al. 2018). "
                             "Slower per epoch (factor ~adv_steps) but "
                             "gives meaningful adversarial robustness.")
    parser.add_argument("--adv_eps",     type=float, default=8.0 / 255,
                        help="(adv_train) L∞ perturbation budget in PIXEL "
                             "space.  Standard: 8/255 for CIFAR-10, 0.3 "
                             "for MNIST.")
    parser.add_argument("--adv_alpha",   type=float, default=2.0 / 255,
                        help="(adv_train) PGD step size in pixel space.  "
                             "Typically eps/4 (e.g. 2/255 for CIFAR-10).")
    parser.add_argument("--adv_steps",   type=int,   default=7,
                        help="(adv_train) inner-loop PGD steps per batch.  "
                             "7-10 is std for training (eval usually "
                             "uses 20+).")

    # ── Defense baselines (TRADES / MART / Fast-AT) ────────────────────────
    parser.add_argument("--defense",      default="none",
                        choices=["none", "pgd_at", "trades", "mart", "fast_at"],
                        help="Adversarial-training defense to use.  "
                             "none: standard training.  pgd_at: Madry "
                             "PGD-AT (equivalent to --adv_train).  trades: "
                             "TRADES (Zhang et al. 2019).  mart: MART (Wang "
                             "et al. 2020).  fast_at: Fast AT (Wong et al. "
                             "2020, single-step FGSM with uniform random "
                             "init).  Uses --adv_eps / --adv_alpha / "
                             "--adv_steps for the inner attack budget; for "
                             "fast_at, alpha is set internally to 1.25·eps.")
    parser.add_argument("--defense_beta", type=float, default=6.0,
                        help="β (clean/robust trade-off) for trades and "
                             "mart.  TRADES default β=6.0; MART paper uses "
                             "β=5.0.  Larger β → stronger robust pressure, "
                             "weaker clean accuracy.")

    # ── Direction 1: c-based margin regularisation ────────────────────────
    parser.add_argument("--margin_reg",        type=float, default=0.0,
                        help="Weight of the inverse-SVM c-style margin "
                             "regulariser.  0 = off.  Adds "
                             "λ · margin_proxy_loss to the per-batch loss, "
                             "pushing the network toward configurations "
                             "with fewer near-boundary samples.  "
                             "Try λ ∈ {0.1, 1.0, 10.0} for CE-trained "
                             "networks; for hinge it's mostly redundant.")
    parser.add_argument("--margin_reg_mode",   default="hinge_l1",
                        choices=["hinge", "hinge_l1", "hinge_normalized", "exp"],
                        help="hinge: squared hinge max(0, T − m)² — sharp "
                             "gradient near the boundary BUT init gradient "
                             "scales as 2T, so training stalls for large "
                             "target_margin × large λ.  Good for T ≤ 2.\n"
                             "hinge_l1: L1 hinge max(0, T − m) — gradient "
                             "magnitude 1 wherever violated, independent "
                             "of T.  Most numerically stable; RECOMMENDED "
                             "for T ≥ 3 or large λ (the default).\n"
                             "hinge_normalized: squared hinge scaled by "
                             "1/T² so loss & gradient are O(1) at init "
                             "for any T.  Combines smooth gradient with "
                             "stability.\n"
                             "exp: exp(−max(0, m)²/σ²) — gentle, vanishes "
                             "for samples already past target.  Diagnostic.")
    parser.add_argument("--margin_reg_target", type=float, default=1.0,
                        help="(margin_reg) target margin to enforce.  "
                             "Larger = more aggressive, e.g. 5–10 for "
                             "strong robustness on CE-trained networks.  "
                             "For T ≥ 3 use mode=hinge_l1 or "
                             "hinge_normalized + warmup ≥ 5.")
    parser.add_argument("--margin_reg_sigma",  type=float, default=1.0,
                        help="(margin_reg, exp mode) bandwidth σ.")
    parser.add_argument("--margin_reg_warmup_epochs", type=int, default=5,
                        help="Linearly ramp the margin-reg weight from 0 "
                             "to --margin_reg over the first N epochs.  "
                             "Lets CE establish class structure BEFORE the "
                             "margin penalty kicks in.  Strongly "
                             "recommended for target_margin ≥ 3 or "
                             "λ ≥ 0.5.  Set to 0 to disable.")
    parser.add_argument("--margin_reg_form", default="output",
                        choices=["output", "lipschitz", "adversarial"],
                        help="Which margin to constrain:\n"
                             "  output      — raw logit-space margin "
                             "(original; can gradient-mask under "
                             "AutoAttack for large target_margin).\n"
                             "  lipschitz   — input-space margin, "
                             "normalised by the local Lipschitz constant "
                             "of the pair-margin function.  Cannot be "
                             "gamed by inflating logits.  target_margin "
                             "is now in INPUT space — set to ε (e.g. "
                             "0.0314 for CIFAR-10).\n"
                             "  adversarial — margin computed on "
                             "PGD-perturbed inputs (TRADES-style).  "
                             "Slower (inner PGD steps) but robust against "
                             "gradient masking; uses --adv_eps / "
                             "--adv_alpha / --margin_reg_adv_steps for "
                             "the inner attack.")
    parser.add_argument("--margin_reg_adv_steps", type=int, default=5,
                        help="(margin_reg_form=adversarial) PGD steps "
                             "for the inner attack used to compute "
                             "x_adv before evaluating the margin.")

    # ── General training stability ────────────────────────────────────────
    parser.add_argument("--grad_clip", type=float, default=0.0,
                        help="Global L2 gradient clipping threshold.  "
                             "0 = off.  Recommended values: 1.0 for "
                             "vanilla, 5.0 for margin_reg or adv_train "
                             "(both can produce large gradients early on).")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}   Loss: {args.loss}")
    if args.adv_train:
        print(f"  [Direction 3] adversarial training: PGD-{args.adv_steps} "
              f"ε={args.adv_eps:.4f} α={args.adv_alpha:.4f}")
    if args.defense != "none":
        beta_str = (f"  β={args.defense_beta}"
                    if args.defense in ("trades", "mart") else "")
        print(f"  [defense] {args.defense}: ε={args.adv_eps:.4f}"
              f"  α={args.adv_alpha:.4f}  steps={args.adv_steps}{beta_str}")
    if args.margin_reg > 0:
        print(f"  [Direction 1] margin reg: λ={args.margin_reg} "
              f"mode={args.margin_reg_mode} "
              f"target={args.margin_reg_target} σ={args.margin_reg_sigma}"
              + (f"  warmup={args.margin_reg_warmup_epochs} epochs"
                 if args.margin_reg_warmup_epochs > 0 else ""))
    if args.grad_clip > 0:
        print(f"  grad clip: ‖g‖₂ ≤ {args.grad_clip}")

    model = (MNISTNet if args.dataset == "mnist" else CIFAR10Net)(
        feature_dim=args.feature_dim).to(device)

    loss_fn   = make_loss_fn(args.loss, args.label_smoothing,
                             args.focal_gamma, args.hinge_margin)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    train_loader, test_loader = get_dataloaders(args.dataset, args.batch_size, args.data_root)

    os.makedirs(os.path.dirname(args.save) if os.path.dirname(args.save) else ".", exist_ok=True)

    # Optional robust-accuracy tracking during training
    from adversarial import robust_accuracy

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        # ── Linear warmup for the margin-reg weight ──────────────────────
        # Ramps λ from 0 → args.margin_reg over the first
        # `--margin_reg_warmup_epochs` epochs.  Lets CE establish class
        # structure before the (possibly large) margin term kicks in.
        if args.margin_reg > 0 and args.margin_reg_warmup_epochs > 0:
            warmup_frac = min(1.0, epoch / float(args.margin_reg_warmup_epochs))
            effective_margin_reg = args.margin_reg * warmup_frac
        else:
            effective_margin_reg = args.margin_reg

        tr_loss, clean_tr_acc, rob_tr_acc = train_epoch(
            model, train_loader, optimizer, device, loss_fn,
            adv_train         = args.adv_train,
            dataset           = args.dataset,
            adv_eps           = args.adv_eps,
            adv_alpha         = args.adv_alpha,
            adv_steps         = args.adv_steps,
            defense           = args.defense,
            defense_beta      = args.defense_beta,
            margin_reg_weight = effective_margin_reg,
            margin_reg_sigma  = args.margin_reg_sigma,
            margin_reg_target = args.margin_reg_target,
            margin_reg_mode   = args.margin_reg_mode,
            margin_reg_form   = args.margin_reg_form,
            margin_reg_adv_steps = args.margin_reg_adv_steps,
            grad_clip         = args.grad_clip,
        )
        te_acc = evaluate(model, test_loader, device)
        scheduler.step()

        # Periodic robust-accuracy check (every 5 epochs and at the end)
        # — whenever any defense or the margin regulariser is on, so we
        # don't waste time PGD-attacking every epoch of vanilla CE
        # training.
        any_defense = args.adv_train or args.defense not in ("none",) \
                      or args.margin_reg > 0
        report_robust = any_defense and (epoch % 5 == 0 or epoch == args.epochs)
        rob_acc = None
        if report_robust:
            _, rob_acc = robust_accuracy(
                model, test_loader, args.dataset, device,
                eps=args.adv_eps, alpha=args.adv_alpha, steps=20)

        # When adv_train is on, the per-batch logits inside train_epoch are
        # on PGD-perturbed inputs — so `rob_tr_acc` is "train acc on
        # adversarial examples" and `clean_tr_acc` is "train acc on the
        # original clean batch" (one extra forward pass per batch).  Show
        # both so the (clean train) ↔ (clean test) comparison is
        # apples-to-apples and the adversarial-robustness gap on the train
        # split is visible.
        msg = f"Epoch {epoch:3d} | loss={tr_loss:.4f}"
        if args.adv_train:
            msg += (f"  clean_train={clean_tr_acc:.4f}  "
                    f"rob_train={rob_tr_acc:.4f}  "
                    f"clean_test={te_acc:.4f}")
        else:
            msg += f"  train={clean_tr_acc:.4f}  test={te_acc:.4f}"
        if (args.margin_reg > 0 and args.margin_reg_warmup_epochs > 0
                and epoch <= args.margin_reg_warmup_epochs):
            msg += f"  λ_eff={effective_margin_reg:.3g}"
        if rob_acc is not None:
            msg += f"  rob_test(PGD-20,ε={args.adv_eps:.3f})={rob_acc:.4f}"
        print(msg)

        if te_acc > best_acc:
            best_acc = te_acc
            torch.save({"model_state": model.state_dict(), "args": vars(args),
                        "epoch": epoch, "best_acc": best_acc,
                        "robust_acc": rob_acc}, args.save)

    print(f"\nBest test accuracy: {best_acc:.4f}  →  {args.save}")


if __name__ == "__main__":
    main()
