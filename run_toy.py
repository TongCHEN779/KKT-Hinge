"""
run_toy.py
==========
End-to-end experiment on 2-D toy datasets.

Generates a 2-D point-cloud dataset, trains a small MLP with hinge or
cross-entropy loss, then either:

  mode = synthetic : runs the inverse-SVM search to invent support
                     vectors x_i and dual coefficients c_i that satisfy
                     the KKT (hinge) or CE (cross-entropy) stationarity
                     conditions, depending on --method.

  mode = coreset   : ranks every training point with the optimisation-
                     free hinge proximity proxy
                         score_i = exp(−max(0, m_min)² / σ²)
                     where m_min[i] = min_k (y_pm1[i,k]·logit[i,k] − 1)
                     and selects a balanced top-k as the coreset.
                     One forward pass — no inner optimisation.

Both modes use hard, classwise labels (y_i fixed to the data labels).

Supported datasets
──────────────────
  moons      two interleaved half-circles  (2 classes)
  circles    concentric circles            (2 classes)
  blobs      isotropic Gaussian clusters   (2–8 classes)
  spirals    Archimedean spirals           (2–4 classes)
  checkerboard  alternating grid squares  (2 classes)
  xor        XOR pattern                  (2 classes)

Usage examples
──────────────
  # Synthetic SVs on moons (KKT method)
  python run_toy.py --dataset moons --mode synthetic --method kkt \\
      --num_support 20 --steps 2000 --out results/toy/

  # Coreset (proxy) on moons — top 100, balanced 50/50 across classes
  python run_toy.py --dataset moons --mode coreset \\
      --num_support 100 --out results/toy/
"""

from __future__ import annotations
import argparse
import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

from searcher import (InverseSVMSearch, SearchConfig,
                      proxy_coreset_scores, proxy_ce_grad_norm,
                      proxy_threshold_scores,
                      select_balanced_topk)


# ─────────────────────────────────────────────────────────────────────────────
# Toy dataset generators
# ─────────────────────────────────────────────────────────────────────────────

def make_moons(n: int = 400, noise: float = 0.15,
               seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    from sklearn.datasets import make_moons as _mm
    X, y = _mm(n_samples=n, noise=noise, random_state=seed)
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def make_circles(n: int = 400, noise: float = 0.08, factor: float = 0.3,
                 seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    from sklearn.datasets import make_circles as _mc
    X, y = _mc(n_samples=n, noise=noise, factor=factor, random_state=seed)
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def make_blobs(n: int = 400, n_classes: int = 3, std: float = 0.35,
               seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    from sklearn.datasets import make_blobs as _mb
    X, y = _mb(n_samples=n, centers=n_classes, cluster_std=std, random_state=seed)
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def make_spirals(n: int = 400, n_classes: int = 2, noise: float = 0.05,
                 seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Archimedean spirals, one per class."""
    rng = np.random.RandomState(seed)
    per = n // n_classes
    pts, lbls = [], []
    for k in range(n_classes):
        t = np.linspace(0, 1, per)
        angle = t * 3 * np.pi + (2 * np.pi * k / n_classes)
        r = t
        x = r * np.cos(angle) + rng.randn(per) * noise
        y = r * np.sin(angle) + rng.randn(per) * noise
        pts.append(np.stack([x, y], axis=1))
        lbls.append(np.full(per, k, dtype=np.int64))
    X = np.concatenate(pts)
    y = np.concatenate(lbls)
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def make_checkerboard(n: int = 400, noise: float = 0.05,
                      seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.RandomState(seed)
    X = rng.uniform(-2, 2, (n, 2))
    y = ((np.floor(X[:, 0]) + np.floor(X[:, 1])) % 2).astype(np.int64)
    X += rng.randn(n, 2) * noise
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def make_xor(n: int = 400, noise: float = 0.1,
             seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 2)
    y = (((X[:, 0] > 0) ^ (X[:, 1] > 0))).astype(np.int64)
    X += rng.randn(n, 2) * noise
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


GENERATORS = {
    "moons":        make_moons,
    "circles":      make_circles,
    "blobs":        make_blobs,
    "spirals":      make_spirals,
    "checkerboard": make_checkerboard,
    "xor":          make_xor,
}


def get_toy_data(dataset: str, n: int, n_classes: int,
                 noise: float, seed: int
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    gen = GENERATORS[dataset]
    kwargs: dict = dict(n=n, seed=seed)
    if dataset in ("blobs", "spirals"):
        kwargs["n_classes"] = n_classes
    if dataset in ("moons", "circles", "spirals", "checkerboard", "xor"):
        kwargs["noise"] = noise
    return gen(**kwargs)


def normalise_2d(X_train: torch.Tensor,
                 X_test: Optional[torch.Tensor] = None
                 ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Zero-mean unit-variance normalisation fitted on train."""
    mu  = X_train.mean(dim=0)
    std = X_train.std(dim=0).clamp(min=1e-6)
    X_train_n = (X_train - mu) / std
    X_test_n  = ((X_test - mu) / std) if X_test is not None else None
    return X_train_n, X_test_n, mu, std


# ─────────────────────────────────────────────────────────────────────────────
# Toy MLP (same interface as MNISTNet / CIFAR10Net)
# ─────────────────────────────────────────────────────────────────────────────

class ToyMLP(nn.Module):
    """
    2-input MLP that satisfies the searcher interface:
        .phi(x)            → feature map  (B, feature_dim)
        .feature_extractor → nn.Sequential  (w_{1:L-1})
        .classifier        → nn.Linear (bias-free)  (w_L)
        .w_L               → classifier.weight  (K, D)
        forward(x)         → logits  (B, K)
    """

    def __init__(self, num_classes: int = 2,
                 hidden_dims: Tuple[int, ...] = (64, 64, 64),
                 feature_dim: int = 32):
        super().__init__()
        layers = []
        in_dim = 2
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers += [nn.Linear(in_dim, feature_dim), nn.ReLU()]
        self.feature_extractor = nn.Sequential(*layers)
        self.classifier        = nn.Linear(feature_dim, num_classes, bias=False)
        self.num_classes       = num_classes
        self.feature_dim       = feature_dim

    def phi(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.phi(x))

    @property
    def w_L(self) -> torch.Tensor:
        return self.classifier.weight


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def hinge_loss(logits: torch.Tensor, targets: torch.Tensor,
               margin: float = 1.0) -> torch.Tensor:
    B = logits.size(0)
    correct = logits[torch.arange(B), targets].unsqueeze(1)
    margins = (logits - correct + margin).clamp(min=0)
    margins[torch.arange(B), targets] = 0.0
    return margins.sum(dim=1).mean()


def train_toy_model(model: ToyMLP,
                    X: torch.Tensor, y: torch.Tensor,
                    epochs: int = 300,
                    lr: float = 1e-3,
                    batch_size: int = 64,
                    loss_fn: str = "hinge",
                    device: torch.device = torch.device("cpu")) -> list:
    model.to(device).train()
    ds     = TensorDataset(X.to(device), y.to(device))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt    = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched  = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = []

    for epoch in range(1, epochs + 1):
        total_loss = correct = total = 0
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = (hinge_loss(logits, yb) if loss_fn == "hinge"
                    else F.cross_entropy(logits, yb))
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
            correct    += (logits.argmax(1) == yb).sum().item()
            total      += xb.size(0)
        sched.step()
        if epoch % 50 == 0 or epoch == epochs:
            acc = correct / total
            history.append({"epoch": epoch, "loss": total_loss / total, "acc": acc})
            print(f"  epoch {epoch:4d}  loss={total_loss/total:.4f}  acc={acc:.4f}")

    model.eval()
    return history


# ─────────────────────────────────────────────────────────────────────────────
# 2-D Visualisation
# ─────────────────────────────────────────────────────────────────────────────

# Colourblind-friendly palette
_CLASS_COLORS = ["#4878CF", "#D65F5F", "#6ACC65", "#B47CC7",
                 "#C4AD66", "#77BEDB", "#F7910F", "#8ED8D8"]
_LIGHT_COLORS = ["#C5D8F7", "#F7C5C5", "#C5F7C8", "#E8C5F7",
                 "#F7EEC5", "#C5EEF7", "#FAD4A8", "#C5F0F0"]


def _make_grid(X: np.ndarray, margin: float = 0.5,
               resolution: int = 300) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_min, x_max = X[:, 0].min() - margin, X[:, 0].max() + margin
    y_min, y_max = X[:, 1].min() - margin, X[:, 1].max() + margin
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                          np.linspace(y_min, y_max, resolution))
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


@torch.no_grad()
def _predict_grid(model: ToyMLP, grid_pts: np.ndarray,
                  device: torch.device) -> np.ndarray:
    t = torch.tensor(grid_pts, dtype=torch.float32, device=device)
    return model(t).argmax(dim=1).cpu().numpy()


def _train_and_eval_subset(model_template: ToyMLP,
                            x_subset,
                            y_subset,
                            X_test: Optional[torch.Tensor],
                            y_test: Optional[torch.Tensor],
                            num_classes: int,
                            device: torch.device,
                            epochs: int = 300,
                            lr: float = 1e-3,
                            ) -> Tuple[Optional[float], Optional[float]]:
    """
    Train a fresh ToyMLP (same architecture as `model_template`) on
    `(x_subset, y_subset)` and return (train_acc_on_subset, test_acc).

    Used both for the SV-only retraining and the random-baseline
    retraining — the only thing that differs between the two is which
    subset of training points goes in.
    """
    n = len(x_subset)
    if n < num_classes:
        return None, None

    # Copy architecture from the trained model (all Linear layers in
    # the feature extractor; the last one's out_features = feature_dim).
    linear_widths = [m.out_features for m in model_template.feature_extractor
                     if isinstance(m, nn.Linear)]
    hidden_dims   = tuple(linear_widths[:-1])

    fresh = ToyMLP(num_classes=num_classes,
                   hidden_dims=hidden_dims,
                   feature_dim=model_template.feature_dim).to(device)

    x_t = torch.as_tensor(x_subset, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y_subset, dtype=torch.long,    device=device)
    opt = optim.AdamW(fresh.parameters(), lr=lr, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    fresh.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = hinge_loss(fresh(x_t), y_t)
        loss.backward()
        opt.step()
        sch.step()
    fresh.eval()

    with torch.no_grad():
        train_acc = float((fresh(x_t).argmax(1) == y_t).float().mean())
        if X_test is not None and y_test is not None:
            test_acc = float((fresh(X_test.to(device)).argmax(1).cpu()
                              == y_test).float().mean())
        else:
            test_acc = None
    return train_acc, test_acc


def _retrain_on_svs(model_template, sel_x, sel_y, X_test, y_test,
                    num_classes, device, **kw):
    """Train a fresh model on (sel_x, sel_y) — the support vectors."""
    return _train_and_eval_subset(model_template, sel_x, sel_y,
                                   X_test, y_test, num_classes, device, **kw)


def _eval_random_baseline(model_template,
                           X_train,
                           y_train,
                           X_test, y_test,
                           num_classes: int,
                           n_samples: int,
                           device: torch.device,
                           seed: int = 0,
                           **kw,
                           ) -> Tuple[Optional[float], Optional[float]]:
    """
    Stratified random subset of size `n_samples` from the training set,
    then retrain a fresh ToyMLP on it and evaluate.

    The size matches the SV count so the comparison is fair: if the
    SV selection genuinely captures more information than a random
    subset of the same budget, SV-only test acc > random test acc.
    """
    if n_samples < num_classes:
        return None, None

    y_np = (y_train.cpu().numpy() if torch.is_tensor(y_train) else y_train)
    rng  = np.random.RandomState(seed)
    indices: list[int] = []
    per_class = n_samples // num_classes
    remainder = n_samples %  num_classes
    for k in range(num_classes):
        cls_idx = np.where(y_np == k)[0]
        n_k = min(per_class + (1 if k < remainder else 0), len(cls_idx))
        if n_k > 0:
            indices.extend(
                rng.choice(cls_idx, size=n_k, replace=False).tolist())
    # Top up if a class was too small
    if len(indices) < n_samples:
        already   = set(indices)
        remaining = [i for i in range(len(y_np)) if i not in already]
        rng.shuffle(remaining)
        indices.extend(remaining[: n_samples - len(indices)])

    idx = np.array(indices, dtype=np.int64)
    rand_x = X_train[idx] if torch.is_tensor(X_train) else X_train[idx]
    rand_y = y_train[idx] if torch.is_tensor(y_train) else y_train[idx]
    return _train_and_eval_subset(model_template, rand_x, rand_y,
                                   X_test, y_test,
                                   num_classes, device, **kw)


def plot_toy_result(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    result,
    model: ToyMLP,
    dataset_name: str,
    mode: str,
    method: str,
    out_dir: str,
    X_test: Optional[torch.Tensor] = None,
    y_test: Optional[torch.Tensor] = None,
    filename: Optional[str] = None,
    title_suffix: str = "",
    top_k: Optional[int] = None,
    select_mode: str = "top",
) -> str:
    """
    Comprehensive figure laid out as a 2-row grid:

      Top row    [A] training data, [B] selected SVs, [C] dual coefficients
      Bottom row [F] horizontal text summary across the full width

    select_mode  controls which slice of the c-ranked list to keep as
                 the final SV / coreset selection ("top", "medium",
                 "bottom", or "even").  Applies to BOTH coreset and
                 synthetic modes — the c values come from the proxy
                 score in coreset mode and from the searcher's dual
                 coefficients in synthetic mode, but in either case
                 "highest c = closest to the SVM margin".
    """
    num_classes = int(y_train.max().item()) + 1
    device      = next(model.parameters()).device

    X_np  = X_train.cpu().numpy()
    y_np  = y_train.cpu().numpy()
    sv_x  = result.x.cpu().numpy()           # (N, 2)
    sv_c  = result.c.cpu().numpy()           # (N,)
    sv_y  = result.labels.cpu().numpy()      # (N,)

    # ── Per-class balanced selection (top / medium / bottom / even) ────────
    # In synthetic mode top_k is None, so every found point is shown
    # (sel_mask = all True).  In coreset mode top_k = args.num_support
    # and the selection is balanced across classes via the shared
    # `select_balanced_topk` helper, which also exposes the four
    # {top, medium, bottom, even} slicing strategies.
    if top_k is not None and 0 < top_k < len(sv_c):
        sel_mask = select_balanced_topk(
            result.c, result.labels, top_k, num_classes, mode=select_mode)
    else:
        sel_mask = np.ones(len(sv_c), dtype=bool)

    xx, yy, grid = _make_grid(X_np, margin=0.6)
    Z = _predict_grid(model, grid, device).reshape(xx.shape)

    # ── Figure layout ──────────────────────────────────────────────────────
    # New 2-row layout: three plots on top, horizontal text panel on the
    # bottom.  No more loss-history panel — synthetic-mode loss curves
    # were rarely informative for the 2-D toys and crowded the figure.
    fig = plt.figure(figsize=(18, 8))
    gs  = fig.add_gridspec(2, 3, height_ratios=[3, 1],
                            hspace=0.32, wspace=0.30)
    ax_data = fig.add_subplot(gs[0, 0])    # [A] training data
    ax_sv   = fig.add_subplot(gs[0, 1])    # [B] selected support vectors
    ax_c    = fig.add_subplot(gs[0, 2])    # [C] dual coefficients (moved up)
    ax_info = fig.add_subplot(gs[1, :])    # [F] horizontal text summary

    cmap_bg = ListedColormap(_LIGHT_COLORS[:num_classes])

    def _draw_bg(ax):
        ax.contourf(xx, yy, Z, alpha=0.25, cmap=cmap_bg,
                    levels=np.arange(-0.5, num_classes + 0.5, 1))
        ax.contour(xx, yy, Z, colors="white", linewidths=0.8,
                   levels=np.arange(0.5, num_classes - 0.5, 1), alpha=0.6)

    # ── [A] Training data ──────────────────────────────────────────────────
    _draw_bg(ax_data)
    for k in range(num_classes):
        mask = (y_np == k)
        ax_data.scatter(X_np[mask, 0], X_np[mask, 1],
                        color=_CLASS_COLORS[k], s=18, alpha=0.6,
                        edgecolors="none", label=f"class {k}")
    if X_test is not None and y_test is not None:
        Xt = X_test.cpu().numpy()
        yt = y_test.cpu().numpy()
        for k in range(num_classes):
            mask = (yt == k)
            ax_data.scatter(Xt[mask, 0], Xt[mask, 1],
                            marker="^", color=_CLASS_COLORS[k], s=22,
                            alpha=0.4, edgecolors="none")
    ax_data.set_title("Training data & decision boundary", fontsize=10)
    ax_data.legend(fontsize=7, loc="upper right")
    ax_data.set_xlabel("x₁"); ax_data.set_ylabel("x₂")

    # ── [B] Selected support vectors (unified circle style) ────────────────
    # Original training data is drawn underneath at low opacity so the
    # selected support vectors / coreset can be read in the same spatial
    # context as the input distribution, without dominating the panel.
    _draw_bg(ax_sv)
    for k in range(num_classes):
        mask = (y_np == k)
        ax_sv.scatter(X_np[mask, 0], X_np[mask, 1],
                      color=_CLASS_COLORS[k], s=14,
                      alpha=0.20, edgecolors="none",
                      zorder=1)

    # Identify SVs whose label changed via re-sync (synthetic mode only).
    # Prefer the explicit `initial_labels` field (always populated for
    # synthetic mode); fall back to the first snapshot if available.
    init_lbl = None
    if getattr(result, "initial_labels", None) is not None \
            and result.initial_labels.numel() == len(sv_c):
        init_lbl = result.initial_labels.cpu().numpy()
    elif (result.snapshots
            and "labels" in result.snapshots[0]
            and result.snapshots[0]["labels"].numel() == len(sv_c)):
        init_lbl = result.snapshots[0]["labels"].cpu().numpy()
    if init_lbl is not None:
        relabel_mask_full = (init_lbl != sv_y)
    else:
        relabel_mask_full = np.zeros(len(sv_c), dtype=bool)

    sel_x = sv_x[sel_mask]
    sel_c = sv_c[sel_mask]
    sel_y = sv_y[sel_mask]
    sel_relab = relabel_mask_full[sel_mask]

    c_min, c_max = sv_c.min(), sv_c.max()
    c_range = max(c_max - c_min, 1e-6)
    sel_sizes = 60 + 240 * (sel_c - c_min) / c_range

    for k in range(num_classes):
        m_kept = (sel_y == k) & (~sel_relab)
        m_new  = (sel_y == k) &  sel_relab
        if m_kept.any():
            ax_sv.scatter(sel_x[m_kept, 0], sel_x[m_kept, 1],
                          color=_CLASS_COLORS[k], s=sel_sizes[m_kept],
                          edgecolors="black", linewidths=0.8,
                          marker="o", zorder=3,
                          label=f"SV class {k}")
        if m_new.any():
            ax_sv.scatter(sel_x[m_new, 0], sel_x[m_new, 1],
                          color=_CLASS_COLORS[k], s=sel_sizes[m_new],
                          edgecolors="gold", linewidths=1.6,
                          marker="o", zorder=4,
                          label=f"SV class {k} (relabelled)")

    if mode == "coreset" and top_k is not None and top_k < len(sv_c):
        prefix = {"top": "Top", "medium": "Medium", "bottom": "Bottom",
                  "even": "Even", "quantile": "Quantile",
                  "uniform": "Uniform-c"
                  }.get(select_mode, "Top")
        sv_label = f"{prefix}-{top_k} coreset (of {len(sv_c)})"
    else:
        sv_label = ("Coreset points" if mode == "coreset"
                    else "Synthetic SVs")
    ax_sv.set_title(f"{sv_label}  (size ∝ c_i)", fontsize=10)
    ax_sv.legend(fontsize=7, loc="upper right")
    ax_sv.set_xlabel("x₁"); ax_sv.set_ylabel("x₂")

    # ── [D] Dual coefficient bar chart (sorted) ────────────────────────────
    sort_idx = np.argsort(sv_c)[::-1]
    c_sorted = sv_c[sort_idx]
    y_sorted = sv_y[sort_idx]
    bar_colors = [_CLASS_COLORS[y_sorted[i]] for i in range(len(c_sorted))]
    ax_c.bar(range(len(c_sorted)), c_sorted, color=bar_colors, alpha=0.85)
    ax_c.set_xlabel("Rank (by c_i)", fontsize=9)
    ax_c.set_ylabel("c_i", fontsize=9)
    ax_c.set_title("Dual coefficients (sorted)", fontsize=10)
    ax_c.grid(True, axis="y", alpha=0.3)
    patches = [mpatches.Patch(color=_CLASS_COLORS[k], label=f"class {k}")
               for k in range(num_classes)]
    ax_c.legend(handles=patches, fontsize=7)

    # ── [F] Horizontal summary text panel ──────────────────────────────────
    # The bottom row is a single wide axis split into THREE text columns:
    #   col 1 — setup (dataset / mode / method)
    #   col 2 — selection stats (pool size, per-class breakdown, relabel)
    #   col 3 — model comparison (original vs SV-only vs random baseline)
    ax_info.axis("off")
    n_active = int((sv_c > sv_c.max() * 0.05).sum())

    # Original-model accuracies (full train set + test set)
    with torch.no_grad():
        orig_train_acc = (model(X_train.to(device)).argmax(1).cpu()
                          == y_train).float().mean().item()
        if X_test is not None and y_test is not None:
            orig_test_acc = (model(X_test.to(device)).argmax(1).cpu()
                             == y_test).float().mean().item()
        else:
            orig_test_acc = None

    # SV-only retrained model
    sv_train_acc, sv_test_acc = _retrain_on_svs(
        model_template = model,
        sel_x          = sel_x, sel_y = sel_y,
        X_test = X_test, y_test = y_test,
        num_classes = num_classes, device = device,
    )

    # Random-baseline model (size-matched, stratified random subset)
    n_sel = int(sel_mask.sum())
    rand_train_acc, rand_test_acc = _eval_random_baseline(
        model_template = model,
        X_train        = X_train, y_train = y_train,
        X_test = X_test, y_test = y_test,
        num_classes = num_classes,
        n_samples   = n_sel,
        device      = device,
        seed        = 12345,   # independent of selection
    )

    # ── Column 1: setup ────────────────────────────────────────────────────
    setup_lines = [
        f"━━━ Setup ━━━",
        f"Dataset:    {dataset_name}",
        f"Mode:       {mode}",
        f"Method:     {method}",
    ]

    # ── Column 2: selection ────────────────────────────────────────────────
    sel_lines = [
        f"━━━ Selection ━━━",
        f"Pool size:  {len(sv_c)}",
        f"Coreset:    {n_sel}"
        + (f"  ({select_mode}-{n_sel} by c)" if n_sel < len(sv_c) else ""),
        f"Active>5%:  {n_active}",
        f"c ∈ [{c_min:.3f}, {c_max:.3f}]",
    ]
    if num_classes > 1:
        per_class_sel  = [int(((sv_y == k) & sel_mask).sum())
                          for k in range(num_classes)]
        sel_lines.append("Per-class:  "
                         + "  ".join(f"c{k}={per_class_sel[k]}"
                                       for k in range(num_classes)))
    relabel_log = getattr(result, "relabel_log", []) or []
    if relabel_log or relabel_mask_full.any():
        n_total  = int(relabel_mask_full.sum())
        n_in_sel = int(sel_relab.sum())
        sel_lines.append(
            f"Re-label:   {n_total}"
            + (f"  ({n_in_sel} in sel)" if n_in_sel != n_total else "")
        )

    # ── Column 3: model comparison ─────────────────────────────────────────
    # Centre the comparison on test accuracy (apples-to-apples).  Also
    # shows the "self-train" accuracy (model fits its own training data).
    def _fmt(v): return f"{v:.4f}" if v is not None else "  —  "
    def _delta(v, ref):
        if v is None or ref is None:
            return ""
        d = v - ref
        return f"  ({d:+.4f})"

    cmp_lines = [
        f"━━━ Train accuracy v.s. Test accuracy (full test set) ━━━",
        f"Original/full:     {_fmt(orig_train_acc)} / {_fmt(orig_test_acc)}",
        f"SV-only  (N={n_sel:>3d}):  {_fmt(sv_train_acc)} / {_fmt(sv_test_acc)}{_delta(sv_test_acc, orig_test_acc)}",
        f"Random   (N={n_sel:>3d}):  {_fmt(rand_train_acc)} / {_fmt(rand_test_acc)}{_delta(rand_test_acc, orig_test_acc)}",
    ]

    # Render the three columns at fixed x positions on the wide axis.
    common = dict(
        transform     = ax_info.transAxes,
        fontsize      = 10,
        verticalalignment = "top",
        fontfamily    = "monospace",
    )
    ax_info.text(0.00, 0.95, "\n".join(setup_lines), **common)
    ax_info.text(0.25, 0.95, "\n".join(sel_lines),   **common)
    ax_info.text(0.55, 0.95, "\n".join(cmp_lines),   **common)
    # Light frame around the whole bottom panel for visual grouping
    for spine in ax_info.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("lightgray")
        spine.set_linewidth(0.8)

    # ── Title & save ───────────────────────────────────────────────────────
    fig.suptitle(
        f"Toy SVM Search — {dataset_name}  |  {mode}/{method}"
        + (f"  {title_suffix}" if title_suffix else ""),
        fontsize=13, fontweight="bold",
    )

    if filename is None:
        filename = f"{dataset_name}_{mode}_{method}.png"
    path = os.path.join(out_dir, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# GIF: evolution of the support-vector overlay (synthetic mode only)
# ─────────────────────────────────────────────────────────────────────────────

def make_overlay_gif(
    snapshots: list,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    model: ToyMLP,
    mode: str,
    dataset_name: str,
    method: str,
    out_dir: str,
    filename: Optional[str] = None,
    fps: int = 10,
    dpi: int = 100,
) -> str:
    """
    Render one frame per snapshot and assemble into an animated GIF.

    Each frame shows the decision boundary plus the current synthetic
    support vectors, sized by c_i and coloured by THAT FRAME's labels.
    The labels can change across frames when synthetic-mode label
    re-sync (`--relabel_every`) is enabled, so a stray SV that gets
    re-labelled visibly changes colour partway through the GIF.
    Used for the synthetic mode only — coreset mode does no iterative
    optimisation.
    """
    try:
        from PIL import Image
    except ImportError:
        print("Pillow not installed — skipping GIF.  Run: pip install Pillow")
        return ""

    if not snapshots:
        print("[gif] no snapshots recorded — set snapshot_every > 0")
        return ""

    device      = next(model.parameters()).device
    num_classes = int(y_train.max().item()) + 1
    X_np        = X_train.cpu().numpy()
    y_np        = y_train.cpu().numpy()

    xx, yy, grid = _make_grid(X_np, margin=0.6)
    Z            = _predict_grid(model, grid, device).reshape(xx.shape)
    cmap_bg      = ListedColormap(_LIGHT_COLORS[:num_classes])

    frames: list[Image.Image] = []
    init_labels = snapshots[0]["labels"].numpy() if "labels" in snapshots[0] else None

    for snap in snapshots:
        step      = snap["step"]
        sv_x      = snap["x"].numpy()        # (N, 2)
        sv_c      = snap["c"].numpy()        # (N,)
        # Per-frame labels — reflects any re-labelling applied so far.
        # Falls back to constant labels when the snapshot predates the
        # labels field (e.g. coreset mode legacy snapshots).
        lbl_np = (snap["labels"].numpy() if "labels" in snap
                  else init_labels)

        # How many SVs in THIS frame have a different label than at init?
        n_relabeled = (int((lbl_np != init_labels).sum())
                       if init_labels is not None and lbl_np is not None else 0)

        C_val = float(snapshots[0]["c"].max()) if len(snapshots) else 1.0
        C_val = max(C_val, 1e-6)
        c_min, c_max = 0.0, C_val
        sizes = 30 + 240 * sv_c / C_val

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.contourf(xx, yy, Z, alpha=0.22, cmap=cmap_bg,
                    levels=np.arange(-0.5, num_classes + 0.5, 1))
        ax.contour(xx, yy, Z, colors="white", linewidths=0.7,
                   levels=np.arange(0.5, num_classes - 0.5, 1), alpha=0.55)

        for k in range(num_classes):
            mask = (y_np == k)
            ax.scatter(X_np[mask, 0], X_np[mask, 1],
                       color=_CLASS_COLORS[k], s=14,
                       alpha=0.20, edgecolors="none",
                       zorder=1)

        # SVs.  Re-labelled points get a thicker / coloured edge so the
        # change is visible even when the underlying point hasn't moved.
        relabel_mask = ((lbl_np != init_labels)
                        if init_labels is not None and lbl_np is not None
                        else np.zeros(len(sv_c), dtype=bool))
        for k in range(num_classes):
            mask = (lbl_np == k)
            if not mask.any():
                continue
            kept = mask & ~relabel_mask
            new  = mask & relabel_mask
            if kept.any():
                ax.scatter(sv_x[kept, 0], sv_x[kept, 1],
                           color=_CLASS_COLORS[k], s=sizes[kept],
                           edgecolors="black", linewidths=0.7,
                           zorder=3, marker="o")
            if new.any():
                ax.scatter(sv_x[new, 0], sv_x[new, 1],
                           color=_CLASS_COLORS[k], s=sizes[new],
                           edgecolors="gold", linewidths=1.6,
                           zorder=4, marker="o")

        suffix = (f"   relabelled: {n_relabeled}" if n_relabeled > 0 else "")
        ax.set_title(
            f"{dataset_name}  |  {mode}/{method}\nstep {step:,}  "
            f"c∈[{c_min:.2f},{c_max:.2f}]{suffix}",
            fontsize=9,
        )
        ax.set_xlabel("x₁", fontsize=8)
        ax.set_ylabel("x₂", fontsize=8)
        ax.tick_params(labelsize=7)

        fig.tight_layout(pad=0.8)
        fig.canvas.draw()
        buf = fig.canvas.buffer_rgba()
        img_arr = np.frombuffer(buf, dtype=np.uint8).reshape(
            fig.canvas.get_width_height()[::-1] + (4,))
        frames.append(Image.fromarray(img_arr[:, :, :3]))
        plt.close(fig)

    if not frames:
        return ""

    if filename is None:
        filename = f"{dataset_name}_{mode}_{method}_evolution.gif"
    path = os.path.join(out_dir, filename)

    duration_ms = int(1000 / fps)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    print(f"Saved GIF ({len(frames)} frames, {fps} fps) → {path}")
    return path

# Note: proxy_coreset_scores and select_balanced_topk are imported from
# searcher.py and shared with run_search.py.


def run_synthetic(args, device: torch.device,
                   model: ToyMLP,
                   X_train: torch.Tensor, y_train: torch.Tensor,
                   num_classes: int):
    """Build a SearchConfig and run the synthetic SV searcher (classwise).

    Optimises over m = --synthetic_pool synthetic (x_i, c_i) pairs.
    The post-hoc top-k selection (final coreset of size --num_support)
    is applied later in plot_toy_result via select_balanced_topk.
    """
    pool_x = X_train if args.init == "data" else None
    pool_y = y_train if args.init == "data" else None

    # m = optimisation pool size.  0 means "use dataset size".
    m = args.synthetic_pool if args.synthetic_pool > 0 else len(X_train)
    m = max(m, args.num_support)
    print(f"[synthetic] optimising over {m} synthetic (x_i, c_i) pairs; "
          f"will keep top-{args.num_support} by c_i.")

    # Resolve auto: toy datasets are usually binary so this is mostly ovr.
    multiclass = args.multiclass
    if multiclass == "auto":
        multiclass = "ww" if num_classes > 2 else "ovr"

    cfg = SearchConfig(
        mode            = "synthetic",
        method          = args.method,
        multiclass      = multiclass,
        num_support     = m,
        num_classes     = num_classes,
        C               = args.C,
        label_strategy  = args.label_strategy,
        init_mode       = args.init,
        x_sigma         = args.x_sigma,
        init_x_pool     = pool_x,
        init_x_pool_y   = pool_y,
        steps           = args.steps,
        lr_x            = args.lr_x,
        lr_c            = args.lr_c,
        log_every       = args.log_every,
        seed            = args.seed,
        lambda_L1       = args.lambda_L1,
        lambda_L2       = args.lambda_L2,
        lambda_L3       = args.lambda_L3,
        lambda_L4       = args.lambda_L4,
        lambda_reg      = args.lambda_reg,
        tv_scale             = 0.0,    # no TV for 2-D points
        alpha_scale          = 0.0,    # no alpha norm for 2-D points
        pixel_scale          = 0.0,    # no pixel range for 2-D points
        lambda_cls       = args.lambda_cls,
        lambda_div_inter = args.lambda_div_inter,
        lambda_div_intra = args.lambda_div_intra,
        cls_temperature  = args.cls_temperature,
        snapshot_every   = args.snapshot_every,
        warmup_mode         = args.warmup_mode,
        warmup_end_frac     = args.warmup_end_frac,
        warmup_start_cls    = args.warmup_start_cls,
        warmup_start_L3     = args.warmup_start_L3,
        warmup_start_L4     = args.warmup_start_L4,
        warmup_start_L1     = args.warmup_start_L1,
        warmup_start_L2     = args.warmup_start_L2,
        warmup_start_reg    = args.warmup_start_reg,
        warmup_start_div    = args.warmup_start_div,
        relabel_every       = args.relabel_every,
        relabel_threshold   = args.relabel_threshold,
        # threshold method
        threshold_quantile     = args.threshold_quantile,
        threshold_eps          = args.threshold_eps,
        threshold_lambda_slack = args.threshold_lambda_slack,
        # match method
        match_distance         = args.match_distance,
        match_target_margin    = args.match_target_margin,
        match_n_quantiles      = args.match_n_quantiles,
        match_lambda_l1        = args.match_lambda_l1,
        match_real_batch       = args.match_real_batch,
        match_target           = args.match_target,
        match_lambda_feature   = args.match_lambda_feature,
        match_real_pool        = pool_x if pool_x is not None else X_train,
        match_real_labels      = pool_y if pool_y is not None else y_train,
    )

    searcher = InverseSVMSearch(model, input_shape=(2,), config=cfg)
    return searcher.fit(device=device)


def _parse_relabel_every(s: str):
    """
    argparse type for --relabel_every.

    Accepts the string "end" (relabel once at the final optimisation
    step) or any non-negative integer N (relabel every N steps; 0 = off).
    """
    s_clean = str(s).strip().lower()
    if s_clean == "end":
        return "end"
    try:
        n = int(s_clean)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--relabel_every must be a non-negative integer or 'end' "
            f"(got {s!r})")
    if n < 0:
        raise argparse.ArgumentTypeError(
            f"--relabel_every must be >= 0 (got {n})")
    return n


def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Inverse-SVM search on 2-D toy datasets")

    # ── dataset ───────────────────────────────────────────────────────────
    p.add_argument("--dataset",  default="moons",
                   choices=list(GENERATORS.keys()))
    p.add_argument("--n_train",  type=int,   default=400)
    p.add_argument("--n_test",   type=int,   default=200)
    p.add_argument("--n_classes",type=int,   default=2,
                   help="Number of classes (blobs/spirals only)")
    p.add_argument("--noise",    type=float, default=0.15)
    p.add_argument("--seed",     type=int,   default=42)

    # ── model & training ──────────────────────────────────────────────────
    p.add_argument("--hidden",   type=int,   nargs="+", default=[64, 64, 64],
                   help="Hidden layer sizes")
    p.add_argument("--feature_dim", type=int, default=32)
    p.add_argument("--epochs",   type=int,   default=300)
    p.add_argument("--train_lr", type=float, default=1e-3)
    p.add_argument("--train_loss",default="hinge", choices=["hinge", "ce"])
    p.add_argument("--ckpt",     default=None,
                   help="Load existing checkpoint instead of training")

    # ── search mode / method ──────────────────────────────────────────────
    p.add_argument("--mode",       default="synthetic",
                   choices=["synthetic", "coreset"],
                   help="synthetic: invent x_i and c_i jointly via the "
                        "searcher.  coreset: rank existing training "
                        "points by the proxy score (no optimisation).")
    p.add_argument("--method",     default="kkt",
                   choices=["kkt", "ce", "threshold", "match"],
                   help="Loss family:\n"
                        "  kkt : SVM hinge KKT (L1, L3, L4, hinge-margin "
                        "proximity proxy).\n"
                        "  ce  : cross-entropy KKT analog — induced "
                        "Lagrangian Σ λ_i ∇ L_CE = 0 at the last layer "
                        "(L1_ce stationarity, L4_ce primal-feasibility "
                        "anchor, EL2N gradient-norm proxy).\n"
                        "  threshold : KKT of feasibility problem "
                        "min ‖W‖² s.t. ℓ_CE,i ≤ ε.  Sparse α on the "
                        "{ℓ_CE,i ≥ ε} active set, magnitudes determined "
                        "by stationarity reconstruction of W^*.\n"
                        "  match : Margin Distribution Matching (MDM).  "
                        "Matches the per-class hinge-proxy distribution "
                        "between synthetic / coreset and real data via "
                        "1-D 1-Wasserstein distance.")
    p.add_argument("--multiclass", default="auto",
                   choices=["auto", "ovr", "ww"],
                   help="Multi-class SVM formulation (auto = ww for K>2, "
                        "ovr for K<=2).  ww uses pair margins matching "
                        "`multiclass_hinge_loss`; ovr uses one-vs-rest "
                        "and is equivalent to ww for binary toys.")

    # ── search hyperparams ────────────────────────────────────────────────
    p.add_argument("--num_support",  type=int,   default=20,
                   help="Final number of support vectors to KEEP — top-k "
                        "by c_i, balanced across classes.\n"
                        "  synthetic : after optimising m synthetic "
                        "(x_i, c_i) pairs (m = --synthetic_pool), the "
                        "top-k by c_i are the actual SVs.\n"
                        "  coreset   : top-k of the pool by proxy score.")
    p.add_argument("--synthetic_pool", type=int, default=0,
                   help="(synthetic) optimisation pool size m.  Each step "
                        "the searcher updates m (x_i, c_i) pairs, then "
                        "we sort by c_i and keep the top --num_support.\n"
                        "  0 = use the dataset size (default; matches "
                        "the 'optimise over n synthetic data' principle).\n"
                        "  m >= num_support : explicit pool size for "
                        "speed-control.")
    p.add_argument("--C",            type=float, default=1.0)
    p.add_argument("--steps",        type=int,   default=2000)
    p.add_argument("--lr_x",         type=float, default=1e-2)
    p.add_argument("--lr_c",         type=float, default=1e-2)
    p.add_argument("--lr_y",         type=float, default=1e-2)
    p.add_argument("--log_every",    type=int,   default=200)
    p.add_argument("--snapshot_every", type=int, default=50,
                   help="Save a snapshot every N steps for GIF (0=off)")
    p.add_argument("--gif_fps",      type=int,   default=10,
                   help="Frames per second for output GIF")
    p.add_argument("--gif_dpi",      type=int,   default=100,
                   help="DPI for each GIF frame")
    p.add_argument("--label_strategy",default="balanced",
                   choices=["balanced", "random"])
    p.add_argument("--init",         default="gaussian",
                   choices=["gaussian", "data"])
    p.add_argument("--x_sigma",      type=float, default=0.3)

    # ── KKT ───────────────────────────────────────────────────────────────
    p.add_argument("--lambda_L1",  type=float, default=1.0,
                   help="primal weight stationarity ‖w_L − Σ c_i y_i φ_i‖²")
    p.add_argument("--lambda_L2",  type=float, default=0.0,
                   help="feature stationarity (expensive 2nd-order autograd)")
    p.add_argument("--lambda_L3",  type=float, default=1.0,
                   help="complementary slackness Σ [c_i (y(⟨w,φ⟩−b)−1)]²")
    p.add_argument("--lambda_L4",  type=float, default=1.0,
                   help="primal feasibility — KKT margin barrier:\n"
                        "  Σ [max(0, 1 − y(⟨w,φ⟩−b))]²\n"
                        "Penalises any synthetic x_i that crosses to the "
                        "wrong side of the SVM margin.  Default 1.0 keeps "
                        "synthetic SVs feasible without dominating the "
                        "other terms.  Set to 0 to disable.")
    p.add_argument("--lambda_reg", type=float, default=1e-3)

    # ── Quality / diversity ───────────────────────────────────────────────
    p.add_argument("--lambda_cls",       type=float, default=1.0)
    p.add_argument("--lambda_div_inter", type=float, default=0.1)
    p.add_argument("--lambda_div_intra", type=float, default=0.01)
    p.add_argument("--cls_temperature",  type=float, default=1.0)

    # ── Warmup schedule ───────────────────────────────────────────────────
    p.add_argument("--warmup_mode",       default="none",
                   choices=["none", "linear", "cosine"],
                   help="none: constant weights | linear/cosine: ramp in "
                        "L1 and L2 after cls/L3 have anchored x to its class")
    p.add_argument("--warmup_end_frac",   type=float, default=0.5,
                   help="Fraction of steps at which all terms reach full weight")
    p.add_argument("--warmup_start_L1",   type=float, default=0.25,
                   help="Step fraction at which L1 starts ramping in")
    p.add_argument("--warmup_start_L2",   type=float, default=0.5,
                   help="Step fraction at which L2 starts ramping in")
    p.add_argument("--warmup_start_cls",  type=float, default=0.0)
    p.add_argument("--warmup_start_L3",   type=float, default=0.0)
    p.add_argument("--warmup_start_L4",   type=float, default=0.0)
    p.add_argument("--warmup_start_reg",  type=float, default=0.0)
    p.add_argument("--warmup_start_div",  type=float, default=0.0)

    # ── Coreset proxy ─────────────────────────────────────────────────────
    p.add_argument("--coreset_method",     default="proxy",
                   choices=["proxy", "optimize"],
                   help="proxy: one-pass hinge-proximity score (cheap, "
                        "default).  optimize: SGD on c_i with KKT "
                        "residuals (L1 + L3 + entropy).")
    p.add_argument("--lambda_boundary",    type=float, default=0.0,
                   help="(coreset/optimize) auxiliary boundary-proximity "
                        "weight; 0 = pure KKT.")
    # threshold method
    p.add_argument("--threshold_quantile",     type=float, default=0.7,
                   help="(method=threshold) quantile of ℓ_CE used as ε.")
    p.add_argument("--threshold_eps",          type=float, default=0.0,
                   help="(method=threshold) explicit ε (>0 overrides quantile).")
    p.add_argument("--threshold_lambda_slack", type=float, default=1.0,
                   help="(method=threshold) weight on comp-slackness term.")
    # match method
    p.add_argument("--match_distance",      default="mean",
                   choices=["mean", "moments", "wasserstein"],
                   help="(method=match) per-class h-distribution distance.  "
                        "mean (default): DM-style first-moment match.")
    p.add_argument("--match_target_margin", type=float, default=1.0,
                   help="(method=match) target T in h(x) = f_y − max f_k − T.")
    p.add_argument("--match_n_quantiles",   type=int,   default=256,
                   help="(method=match, wasserstein) quantile-grid resolution.")
    p.add_argument("--match_lambda_l1",     type=float, default=0.01,
                   help="(method=match, coreset) L1 sparsity on c.")
    p.add_argument("--match_real_batch",    type=int,   default=0,
                   help="(method=match) per-class real-data batch size; 0 = "
                        "full cached distribution.  Positive = mini-batched.")
    p.add_argument("--match_target",        default="hinge",
                   choices=["hinge", "feature", "both"],
                   help="(method=match) what to match: hinge proxies, "
                        "mean features (DM), or both.")
    p.add_argument("--match_lambda_feature", type=float, default=1.0,
                   help="(match_target=both) weight on the feature term.")
    p.add_argument("--coreset_sigma",      type=float, default=1.0,
                   help="(coreset) bandwidth σ in the hinge proximity "
                        "score exp(−max(0, m_min)² / σ²).  Smaller = "
                        "stricter selection (only points very close to "
                        "the SVM margin score highly).")
    p.add_argument("--coreset_select",     default="top",
                   choices=["top", "medium", "bottom", "even",
                             "quantile", "uniform"],
                   help="Which slice of the c-ranked list to keep as the "
                        "final SV / coreset, balanced across classes.  "
                        "Applies to BOTH modes:\n"
                        "  coreset   — slices the proxy-scored training pool.\n"
                        "  synthetic — slices the optimised synthetic pool.\n"
                        "Choices:\n"
                        "  top      : highest c (closest to SVM margin) "
                        "[default; the actual support vectors].\n"
                        "  medium   : middle of the c distribution.\n"
                        "  bottom   : lowest c (deep interior, well-"
                        "classified — ablation baseline).\n"
                        "  even     : 1/3 top + 1/3 middle + 1/3 bottom.\n"
                        "  quantile : per class, samples at the "
                        "i/n_k-quantiles of c (i = 0..n_k-1).  Uniform "
                        "in CDF — each bin holds the same NUMBER of "
                        "samples.\n"
                        "  uniform  : per class, samples uniformly "
                        "spaced in the c VALUE RANGE [c_min, c_max].  "
                        "Each bin spans the same RANGE of c — dense "
                        "regions contribute fewer picks, sparse / "
                        "extreme regions contribute more.")

    # ── Synthetic-mode label re-sync ──────────────────────────────────────
    p.add_argument("--relabel_every",     type=_parse_relabel_every, default=10,
                   help="(synthetic) re-label any synthetic x_i whose "
                        "CURRENT prediction strongly disagrees with its "
                        "assigned y_i.  Accepts:\n"
                        "  N (int > 0) : check every N optimisation steps.\n"
                        "  'end'       : check ONCE at the final step "
                        "(no in-flight relabelling — useful when the "
                        "anchor is strong enough that you only want to "
                        "clean up residual strays at the very end).\n"
                        "  0           : disabled.\n"
                        "Most points keep their label so the classification "
                        "anchor still functions normally.")
    p.add_argument("--relabel_threshold", type=float, default=0,
                   help="(synthetic) min softmax confidence on an alternate "
                        "class required before a stray SV is re-labelled.")

    # ── output ────────────────────────────────────────────────────────────
    p.add_argument("--out", default="results/toy")
    p.add_argument("--compute_only", action="store_true",
                   help="Phase-1 mode: run the search (synthetic optimisation "
                        "or coreset proxy), save the scored pool to "
                        "result_*.pt, and stop.  Skips selection, the "
                        "comprehensive plot, the GIF, and the SV-only / "
                        "random retraining gauges.  Use view_selection.py "
                        "or sweep_eval.py on the saved result to do "
                        "selection + evaluation without re-optimising.")

    args   = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print(f"Device: {device}  |  Dataset: {args.dataset}")

    # ── Determine num_classes ─────────────────────────────────────────────
    num_classes = (args.n_classes
                   if args.dataset in ("blobs", "spirals") else 2)

    # ── Generate data ─────────────────────────────────────────────────────
    X_tr, y_tr = get_toy_data(args.dataset, args.n_train, num_classes,
                               args.noise, args.seed)
    X_te, y_te = get_toy_data(args.dataset, args.n_test,  num_classes,
                               args.noise, args.seed + 1)
    X_tr, X_te, mu, std = normalise_2d(X_tr, X_te)
    print(f"Train: {X_tr.shape}  Test: {X_te.shape}  Classes: {num_classes}")

    # ── Model ─────────────────────────────────────────────────────────────
    model = ToyMLP(num_classes=num_classes,
                   hidden_dims=tuple(args.hidden),
                   feature_dim=args.feature_dim)

    if args.ckpt and os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        model.to(device).eval()
        print(f"Loaded checkpoint: {args.ckpt}")
    else:
        print(f"\nTraining MLP ({args.train_loss} loss) …")
        train_toy_model(model, X_tr, y_tr,
                        epochs=args.epochs, lr=args.train_lr,
                        loss_fn=args.train_loss, device=device)
        ckpt_path = os.path.join(args.out, "toy_model.pt")
        torch.save({"model_state": model.state_dict(),
                    "args": vars(args)}, ckpt_path)
        print(f"Model saved → {ckpt_path}")

    with torch.no_grad():
        test_acc = (model(X_te.to(device)).argmax(1).cpu()
                    == y_te).float().mean().item()
    print(f"Test accuracy: {test_acc:.4f}")

    # ── Run ───────────────────────────────────────────────────────────────
    if args.mode == "coreset":
        proxy_mc = args.multiclass
        if proxy_mc == "auto":
            proxy_mc = "ww" if num_classes > 2 else "ovr"

        if args.coreset_method == "optimize":
            # KKT-based optimisation on c_i directly.
            print(f"\n[coreset/optimize/{args.method}] solving dual on c_i "
                  f"for {len(X_tr)} points ({args.steps} SGD steps)")
            cfg = SearchConfig(
                mode            = "coreset",
                method          = args.method,
                multiclass      = proxy_mc,
                num_support     = len(X_tr),
                num_classes     = num_classes,
                C               = args.C,
                init_x_pool     = X_tr,
                init_x_pool_y   = y_tr,
                steps           = args.steps,
                lr_x            = args.lr_x,
                lr_c            = args.lr_c,
                log_every       = args.log_every,
                seed            = args.seed,
                lambda_L1       = args.lambda_L1,
                lambda_L3       = args.lambda_L3,
                lambda_reg      = args.lambda_reg,
                lambda_boundary = args.lambda_boundary,
                coreset_sigma   = args.coreset_sigma,
                threshold_quantile     = args.threshold_quantile,
                threshold_eps          = args.threshold_eps,
                threshold_lambda_slack = args.threshold_lambda_slack,
                match_distance         = args.match_distance,
                match_target_margin    = args.match_target_margin,
                match_n_quantiles      = args.match_n_quantiles,
                match_lambda_l1        = args.match_lambda_l1,
                match_real_batch       = args.match_real_batch,
                match_target           = args.match_target,
                match_lambda_feature   = args.match_lambda_feature,
                match_real_pool        = X_tr,
                match_real_labels      = y_tr,
            )
            searcher = InverseSVMSearch(model, input_shape=(2,), config=cfg)
            result = searcher.fit(device=device)
        else:
            # Default: one-pass proxy (kkt → hinge-proximity, ce → GraNd,
            # threshold → (ℓ_CE − ε)_+ · ‖g‖).
            from searcher import SearchResult
            if args.method == "match":
                raise ValueError(
                    "method='match' has no one-pass proxy; "
                    "use --coreset_method optimize.")
            if args.method == "ce":
                print(f"\n[coreset/proxy/ce] ranking {len(X_tr)} points by\n"
                      f"          score_i = ‖∇_{{w_L}} L_CE(x_i)‖²\n"
                      f"                  = ‖p_i − e_{{y_i}}‖² · ‖φ_i‖²")
                c_proxy = proxy_ce_grad_norm(
                    model, X_tr, y_tr, device=device)
            elif args.method == "threshold":
                print(f"\n[coreset/proxy/threshold] ranking {len(X_tr)} points "
                      f"by\n          score_i = max(0, ℓ_CE,i − ε) · ‖g_i‖_F\n"
                      f"          ε  = quantile_{args.threshold_quantile}(ℓ_CE)")
                c_proxy = proxy_threshold_scores(
                    model, X_tr, y_tr,
                    threshold_quantile = args.threshold_quantile,
                    threshold_eps      = args.threshold_eps,
                    device             = device)
            else:
                print(f"\n[coreset/proxy/kkt] ranking {len(X_tr)} training points by\n"
                      f"          score_i = exp(−max(0, m_min)² / σ²)   σ={args.coreset_sigma}\n"
                      f"          m_min[i] = min_k (y_pm1[i,k] · logit[i,k] − 1)")
                c_proxy = proxy_coreset_scores(
                    model, X_tr, y_tr,
                    sigma=args.coreset_sigma, device=device,
                    num_classes=num_classes, multiclass=proxy_mc)

            result = SearchResult(
                x       = X_tr.clone(),
                c       = c_proxy,
                labels  = y_tr.clone(),
                history = [],
            )
    else:
        print(f"\n[synthetic] running searcher ({args.method}, "
              f"{args.steps} steps)")
        result = run_synthetic(args, device, model, X_tr, y_tr, num_classes)

    # ── Phase-1 short-circuit (synthetic & coreset) ───────────────────────
    # Save the scored pool and stop.  Selection, plotting, GIF rendering
    # and the SV-only / random gauges all happen later (view_selection.py
    # or sweep_eval.py) on the saved file, without redoing the searcher
    # or proxy.  For synthetic mode this is the big win — optimising the
    # m synthetic (x_i, c_i) pairs is expensive and we only do it once.
    result_path = os.path.join(
        args.out, f"result_{args.dataset}_{args.mode}_{args.method}.pt")
    if args.compute_only:
        torch.save({
            "x":              result.x,
            "c":              result.c,
            "labels":         result.labels,
            "initial_labels": getattr(result, "initial_labels", None),
            "losses":         result.losses,
            "history":        result.history,
            "snapshots":      result.snapshots,
            "relabel_log":    getattr(result, "relabel_log", []),
            # Toy plots need access to the data and decision boundary too,
            # so cache the train / test set + the trained model state.
            "toy_X_train":    X_tr,
            "toy_y_train":    y_tr,
            "toy_X_test":     X_te,
            "toy_y_test":     y_te,
            "toy_model_state": model.state_dict(),
            "toy_model_args": dict(num_classes=num_classes,
                                    hidden_dims=tuple(args.hidden),
                                    feature_dim=args.feature_dim),
            "config":         vars(args),
        }, result_path)
        print(f"\n[compute_only] scored pool saved to {result_path}")
        print(f"  pool size: {result.x.size(0)}")
        print(f"  c range:   [{float(result.c.min()):.4f}, "
              f"{float(result.c.max()):.4f}]")
        print(f"  next:      run view_selection.py or sweep_eval.py")
        return

    # ── Visualise ─────────────────────────────────────────────────────────
    # Top-k by c_i, balanced across classes, applied in BOTH modes:
    #   coreset   : top-k of the proxy-scored training pool.
    #   synthetic : top-k of the optimised synthetic pool (m points).
    top_k = (args.num_support if args.num_support < result.x.size(0) else None)

    plot_toy_result(
        X_tr, y_tr, result, model,
        dataset_name=args.dataset,
        mode=args.mode,
        method=args.method,
        out_dir=args.out,
        X_test=X_te, y_test=y_te,
        top_k=top_k,
        select_mode=args.coreset_select,
    )

    # Synthetic-mode evolution GIF
    if (args.mode == "synthetic"
            and args.snapshot_every > 0
            and result.snapshots):
        make_overlay_gif(
            snapshots   = result.snapshots,
            X_train     = X_tr,
            y_train     = y_tr,
            model       = model,
            mode        = args.mode,
            dataset_name= args.dataset,
            method      = args.method,
            out_dir     = args.out,
            fps         = args.gif_fps,
            dpi         = args.gif_dpi,
        )

    torch.save({
        "x":           result.x,
        "c":           result.c,
        "labels":      result.labels,
        "losses":      result.losses,
        "history":     result.history,
        "snapshots":   result.snapshots,
        "relabel_log": getattr(result, "relabel_log", []),
    }, result_path)

    print(f"\nAll outputs saved to: {args.out}/")


if __name__ == "__main__":
    main()