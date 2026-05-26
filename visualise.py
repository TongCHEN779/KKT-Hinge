"""
visualise.py
============
Plotting helpers and post-hoc evaluation for inverse-SVM search results
on image datasets.

Functions
---------
  plot_support_vectors(result, dataset, out_dir, class_names,
                       relabel_mask=None)        # gold border on relabel
  plot_loss_history(history, method, out_dir)
  plot_dual_coefficients(result, out_dir)
  plot_coreset_ranking(result, dataset, out_dir, class_names, top_k)
                                                  # legacy global top-k
  evaluate_kkt(model, result, num_classes, device)              → dict
  evaluate_sv_only_model(result, model, dataset, ...)           → (sv_acc, test_acc)
  print_evaluation_summary(model, result, dataset, num_classes,
                           device, sel_mask=None, kkt_stats=None,
                           sv_only_acc=None, sv_only_test=None)
"""

from __future__ import annotations
import math
import os
from typing import Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_utils import denormalise, load_dataset, filter_to_classes
from losses import ys_pm1


# ──────────────────────────────────────────────────────────────────────────────
# Support vector grid
# ──────────────────────────────────────────────────────────────────────────────

def plot_support_vectors(result,
                         dataset: str,
                         out_dir: str,
                         class_names: Optional[List[str]] = None,
                         max_show: int = 80,
                         filename: str = "support_vectors.png",
                         relabel_mask: Optional[np.ndarray] = None):
    """
    Render an image grid of the SVs (or top-k coreset) in `result.x`.

    Parameters
    ----------
    relabel_mask : optional bool array aligned with result.x.  Cells
        where the mask is True get a thick gold border and a "★"
        prefix in the title — used to mark synthetic SVs whose label
        was corrected by the searcher's `--relabel_every` mechanism.
    """
    N     = min(result.x.size(0), max_show)
    cols  = min(10, N)
    rows  = math.ceil(N / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.8))
    axes = np.array(axes).flatten()

    for i in range(N):
        img = denormalise(result.x[i], dataset)
        ax  = axes[i]
        ax.imshow(img, cmap="gray" if dataset == "mnist" else None,
                  vmin=0, vmax=1)
        c_val = result.c[i].item()
        lbl   = result.labels[i].item()
        name  = class_names[lbl] if class_names else str(lbl)
        is_relab = bool(relabel_mask is not None and relabel_mask[i])
        prefix   = "★ " if is_relab else ""
        ax.set_title(f"{prefix}c={c_val:.2f}\n{name}", fontsize=7,
                     color=("darkgoldenrod" if is_relab else "black"))
        if is_relab:
            # Keep axes visible to draw a coloured border
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("gold")
                spine.set_linewidth(2.0)
        else:
            ax.axis("off")

    for j in range(N, len(axes)):
        axes[j].axis("off")

    n_relab = (int(relabel_mask[:N].sum())
               if relabel_mask is not None else 0)
    title = "Found Support Vectors"
    if n_relab > 0:
        title += f"   (★ = {n_relab} re-labelled)"
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    path = os.path.join(out_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved → {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Loss history
# ──────────────────────────────────────────────────────────────────────────────

_KKT_KEYS = ["L1", "L2", "L3", "L4", "Lreg"]
_CE_KEYS  = ["L1_ce", "L4_ce", "lreg", "cls"]
_COLORS = ["royalblue", "tomato", "seagreen", "darkorange", "mediumpurple"]


def plot_loss_history(history: list,
                      method: str,
                      out_dir: str,
                      filename: str = "loss_history.png"):
    keys   = _KKT_KEYS if method == "kkt" else _CE_KEYS
    keys   = [k for k in keys if k in history[0]]
    steps  = [h["step"] for h in history]
    n      = len(keys)
    cols   = min(n, 4)
    rows   = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    axes = np.array(axes).flatten()

    for idx, (key, color) in enumerate(zip(keys, _COLORS)):
        vals = [h[key] for h in history]
        axes[idx].semilogy(steps, vals, color=color)
        axes[idx].set_title(key)
        axes[idx].set_xlabel("step")
        axes[idx].grid(True, alpha=0.3)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"Loss Components — {method.upper()} method")
    plt.tight_layout()
    path = os.path.join(out_dir, filename)
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved → {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Dual coefficients
# ──────────────────────────────────────────────────────────────────────────────

def plot_dual_coefficients(result,
                            out_dir: str,
                            filename: str = "dual_coefficients.png"):
    c      = result.c.numpy()
    labels = result.labels.numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.bar(range(len(c)), c, color="steelblue", alpha=0.8)
    ax1.set_xlabel("Index i")
    ax1.set_ylabel("c_i")
    ax1.set_title("Dual Coefficients")
    ax1.grid(True, axis="y", alpha=0.3)

    sc = ax2.scatter(range(len(c)), c, c=labels, cmap="tab10", s=50, alpha=0.9)
    plt.colorbar(sc, ax=ax2, label="class")
    ax2.set_xlabel("Index i")
    ax2.set_ylabel("c_i")
    ax2.set_title("Dual Coefficients (coloured by class)")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, filename)
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved → {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Coreset ranking (Mode 2 specific)
# ──────────────────────────────────────────────────────────────────────────────

def plot_coreset_ranking(result,
                          dataset: str,
                          out_dir: str,
                          class_names: Optional[List[str]] = None,
                          top_k: int = 40,
                          filename: str = "coreset_top.png"):
    """
    Show the top-k samples by dual coefficient magnitude.
    These are the samples that the network identifies as support vectors.
    """
    c      = result.c
    sorted_idx = c.argsort(descending=True)[:top_k]

    sub = type("R", (), {
        "x":      result.x[sorted_idx],
        "c":      result.c[sorted_idx],
        "labels": result.labels[sorted_idx],
    })()

    plot_support_vectors(sub, dataset, out_dir, class_names,
                         max_show=top_k, filename=filename)

    # Also save a histogram of all c values
    fig, ax = plt.subplots(figsize=(7, 3))
    # ax.hist(c.numpy(), bins=50, color="steelblue", alpha=0.8)
    ax.axvline(c[sorted_idx[-1]].item(), color="red", linestyle="--",
               label=f"top-{top_k} threshold")
    ax.set_xlabel("c_i")
    ax.set_ylabel("count")
    ax.set_title("Distribution of Dual Coefficients (Coreset mode)")
    ax.legend()
    plt.tight_layout()
    hist_path = os.path.join(out_dir, "coreset_c_histogram.png")
    plt.savefig(hist_path, dpi=120)
    plt.close()
    print(f"Saved → {hist_path}")


# ──────────────────────────────────────────────────────────────────────────────
# KKT post-hoc evaluation
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_kkt(model, result, num_classes: int,
                 device: torch.device) -> dict:
    """
    Compute KKT violation statistics post-hoc.
    Works for both methods (uses the final x and c).
    """
    x      = result.x.to(device)
    c      = result.c.to(device)
    labels = result.labels.to(device)
    y      = ys_pm1(labels, num_classes).to(device)
    w_L    = model.w_L

    phi    = model.phi(x)                    # (N, D)
    logits = phi @ w_L.T                     # (N, K)

    # Estimate bias from mean logit
    b      = logits.mean(dim=0)
    margin = y * (logits - b.unsqueeze(0)) - 1.0   # (N, K)

    active              = (c > 1e-3).sum().item()
    mean_kkt_violation  = (c.unsqueeze(1) * margin).abs().mean().item()

    # Primal stationarity: ‖w_L − Σ c_i y_i φ_i‖ / ‖w_L‖
    cy    = c.unsqueeze(1) * y
    w_hat = torch.einsum("nk,nd->kd", cy, phi)
    primal_residual = (w_L - w_hat).norm().item() / (w_L.norm().item() + 1e-8)

    stats = {
        "n_active":         active,
        "n_total":          len(c),
        "mean_kkt_violation": mean_kkt_violation,
        "primal_residual":  primal_residual,
    }

    print("\n── KKT post-hoc evaluation ──────────────────────────────")
    print(f"  Active support vectors (c > 1e-3) : {active} / {len(c)}")
    print(f"  Mean complementarity violation    : {mean_kkt_violation:.6f}")
    print(f"  Primal residual ‖w_L − Σcyφ‖/‖w_L‖: {primal_residual:.6f}")
    print("─────────────────────────────────────────────────────────")
    return stats


# ──────────────────────────────────────────────────────────────────────────────
# SV-only retrained-model gauge
# ──────────────────────────────────────────────────────────────────────────────

def _train_subset_model(model_template: nn.Module,
                         x_subset: torch.Tensor,
                         y_subset: torch.Tensor,
                         dataset: str,
                         num_classes: int,
                         device: torch.device,
                         data_root: str = "./data",
                         epochs: int = 30,
                         lr: float = 1e-3,
                         batch_size: int = 64,
                         class_pair: Optional[Tuple[int, int]] = None,
                         ) -> Tuple[Optional[float], Optional[float]]:
    """
    Train a fresh model (same architecture as `model_template`) on
    `(x_subset, y_subset)`, then return (train_acc_on_subset, test_acc).

    If `class_pair = (a, b)` is given, the test set is filtered to the
    two specified original-dataset classes and the labels remapped to
    {0, 1} so the binary classifier is evaluated on the matching task.
    """
    if x_subset.size(0) < num_classes:
        return None, None

    feature_dim = getattr(model_template, "feature_dim", 128)
    if dataset == "mnist":
        from train_hinge import MNISTNet
        fresh = MNISTNet(num_classes=num_classes,
                          feature_dim=feature_dim).to(device)
    else:
        from train_hinge import CIFAR10Net
        fresh = CIFAR10Net(num_classes=num_classes,
                            feature_dim=feature_dim).to(device)

    from train_hinge import multiclass_hinge_loss

    ds     = TensorDataset(x_subset.float(), y_subset.long())
    loader = DataLoader(ds, batch_size=min(batch_size, len(x_subset)),
                        shuffle=True, num_workers=0, pin_memory=True)
    opt    = optim.AdamW(fresh.parameters(), lr=lr, weight_decay=1e-4)
    sch    = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    fresh.train()
    for ep in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = multiclass_hinge_loss(fresh(xb), yb)
            loss.backward()
            opt.step()
        sch.step()
    fresh.eval()

    with torch.no_grad():
        correct = total = 0
        for xb, yb in DataLoader(ds, batch_size=512, shuffle=False):
            xb, yb = xb.to(device), yb.to(device)
            correct += (fresh(xb).argmax(1) == yb).sum().item()
            total   += xb.size(0)
        train_acc = correct / total

        # Test set, optionally filtered to the binary subset
        test_ds     = load_dataset(dataset, data_root, train=False)
        test_loader = DataLoader(test_ds, batch_size=512, shuffle=False,
                                  num_workers=2, pin_memory=True)
        correct = total = 0
        for xb, yb in test_loader:
            if class_pair is not None:
                xb, yb = filter_to_classes(xb, yb,
                                             class_pair[0], class_pair[1])
                if xb.size(0) == 0:
                    continue
            xb, yb = xb.to(device), yb.to(device)
            correct += (fresh(xb).argmax(1) == yb).sum().item()
            total   += xb.size(0)
        test_acc = correct / max(total, 1)

    return train_acc, test_acc


def evaluate_sv_only_model(result,
                            model_template: nn.Module,
                            dataset: str,
                            num_classes: int,
                            device: torch.device,
                            **kwargs,
                            ) -> Tuple[Optional[float], Optional[float]]:
    """
    Quick compression-quality readout: train a fresh model on the SVs
    in (result.x, result.labels) and evaluate on the held-out test set.
    """
    return _train_subset_model(
        model_template, result.x, result.labels,
        dataset, num_classes, device, **kwargs)


def evaluate_random_baseline(model_template: nn.Module,
                              dataset: str,
                              num_classes: int,
                              n_samples: int,
                              device: torch.device,
                              data_root: str = "./data",
                              seed: int = 12345,
                              epochs: int = 30,
                              lr: float = 1e-3,
                              batch_size: int = 64,
                              class_pair: Optional[Tuple[int, int]] = None,
                              ) -> Tuple[Optional[float], Optional[float]]:
    """
    Apples-to-apples baseline for the SV-only gauge: train a fresh
    model on a STRATIFIED random subset of the training set whose size
    matches the SV count, then evaluate on the same test set.

    If `class_pair` is given, the random subset is drawn from (and the
    test set evaluated on) the BINARY two-class subset only — matching
    the rest of the pipeline when --classes is in effect.
    """
    if n_samples < num_classes:
        return None, None

    train_ds = load_dataset(dataset, data_root, train=True)
    full_loader = DataLoader(train_ds, batch_size=4096, shuffle=False,
                              num_workers=2, pin_memory=False)
    all_x: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
    for xb, yb in full_loader:
        all_x.append(xb)
        all_y.append(yb)
    full_x = torch.cat(all_x)
    full_y = torch.cat(all_y)

    # Restrict to the binary subset BEFORE stratified sampling
    if class_pair is not None:
        full_x, full_y = filter_to_classes(full_x, full_y,
                                            class_pair[0], class_pair[1])

    rng = np.random.RandomState(seed)
    indices: list[int] = []
    per_class = n_samples // num_classes
    remainder = n_samples %  num_classes
    y_np = full_y.numpy()
    for k in range(num_classes):
        cls_idx = np.where(y_np == k)[0]
        n_k = min(per_class + (1 if k < remainder else 0), len(cls_idx))
        if n_k > 0:
            indices.extend(
                rng.choice(cls_idx, size=n_k, replace=False).tolist())
    if len(indices) < n_samples:
        already   = set(indices)
        remaining = [i for i in range(len(y_np)) if i not in already]
        rng.shuffle(remaining)
        indices.extend(remaining[: n_samples - len(indices)])
    idx = torch.tensor(indices, dtype=torch.long)

    return _train_subset_model(
        model_template, full_x[idx], full_y[idx],
        dataset, num_classes, device,
        data_root  = data_root,
        epochs     = epochs,
        lr         = lr,
        batch_size = batch_size,
        class_pair = class_pair,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Combined evaluation summary
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def print_evaluation_summary(model: nn.Module,
                              result,
                              dataset: str,
                              num_classes: int,
                              device: torch.device,
                              sel_mask: Optional[np.ndarray] = None,
                              kkt_stats: Optional[dict] = None,
                              sv_only_acc: Optional[float] = None,
                              sv_only_test: Optional[float] = None,
                              random_train_acc: Optional[float] = None,
                              random_test_acc: Optional[float] = None,
                              select_mode: Optional[str] = None,
                              class_pair: Optional[Tuple[int, int]] = None,
                              data_root: str = "./data") -> None:
    """
    Print a comprehensive overview to stdout: pool size, selection,
    per-class breakdown, re-label events, KKT residuals, and the
    SV-only retrained-model accuracy if available.

    The original model's full-train and test accuracy are also computed
    here so the reader can compare the SV-only numbers against them.
    """
    sv_y = result.labels.cpu().numpy()
    if sel_mask is None:
        sel_mask = np.ones(len(sv_y), dtype=bool)
    sel_y = sv_y[sel_mask]
    n_pool = len(sv_y)
    n_sel  = int(sel_mask.sum())

    # Original model accuracy (for comparison).
    # When the user has restricted to a binary subset (--classes A,B),
    # the BinaryRestrictedModel wrapper expects labels in {0, 1}, so we
    # filter and remap test samples on the fly.
    test_ds = load_dataset(dataset, data_root, train=False)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False,
                              num_workers=2, pin_memory=True)
    correct = total = 0
    for xb, yb in test_loader:
        if class_pair is not None:
            xb, yb = filter_to_classes(xb, yb, class_pair[0], class_pair[1])
            if xb.size(0) == 0:
                continue
        xb, yb = xb.to(device), yb.to(device)
        correct += (model(xb).argmax(1) == yb).sum().item()
        total   += xb.size(0)
    orig_test_acc = correct / max(total, 1)

    print("\n══════════════════════════════════════════════════════════")
    print("  EVALUATION SUMMARY")
    print("══════════════════════════════════════════════════════════")
    sel_tag = (select_mode
               if select_mode in ("top", "medium", "bottom", "even",
                                    "quantile", "uniform")
               else "top")
    print(f"  Pool size:         {n_pool}")
    print(f"  Coreset / SVs:     {n_sel}"
          + (f"  ({sel_tag}-{n_sel} of {n_pool})" if n_sel < n_pool else ""))
    if num_classes > 1:
        print(f"  Per-class selected:")
        for k in range(num_classes):
            n_k = int((sel_y == k).sum())
            print(f"    class {k}: {n_k:>4d}")

    relabel_log = getattr(result, "relabel_log", []) or []
    if relabel_log:
        n_total = sum(n for _, n in relabel_log)
        steps_str = ", ".join(f"{s}(+{n})" for s, n in relabel_log[:6])
        if len(relabel_log) > 6:
            steps_str += ", …"
        print(f"\n  Re-labelled SVs:   {n_total}")
        print(f"    events: {steps_str}")

    if kkt_stats:
        print(f"\n  KKT (over selected):")
        print(f"    active (c>1e-3):           "
              f"{kkt_stats.get('n_active', 0)} / {kkt_stats.get('n_total', n_sel)}")
        print(f"    mean complementarity:      "
              f"{kkt_stats.get('mean_kkt_violation', float('nan')):.6f}")
        print(f"    primal residual ‖w−Σcyφ‖:  "
              f"{kkt_stats.get('primal_residual', float('nan')):.6f}")

    print(f"\n  Original model (test set):    {orig_test_acc:.4f}")
    if sv_only_acc is not None:
        print(f"  SV-only retrained model:")
        print(f"    train acc (on SVs):         {sv_only_acc:.4f}")
        if sv_only_test is not None:
            print(f"    test  acc (full test set):  {sv_only_test:.4f}")
            gap = orig_test_acc - sv_only_test
            print(f"    test gap vs original:        {gap:+.4f}")
    if random_train_acc is not None:
        print(f"  Random baseline  (size-matched, stratified):")
        print(f"    train acc (on subset):      {random_train_acc:.4f}")
        if random_test_acc is not None:
            print(f"    test  acc (full test set):  {random_test_acc:.4f}")
            if sv_only_test is not None:
                margin = sv_only_test - random_test_acc
                print(f"    SV-vs-random advantage:      {margin:+.4f}")
    print("══════════════════════════════════════════════════════════")
