"""
sweep_eval.py
=============
Hyperparameter sweep for evaluating a coreset / synthetic / random
training subset against the held-out test set.

Loads a `result.pt` produced by `run_search.py`, reconstructs the
selected support-vector / coreset subset (or builds a size-matched
random / full-training comparator), then trains a fresh network from
scratch over a Cartesian grid of (lr, batch_size, weight_decay,
epochs, optimizer, loss) configurations.  Returns the **best test
accuracy** for each source plus a CSV of every (config, accuracy) pair
for downstream analysis.

Why this matters
----------------
The fixed-hyperparameter readouts emitted by `run_search.py --sv_eval`
and `--random_eval` answer "what does this dataset score under one
arbitrary set of training knobs?".  That's a noisy yardstick — the
*best* achievable accuracy at a given dataset budget is usually a
much fairer comparison between an SV-selected coreset and a random
baseline, because each source might prefer different optima.

Usage
-----
    # Sweep on the SVs from a search result
    python sweep_eval.py --result results/mnist/result.pt \\
        --dataset mnist --source sv \\
        --out results/mnist/sweep_sv.csv

    # Compare all sources at once (sv / random / full training set as
    # an upper bound)
    python sweep_eval.py --result results/mnist/result.pt \\
        --dataset mnist --source all \\
        --out results/mnist/sweep_all.csv

    # Custom grid (override any of the lists)
    python sweep_eval.py --result results/mnist/result.pt --source sv \\
        --dataset mnist --out results/mnist/sweep_sv.csv \\
        --lrs 1e-4 5e-4 1e-3 5e-3 1e-2 \\
        --batch_sizes 16 32 64 128 \\
        --weight_decays 0 1e-5 1e-4 \\
        --epochs 30 60 100 \\
        --optimizers adamw sgd \\
        --losses hinge ce

The script auto-detects binary-restricted runs (those produced with
`--classes A,B`) via the `binary_classes` field in `result.pt` and
filters the random / full sources to the same two-class subset for an
apples-to-apples comparison.
"""

from __future__ import annotations
import argparse
import csv
import itertools
import os
import time
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from data_utils  import (load_dataset, get_num_classes,
                          filter_to_classes)
from train_hinge import (MNISTNet, CIFAR10Net, multiclass_hinge_loss,
                          BinaryRestrictedModel)
from searcher    import select_balanced_topk
from adversarial import pgd_attack, autoattack_accuracy, DATASET_STATS


# ─────────────────────────────────────────────────────────────────────────────
# Subset construction
# ─────────────────────────────────────────────────────────────────────────────

def _load_full_train(dataset: str, data_root: str
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Materialise the entire (normalised) training set as a tensor pair."""
    ds = load_dataset(dataset, data_root, train=True)
    loader = DataLoader(ds, batch_size=4096, shuffle=False, num_workers=2)
    xs, ys = [], []
    for xb, yb in loader:
        xs.append(xb); ys.append(yb)
    return torch.cat(xs), torch.cat(ys)


def _stratified_random_subset(full_x: torch.Tensor,
                                full_y: torch.Tensor,
                                n: int,
                                num_classes: int,
                                seed: int
                                ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Draw `n` stratified-random samples (size-matched to the SV count)."""
    rng = np.random.RandomState(seed)
    per_class = n // num_classes
    rem       = n %  num_classes
    y_np = full_y.cpu().numpy()
    indices: list[int] = []
    for k in range(num_classes):
        cls = np.where(y_np == k)[0]
        n_k = min(per_class + (1 if k < rem else 0), len(cls))
        if n_k > 0:
            indices.extend(rng.choice(cls, size=n_k, replace=False).tolist())
    if len(indices) < n:
        already = set(indices)
        rest = [i for i in range(len(y_np)) if i not in already]
        rng.shuffle(rest)
        indices.extend(rest[: n - len(indices)])
    idx = torch.tensor(indices, dtype=torch.long)
    return full_x[idx], full_y[idx]


def build_subset(source: str,
                  ckpt: dict,
                  dataset: str,
                  num_classes: int,
                  data_root: str,
                  seed: int,
                  binary_classes: Optional[Tuple[int, int]],
                  coreset_select: Optional[str] = None,
                  num_support:    Optional[int] = None,
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return (x, y) for the chosen source.

      sv      — selected support vectors / coreset points from result.pt.
                Selection priority:
                  1. If `coreset_select` AND `num_support` are given,
                     apply  select_balanced_topk(c, y, num_support,
                     mode=coreset_select)  fresh on the loaded pool.
                  2. Else if ckpt['sel_mask'] exists, use that.
                  3. Else use the full saved pool.
      random  — stratified-random subset of the training set, size-matched
                to the SV selection.
      full    — entire training set (upper bound on attainable accuracy).
    """
    if source == "sv":
        x = ckpt["x"].float()
        y = ckpt["labels"].long()
        c = ckpt["c"].float()

        if coreset_select is not None and num_support is not None \
                and num_support < x.size(0):
            mask_np = select_balanced_topk(
                c, y, num_support, num_classes, mode=coreset_select)
            sel_t = torch.tensor(mask_np, dtype=torch.bool)
            x, y  = x[sel_t], y[sel_t]
        else:
            sel = ckpt.get("sel_mask", None)
            if sel is not None:
                sel_t = (torch.tensor(sel, dtype=torch.bool)
                         if not isinstance(sel, torch.Tensor) else sel.bool())
                x, y = x[sel_t], y[sel_t]
        return x, y

    # random / full both need the original training set, optionally filtered
    full_x, full_y = _load_full_train(dataset, data_root)
    if binary_classes is not None:
        full_x, full_y = filter_to_classes(full_x, full_y, *binary_classes)

    if source == "full":
        return full_x.float(), full_y.long()

    # random: match the SV-selection count (priority: explicit override,
    # else saved sel_mask, else full pool size).
    if num_support is not None and num_support < int(ckpt["c"].numel()):
        n = num_support
    else:
        sel = ckpt.get("sel_mask", None)
        if sel is not None:
            n = int(np.asarray(sel).sum())
        else:
            n = int(ckpt["c"].numel())
    return _stratified_random_subset(full_x, full_y, n, num_classes, seed)


# ─────────────────────────────────────────────────────────────────────────────
# Test-set loader
# ─────────────────────────────────────────────────────────────────────────────

def make_test_loader(dataset: str,
                      data_root: str,
                      binary_classes: Optional[Tuple[int, int]],
                      batch_size: int = 512) -> DataLoader:
    test_ds = load_dataset(dataset, data_root, train=False)
    if binary_classes is None:
        return DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                           num_workers=2, pin_memory=True)

    # Materialise + filter once (CIFAR/MNIST test sets are small)
    loader = DataLoader(test_ds, batch_size=4096, shuffle=False,
                         num_workers=2)
    xs, ys = [], []
    for xb, yb in loader:
        xs.append(xb); ys.append(yb)
    full_x = torch.cat(xs); full_y = torch.cat(ys)
    fx, fy = filter_to_classes(full_x, full_y, *binary_classes)
    return DataLoader(TensorDataset(fx, fy), batch_size=batch_size,
                       shuffle=False, num_workers=0, pin_memory=True)


# ─────────────────────────────────────────────────────────────────────────────
# Train + evaluate one configuration
# ─────────────────────────────────────────────────────────────────────────────

def _make_fresh_model(dataset: str, num_classes: int, feature_dim: int):
    if dataset == "mnist":
        return MNISTNet(num_classes=num_classes, feature_dim=feature_dim)
    return CIFAR10Net(num_classes=num_classes, feature_dim=feature_dim)


def _per_sample_loss(logits, targets, loss_name, hinge_margin=1.0,
                     label_smoothing=0.0):
    if loss_name == "hinge":
        return multiclass_hinge_loss(logits, targets, hinge_margin)
    if loss_name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)(logits, targets)
    raise ValueError(f"Unknown loss: {loss_name!r}")


def train_and_eval(x: torch.Tensor,
                    y: torch.Tensor,
                    dataset: str,
                    num_classes: int,
                    test_loader: DataLoader,
                    device: torch.device,
                    *,
                    lr: float,
                    batch_size: int,
                    weight_decay: float,
                    epochs: int,
                    optimizer: str,
                    loss: str,
                    feature_dim: int,
                    seed: int,
                    # ── Direction 2: robust evaluation ───────────────────
                    robust_eval: bool   = False,
                    robust_eps:  float  = 8.0 / 255,
                    robust_alpha: float = 2.0 / 255,
                    robust_steps: int   = 20,
                    ) -> Tuple[float, float, Optional[float]]:
    """
    Fresh model, train on (x, y).  Returns (train_acc, test_acc, robust_acc).
    `robust_acc` is None unless robust_eval=True, in which case it is the
    PGD-K accuracy on the test set (L∞ attack in pixel space).
    """
    torch.manual_seed(seed)
    model = _make_fresh_model(dataset, num_classes, feature_dim).to(device)

    ds = TensorDataset(x.float(), y.long())
    loader = DataLoader(ds, batch_size=min(batch_size, len(x)),
                        shuffle=True, num_workers=0, pin_memory=True,
                        drop_last=False)

    if optimizer == "adamw":
        opt = optim.AdamW(model.parameters(), lr=lr,
                           weight_decay=weight_decay)
    elif optimizer == "sgd":
        opt = optim.SGD(model.parameters(), lr=lr,
                         weight_decay=weight_decay, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer!r}")
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            l = _per_sample_loss(model(xb), yb, loss)
            l.backward()
            opt.step()
        sch.step()
    model.eval()

    with torch.no_grad():
        correct = total = 0
        for xb, yb in DataLoader(ds, batch_size=512, shuffle=False):
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
            total   += xb.size(0)
        train_acc = correct / max(total, 1)

        correct = total = 0
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
            total   += xb.size(0)
        test_acc = correct / max(total, 1)

    # ── Robust accuracy (PGD-K on test set) ────────────────────────────────
    robust_acc: Optional[float] = None
    if robust_eval and dataset in DATASET_STATS:
        correct = total = 0
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            with torch.enable_grad():
                xb_adv = pgd_attack(model, xb, yb, dataset,
                                     eps=robust_eps, alpha=robust_alpha,
                                     steps=robust_steps)
            with torch.no_grad():
                correct += (model(xb_adv).argmax(1) == yb).sum().item()
                total   += xb.size(0)
        robust_acc = correct / max(total, 1)

    return train_acc, test_acc, robust_acc


# ─────────────────────────────────────────────────────────────────────────────
# Sweep one source
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_checkpoint(ckpt_path: str,
                          dataset: str,
                          num_classes_full: int,
                          binary_classes: Optional[Tuple[int, int]],
                          test_loader: DataLoader,
                          device: torch.device,
                          feature_dim: int,
                          robust_eval:  bool = False,
                          robust_eps:   float = 8.0 / 255,
                          robust_alpha: float = 2.0 / 255,
                          robust_steps: int   = 20,
                          autoattack:   bool = False,
                          aa_version:   str  = "std") -> dict:
    """
    Load the pretrained checkpoint and evaluate clean + (optional) PGD-K
    robust accuracy on the (binary-filtered) test set.  No training —
    the checkpoint already represents the best achievable on the full
    training set, so re-sweeping over a 60K-sample dataset would be
    both wasteful and worse than the trained model.
    """
    if dataset == "mnist":
        ModelCls = MNISTNet
    else:
        ModelCls = CIFAR10Net

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_args  = state.get("args", {})
    fdim        = saved_args.get("feature_dim", feature_dim)
    model       = ModelCls(num_classes=num_classes_full, feature_dim=fdim)
    model.load_state_dict(state["model_state"])
    model = model.to(device).eval()

    if binary_classes is not None:
        model = BinaryRestrictedModel(model, *binary_classes).to(device).eval()

    with torch.no_grad():
        correct = total = 0
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
            total   += xb.size(0)
        test_acc = correct / max(total, 1)

    rob_acc: Optional[float] = None
    if robust_eval and dataset in DATASET_STATS:
        correct = total = 0
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            with torch.enable_grad():
                xb_adv = pgd_attack(model, xb, yb, dataset,
                                     eps=robust_eps, alpha=robust_alpha,
                                     steps=robust_steps)
            with torch.no_grad():
                correct += (model(xb_adv).argmax(1) == yb).sum().item()
                total   += xb.size(0)
        rob_acc = correct / max(total, 1)

    aa_acc: Optional[float] = None
    if autoattack and dataset in DATASET_STATS:
        print(f"  running AutoAttack ({aa_version}) on full ckpt …")
        aa_acc = autoattack_accuracy(
            model, test_loader, dataset, device,
            eps=robust_eps, version=aa_version, verbose=False)

    print(f"\n──[ source=full: pretrained ckpt {ckpt_path} ]──────────")
    msg = f"  test={test_acc:.4f}"
    if rob_acc is not None:
        msg += f"   robust(PGD-{robust_steps},ε={robust_eps:.3f})={rob_acc:.4f}"
    if aa_acc is not None:
        msg += f"   AutoAttack({aa_version})={aa_acc:.4f}"
    msg += "  (no sweep — checkpoint accuracy as upper bound)"
    print(msg)

    return {
        "best": dict(source="full", lr=None, batch_size=None,
                     weight_decay=None, epochs=None, optimizer="ckpt",
                     loss="ckpt", n_train="full", train_acc=None,
                     test_acc=test_acc, robust_test_acc=rob_acc,
                     autoattack_acc=aa_acc, elapsed_s=0.0),
        "rows": [],
    }


def sweep_source(source: str,
                  ckpt: dict,
                  args,
                  num_classes: int,
                  binary_classes: Optional[Tuple[int, int]],
                  test_loader: DataLoader,
                  device: torch.device) -> dict:
    """Run the full grid for one source.  Returns best record + all rows."""
    x, y = build_subset(source, ckpt, args.dataset, num_classes,
                         args.data_root, args.seed, binary_classes,
                         coreset_select = args.coreset_select,
                         num_support    = args.num_support)
    n = x.size(0)
    print(f"\n──[ source={source}: {n} samples, K={num_classes} ]──────────")

    grid = list(itertools.product(args.lrs, args.batch_sizes,
                                    args.weight_decays, args.epochs,
                                    args.optimizers, args.losses))
    rows: list[dict] = []
    best = {"test_acc": -1.0}

    for i, (lr, bs, wd, ep, optn, lossn) in enumerate(grid, 1):
        cfg = dict(source=source, lr=lr, batch_size=bs,
                   weight_decay=wd, epochs=ep, optimizer=optn,
                   loss=lossn, n_train=n)
        t0 = time.time()
        try:
            tr_acc, te_acc, rob_acc = train_and_eval(
                x, y, args.dataset, num_classes, test_loader, device,
                lr=lr, batch_size=bs, weight_decay=wd, epochs=ep,
                optimizer=optn, loss=lossn,
                feature_dim=args.feature_dim, seed=args.seed,
                robust_eval  = args.robust_eval,
                robust_eps   = args.robust_eps,
                robust_alpha = args.robust_alpha,
                robust_steps = args.robust_steps)
        except Exception as e:
            print(f"  [{i:3d}/{len(grid)}] {cfg}  →  ERROR: {e}")
            continue
        cfg.update(train_acc=tr_acc, test_acc=te_acc,
                    robust_test_acc=rob_acc,
                    elapsed_s=round(time.time() - t0, 1))
        rows.append(cfg)
        marker = " ★ NEW BEST" if te_acc > best["test_acc"] else ""
        rob_str = (f" rob={rob_acc:.4f}" if rob_acc is not None else "")
        print(f"  [{i:3d}/{len(grid)}] "
              f"lr={lr:.0e} bs={bs:>3d} wd={wd:.0e} ep={ep:>3d} "
              f"{optn:>5s} {lossn:>5s}  →  "
              f"tr={tr_acc:.4f} te={te_acc:.4f}{rob_str}  "
              f"({cfg['elapsed_s']:.1f}s){marker}")
        if te_acc > best["test_acc"]:
            best = dict(cfg)

    # ── Optional AutoAttack on the best-of-grid model ─────────────────────
    # AutoAttack is too expensive to run on every grid config, so we use
    # PGD for ranking during the sweep and AutoAttack only on the winner
    # for the headline robust-accuracy number.  Re-train the winning
    # config once (same seed → same model) then attack.
    if args.autoattack and best.get("test_acc", -1) >= 0:
        print(f"\n  [{source}] running AutoAttack on best-of-grid model …")
        from train_hinge import MNISTNet, CIFAR10Net, multiclass_hinge_loss
        torch.manual_seed(args.seed)
        ModelCls = MNISTNet if args.dataset == "mnist" else CIFAR10Net
        fresh = ModelCls(num_classes=num_classes,
                          feature_dim=args.feature_dim).to(device)
        ds = TensorDataset(x.float(), y.long())
        loader = DataLoader(ds,
                             batch_size=min(best["batch_size"], len(x)),
                             shuffle=True, num_workers=0, pin_memory=True)
        if best["optimizer"] == "adamw":
            opt = optim.AdamW(fresh.parameters(), lr=best["lr"],
                               weight_decay=best["weight_decay"])
        else:
            opt = optim.SGD(fresh.parameters(), lr=best["lr"],
                             weight_decay=best["weight_decay"], momentum=0.9)
        sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=best["epochs"])
        fresh.train()
        for _ in range(best["epochs"]):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                _per_sample_loss(fresh(xb), yb, best["loss"]).backward()
                opt.step()
            sch.step()
        fresh.eval()
        aa = autoattack_accuracy(
            fresh, test_loader, args.dataset, device,
            eps=args.robust_eps, version=args.aa_version,
            batch_size=min(args.batch_sizes), verbose=False)
        best["autoattack_acc"] = aa
        print(f"  [{source}] AutoAttack ({args.aa_version}): {aa:.4f}")

    return {"best": best, "rows": rows}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Hyperparameter sweep for SV / coreset / random / full "
                    "training-subset evaluation.")
    p.add_argument("--result",   required=True,
                   help="result.pt produced by run_search.py")
    p.add_argument("--dataset",  default="mnist",
                   choices=["mnist", "cifar10"])
    p.add_argument("--data_root", default="./data")
    p.add_argument("--source",   default="sv",
                   choices=["sv", "random", "full", "all"],
                   help="sv: selected SVs from --result.  "
                        "random: stratified random subset of the same size.  "
                        "full: pretrained checkpoint accuracy (NO sweep — "
                        "uses --ckpt directly; the checkpoint already IS "
                        "the best the full training set can offer).  "
                        "all: sweep sv + random, plus full from checkpoint.")
    p.add_argument("--ckpt",   default=None,
                   help="Pretrained checkpoint path used for the 'full' "
                        "source.  Defaults to the ckpt path saved in "
                        "result.pt's config.")
    p.add_argument("--out",      default=None,
                   help="CSV path for the (config, accuracy) rows.")
    p.add_argument("--seed",     type=int,   default=42,
                   help="Seed used for the stratified random baseline AND "
                        "the from-scratch training of each subset.  -1 = "
                        "pick a time-based random seed (printed for "
                        "reproducibility).")
    p.add_argument("--feature_dim", type=int, default=128)

    # ── Phase-2 selection sources ────────────────────────────────────────
    # Three ways to pick which subset of the result.pt pool the sweep
    # uses for the 'sv' source, listed in priority order:
    #   1. --selection PATH   — load a pre-computed selection_*.pt from
    #                            view_selection.py.  Use this when you've
    #                            already done Phase 2a and don't want to
    #                            redo selection.
    #   2. --coreset_select / --num_support  — apply select_balanced_topk
    #                            on the fly.  Useful for sweeping the
    #                            slicing strategy too.
    #   3. (neither)          — fall back to the sel_mask saved in
    #                            result.pt by run_search.py.
    p.add_argument("--selection", default=None,
                   help="Path to a selection_*.pt produced by "
                        "view_selection.py.  When given, uses its "
                        "sel_mask directly; --coreset_select / "
                        "--num_support are ignored.")
    p.add_argument("--coreset_select", default=None,
                   choices=[None, "top", "medium", "bottom", "even",
                             "quantile", "uniform"],
                   help="Apply select_balanced_topk on the loaded pool "
                        "with this slicing mode.  Combine with "
                        "--num_support.  Ignored if --selection is set.\n"
                        "  quantile : per-class samples at the "
                        "i/n_k-quantiles of c (uniform in CDF).\n"
                        "  uniform  : per-class samples uniformly spaced "
                        "in the c VALUE RANGE [c_min, c_max] (uniform "
                        "in value, distinct from quantile when c is "
                        "non-uniformly distributed).")
    p.add_argument("--num_support",    type=int, default=None,
                   help="Selection size for the on-the-fly mode above.  "
                        "Ignored if --selection is set.")

    # ── hyperparameter grid (any list can be overridden) ─────────────────
    p.add_argument("--lrs",            type=float, nargs="+",
                   default=[1e-4, 5e-4, 1e-3, 5e-3])
    p.add_argument("--batch_sizes",    type=int,   nargs="+",
                   default=[16, 64, 128])
    p.add_argument("--weight_decays",  type=float, nargs="+",
                   default=[0.0, 1e-4])
    p.add_argument("--epochs",         type=int,   nargs="+",
                   default=[30, 60])
    p.add_argument("--optimizers",     nargs="+",
                   default=["adamw"], choices=["adamw", "sgd"])
    p.add_argument("--losses",         nargs="+",
                   default=["ce"], choices=["hinge", "ce"])

    # ── Direction 2: robust-accuracy evaluation ──────────────────────────
    p.add_argument("--robust_eval", action="store_true",
                   help="After each fresh-model retraining (and for the "
                        "pretrained checkpoint), run PGD-K on the test "
                        "set and report robust accuracy alongside clean.  "
                        "Adds a `robust_test_acc` column to the CSV.")
    p.add_argument("--robust_eps",   type=float, default=8.0 / 255,
                   help="(robust_eval) L∞ perturbation budget in pixel "
                        "space.  Standard: 8/255 (CIFAR-10), 0.3 (MNIST).")
    p.add_argument("--robust_alpha", type=float, default=2.0 / 255,
                   help="(robust_eval) PGD step size.")
    p.add_argument("--robust_steps", type=int,   default=20,
                   help="(robust_eval) PGD steps.  20 is the std "
                        "for evaluation; 7 is typical for training.")
    p.add_argument("--autoattack",   action="store_true",
                   help="In addition to PGD, run AutoAttack (Croce & "
                        "Hein 2020) on the BEST-per-source model.  "
                        "Slower but the gold std for robust eval — "
                        "ensembles APGD-CE, APGD-DLR, FAB, Square.  "
                        "Requires `pip install autoattack`.  Only the "
                        "best-of-grid checkpoint per source is attacked "
                        "(running AutoAttack on every grid config would "
                        "be prohibitively expensive).")
    p.add_argument("--aa_version",   default="std",
                   choices=["std", "rand", "plus"])
    return p


def main():
    import time
    args = build_parser().parse_args()
    # Resolve a time-based random seed if --seed=-1.  Same convention as
    # run_dm_match.py: print the resolved value so the run is still
    # reproducible — re-running with --seed <printed value> recovers the
    # same random baseline and training trajectory.
    if args.seed < 0:
        args.seed = int(time.time() * 1000) % (2**32 - 1)
        print(f"[seed] --seed=-1 → using time-based random seed {args.seed}; "
              f"re-run with --seed {args.seed} to reproduce.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}   Dataset: {args.dataset}   "
          f"Source: {args.source}")

    # ── Load result.pt and detect binary restriction ─────────────────────
    ckpt = torch.load(args.result, map_location="cpu", weights_only=False)
    binary_classes = ckpt.get("binary_classes", None)
    if binary_classes is not None:
        binary_classes = tuple(binary_classes)
        num_classes = 2
        num_classes_full = get_num_classes(args.dataset)
        print(f"  binary subset: classes {binary_classes}  → K=2")
    else:
        num_classes = num_classes_full = get_num_classes(args.dataset)

    # ── Load a saved selection if --selection is given ────────────────────
    # Highest priority: stomp the ckpt's sel_mask with the loaded one and
    # disable the on-the-fly --coreset_select overrides.
    if args.selection is not None:
        sel_data = torch.load(args.selection, map_location="cpu",
                               weights_only=False)
        if "sel_mask" not in sel_data:
            raise SystemExit(f"--selection {args.selection!r} does not "
                             f"contain 'sel_mask'")
        # Sanity check: warn if the selection wasn't built from this pool.
        src = sel_data.get("source_result")
        if src and os.path.abspath(src) != os.path.abspath(args.result):
            print(f"  [warning] --selection points at source_result\n"
                  f"            {src}\n"
                  f"            which differs from --result\n"
                  f"            {os.path.abspath(args.result)}\n"
                  f"            (proceeding anyway — make sure the c values match).")
        ckpt = dict(ckpt)               # shallow-copy so we can mutate
        ckpt["sel_mask"] = sel_data["sel_mask"]
        n_sel = int(np.asarray(sel_data["sel_mask"]).sum())
        print(f"Loaded selection: {sel_data.get('coreset_select','?')}-"
              f"{sel_data.get('num_support', n_sel)} from {args.selection}")
        if args.coreset_select is not None or args.num_support is not None:
            print(f"  [info] --selection takes priority; ignoring "
                  f"--coreset_select / --num_support overrides.")
        args.coreset_select = None
        args.num_support    = None

    test_loader = make_test_loader(args.dataset, args.data_root,
                                    binary_classes)

    # ── Resolve --ckpt for the 'full' source ─────────────────────────────
    ckpt_path = args.ckpt
    if ckpt_path is None:
        ckpt_path = (ckpt.get("config", {}) or {}).get("ckpt", None)

    # ── Sweep ─────────────────────────────────────────────────────────────
    # 'full' is no longer hyperparameter-swept: the pretrained checkpoint
    # already represents the best the full training set can achieve.
    sources = (["sv", "random", "full"]
               if args.source == "all" else [args.source])
    swept_sources = [s for s in sources if s != "full"]
    all_rows: list[dict] = []
    bests: dict[str, dict] = {}

    grid_size = (len(args.lrs) * len(args.batch_sizes)
                 * len(args.weight_decays) * len(args.epochs)
                 * len(args.optimizers) * len(args.losses))
    total_runs = grid_size * len(swept_sources)
    print(f"Grid: {grid_size} configs per swept source × "
          f"{len(swept_sources)} swept source(s) = {total_runs} total runs"
          + ("  +  1 checkpoint eval for 'full'" if "full" in sources else ""))

    for src in swept_sources:
        out = sweep_source(src, ckpt, args, num_classes,
                           binary_classes, test_loader, device)
        bests[src] = out["best"]
        all_rows.extend(out["rows"])

    if "full" in sources:
        if ckpt_path is None:
            print("\n[full] no --ckpt provided and no ckpt path in "
                   "result.pt's config — skipping the 'full' source.")
        else:
            out = evaluate_checkpoint(
                ckpt_path, args.dataset, num_classes_full,
                binary_classes, test_loader, device, args.feature_dim,
                robust_eval  = args.robust_eval,
                robust_eps   = args.robust_eps,
                robust_alpha = args.robust_alpha,
                robust_steps = args.robust_steps,
                autoattack   = args.autoattack,
                aa_version   = args.aa_version)
            bests["full"] = out["best"]

    # ── CSV ───────────────────────────────────────────────────────────────
    if args.out and all_rows:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        print(f"\n[csv] {len(all_rows)} rows → {args.out}")

    # ── Summary ───────────────────────────────────────────────────────────
    def _fmt(v, kind):
        if v is None:
            return "  —  "
        if kind == "lr":      return f"{v:.0e}"
        if kind == "wd":      return f"{v:.0e}"
        if kind == "int":     return f"{v}"
        if kind == "acc":     return f"{v:.4f}"
        return str(v)

    print("\n══════════════════════════════════════════════════════════")
    print("  BEST PER SOURCE")
    print("══════════════════════════════════════════════════════════")
    rob_header = (f"  {'PGD':>8}" if args.robust_eval else "")
    aa_header  = (f"  {'AA':>8}"  if args.autoattack  else "")
    print(f"  {'source':<8}  {'N':>6}  "
          f"{'best_test':>10}{rob_header}{aa_header}  {'best_train':>10}  "
          f"{'lr':>8}  {'bs':>4}  {'wd':>8}  {'ep':>4}  "
          f"{'opt':>6}  {'loss':>5}")
    rob_sep = (f"  {'-'*8}" if args.robust_eval else "")
    aa_sep  = (f"  {'-'*8}" if args.autoattack  else "")
    print(f"  {'-'*8}  {'-'*6}  {'-'*10}{rob_sep}{aa_sep}  {'-'*10}  "
          f"{'-'*8}  {'-'*4}  {'-'*8}  {'-'*4}  {'-'*6}  {'-'*5}")
    for src in sources:
        b = bests.get(src, {})
        if not b or b.get("test_acc", -1) < 0:
            print(f"  {src:<8}  (no successful runs)")
            continue
        rob_cell = (f"  {_fmt(b.get('robust_test_acc'), 'acc'):>8}"
                    if args.robust_eval else "")
        aa_cell  = (f"  {_fmt(b.get('autoattack_acc'),  'acc'):>8}"
                    if args.autoattack  else "")
        print(f"  {src:<8}  {str(b['n_train']):>6}  "
              f"{_fmt(b['test_acc'],   'acc'):>10}{rob_cell}{aa_cell}  "
              f"{_fmt(b['train_acc'],  'acc'):>10}  "
              f"{_fmt(b['lr'],         'lr' ):>8}  "
              f"{_fmt(b['batch_size'], 'int'):>4}  "
              f"{_fmt(b['weight_decay'],'wd'):>8}  "
              f"{_fmt(b['epochs'],     'int'):>4}  "
              f"{str(b['optimizer']):>6}  {str(b['loss']):>5}")

    if args.source == "all" and "sv" in bests and "random" in bests:
        sv_best = bests["sv"].get("test_acc", 0)
        rd_best = bests["random"].get("test_acc", 0)
        print(f"\n  SV-vs-random advantage at best-of-grid:  "
              f"{sv_best - rd_best:+.4f}")
        if "full" in bests:
            fl_best = bests["full"].get("test_acc", 0)
            print(f"  Gap to full training set (SV):           "
                  f"{sv_best - fl_best:+.4f}")
            print(f"  Gap to full training set (random):       "
                  f"{rd_best - fl_best:+.4f}")

        # Same comparisons for ROBUST accuracy — the actually-interesting
        # one for the Direction 2 story.
        if args.robust_eval:
            sv_rob = bests["sv"].get("robust_test_acc")
            rd_rob = bests["random"].get("robust_test_acc")
            if sv_rob is not None and rd_rob is not None:
                print(f"\n  SV-vs-random ROBUST advantage:           "
                      f"{sv_rob - rd_rob:+.4f}")
                if "full" in bests:
                    fl_rob = bests["full"].get("robust_test_acc")
                    if fl_rob is not None:
                        print(f"  Robust gap to full training set (SV):    "
                              f"{sv_rob - fl_rob:+.4f}")
                        print(f"  Robust gap to full training set (rand):  "
                              f"{rd_rob - fl_rob:+.4f}")
    print("══════════════════════════════════════════════════════════")


if __name__ == "__main__":
    main()
