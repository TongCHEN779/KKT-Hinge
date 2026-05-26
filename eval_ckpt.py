"""
eval_ckpt.py
============
Standalone clean + robust evaluation of one or more pretrained checkpoints.

This is the right tool for "evaluate three trained models side by side"
(e.g. `cifar10_ce` vs `cifar10_margin` vs `cifar10_adv`) — no scored
pool, no SV / random retraining, no result.pt.  Just load each checkpoint
and report:

  * clean test accuracy
  * PGD-K robust accuracy at the given ε  (optional, --robust)
  * AutoAttack robust accuracy            (optional, --autoattack)

Compared with `sweep_eval.py --source full`, which awkwardly required a
`--result result.pt` just to pull `binary_classes` and the ckpt path
from its config dict, this script takes everything as direct CLI args
and produces a clean comparison table.

Usage
-----
    # Three-way comparison: vanilla CE vs margin-regularised vs Madry-adv
    python eval_ckpt.py --dataset cifar10 \\
        --ckpt checkpoints/cifar10_ce.pt \\
        --ckpt checkpoints/cifar10_margin.pt \\
        --ckpt checkpoints/cifar10_adv.pt \\
        --robust --autoattack \\
        --robust_eps 0.0314 --robust_steps 20

    # Single checkpoint with PGD only
    python eval_ckpt.py --dataset mnist \\
        --ckpt checkpoints/mnist.pt --robust

    # Binary-restricted (e.g. classes 3,8 on MNIST)
    python eval_ckpt.py --dataset mnist \\
        --ckpt checkpoints/mnist.pt --classes 3,8 --robust

The table is printed to stdout and (optionally) saved as CSV with --out.
"""

from __future__ import annotations
import argparse
import csv
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data_utils  import (load_dataset, get_num_classes,
                          filter_to_classes)
from train_hinge import (MNISTNet, CIFAR10Net, BinaryRestrictedModel)
from adversarial import (pgd_attack, autoattack_accuracy, DATASET_STATS)


def _parse_class_pair(s: str) -> Tuple[int, int]:
    parts = [p.strip() for p in str(s).split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"--classes expects 'A,B' (two integers), got {s!r}")
    a, b = int(parts[0]), int(parts[1])
    if a == b:
        raise argparse.ArgumentTypeError("--classes must be two DIFFERENT classes")
    return (a, b)


def _load_model(ckpt_path: str,
                 dataset: str,
                 device,
                 binary_classes: Optional[Tuple[int, int]] = None,
                 ) -> Tuple[nn.Module, dict]:
    """Load checkpoint, optionally wrap as BinaryRestrictedModel."""
    ModelCls = MNISTNet if dataset == "mnist" else CIFAR10Net
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_args  = state.get("args", {}) or {}
    feature_dim = saved_args.get("feature_dim", 128)
    num_classes_full = get_num_classes(dataset)

    model = ModelCls(num_classes=num_classes_full, feature_dim=feature_dim)
    model.load_state_dict(state["model_state"])
    model = model.to(device).eval()

    if binary_classes is not None:
        model = BinaryRestrictedModel(model, *binary_classes).to(device).eval()
    return model, saved_args


def _make_test_loader(dataset: str,
                       data_root: str,
                       binary_classes: Optional[Tuple[int, int]],
                       batch_size: int = 256) -> DataLoader:
    """Test loader, optionally filtered to a two-class binary subset."""
    test_ds = load_dataset(dataset, data_root, train=False)
    if binary_classes is None:
        return DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                           num_workers=2, pin_memory=True)
    # Filter + remap labels for binary subset
    full_loader = DataLoader(test_ds, batch_size=4096, shuffle=False,
                              num_workers=2)
    xs, ys = [], []
    for xb, yb in full_loader:
        xs.append(xb); ys.append(yb)
    full_x = torch.cat(xs); full_y = torch.cat(ys)
    fx, fy = filter_to_classes(full_x, full_y, *binary_classes)
    return DataLoader(TensorDataset(fx, fy), batch_size=batch_size,
                       shuffle=False, num_workers=0, pin_memory=True)


@torch.no_grad()
def _clean_acc(model, loader, device) -> float:
    correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        correct += (model(xb).argmax(1) == yb).sum().item()
        total   += xb.size(0)
    return correct / max(total, 1)


def _pgd_acc(model, loader, dataset, device,
              eps: float, alpha: float, steps: int) -> float:
    correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        with torch.enable_grad():
            xb_adv = pgd_attack(model, xb, yb, dataset,
                                 eps=eps, alpha=alpha, steps=steps)
        with torch.no_grad():
            correct += (model(xb_adv).argmax(1) == yb).sum().item()
            total   += xb.size(0)
    return correct / max(total, 1)


def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Clean + robust evaluation of one or more pretrained "
                    "checkpoints (PGD and/or AutoAttack).")
    p.add_argument("--ckpt", action="append", required=True,
                   help="Checkpoint .pt path.  Pass multiple times for "
                        "a side-by-side comparison.")
    p.add_argument("--dataset", default="mnist",
                   choices=["mnist", "cifar10"])
    p.add_argument("--data_root", default="./data")
    p.add_argument("--classes", type=_parse_class_pair, default=None,
                   metavar="A,B",
                   help="Optional binary restriction to two classes.")
    p.add_argument("--out", default=None,
                   help="CSV path for the comparison table.")
    p.add_argument("--batch_size", type=int, default=256)

    # ── Robust evaluation flags ───────────────────────────────────────────
    p.add_argument("--robust", action="store_true",
                   help="Run PGD-K on every checkpoint.")
    p.add_argument("--robust_eps",   type=float, default=8.0 / 255,
                   help="L∞ budget in pixel space.  CIFAR-10: 8/255; "
                        "MNIST: 0.3.")
    p.add_argument("--robust_alpha", type=float, default=2.0 / 255,
                   help="PGD step size.")
    p.add_argument("--robust_steps", type=int,   default=20,
                   help="PGD iterations.")

    p.add_argument("--autoattack", action="store_true",
                   help="Run AutoAttack (Croce & Hein 2020) on every "
                        "checkpoint.  Slower than PGD but the gold "
                        "std for adversarial-robustness eval — "
                        "ensembles APGD-CE, APGD-DLR, FAB, Square.  "
                        "Requires the `autoattack` PyPI package.")
    p.add_argument("--aa_version", default="std",
                   choices=["std", "rand", "plus"],
                   help="AutoAttack ensemble version.  std = full "
                        "4-attack ensemble (default); rand = random-restart "
                        "APGD (faster); plus = extended.")
    p.add_argument("--aa_batch_size", type=int, default=256,
                   help="Attack batch size for AutoAttack.")

    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}   Dataset: {args.dataset}"
          + (f"   binary classes: {args.classes}"
             if args.classes is not None else ""))
    print(f"Checkpoints to evaluate ({len(args.ckpt)}):")
    for c in args.ckpt:
        print(f"  - {c}")

    test_loader = _make_test_loader(args.dataset, args.data_root,
                                      args.classes, args.batch_size)

    rows: list[dict] = []
    for ckpt_path in args.ckpt:
        if not os.path.exists(ckpt_path):
            print(f"  [skip] {ckpt_path}: not found")
            continue

        print(f"\n── {ckpt_path} ──────────────────────────────")
        model, saved_args = _load_model(
            ckpt_path, args.dataset, device, args.classes)

        row = {
            "ckpt":         os.path.basename(ckpt_path),
            "loss":         saved_args.get("loss"),
            "epochs":       saved_args.get("epochs"),
            "adv_train":    bool(saved_args.get("adv_train", False)),
            "margin_reg":   float(saved_args.get("margin_reg", 0.0)),
        }

        clean = _clean_acc(model, test_loader, device)
        row["clean_acc"] = clean
        print(f"  clean accuracy:           {clean:.4f}")

        if args.robust:
            pgd = _pgd_acc(model, test_loader, args.dataset, device,
                            eps=args.robust_eps, alpha=args.robust_alpha,
                            steps=args.robust_steps)
            row["pgd_acc"] = pgd
            row["pgd_eps"] = args.robust_eps
            row["pgd_steps"] = args.robust_steps
            print(f"  PGD-{args.robust_steps:<2d} (ε={args.robust_eps:.4f}): "
                  f"{pgd:.4f}")

        if args.autoattack:
            print(f"  running AutoAttack ({args.aa_version}) — this may "
                  f"take a while …")
            aa = autoattack_accuracy(
                model, test_loader, args.dataset, device,
                eps=args.robust_eps, version=args.aa_version,
                batch_size=args.aa_batch_size,
                verbose=False)
            row["autoattack_acc"] = aa
            row["aa_version"]     = args.aa_version
            row["aa_eps"]         = args.robust_eps
            print(f"  AutoAttack ({args.aa_version}):  {aa:.4f}")

        rows.append(row)

    # ── Summary table ─────────────────────────────────────────────────────
    print("\n══════════════════════════════════════════════════════════")
    print("  CHECKPOINT COMPARISON")
    print("══════════════════════════════════════════════════════════")
    if not rows:
        print("  (no successful evaluations)")
        return

    show_pgd = any("pgd_acc" in r for r in rows)
    show_aa  = any("autoattack_acc" in r for r in rows)

    header = f"  {'ckpt':<30}  {'clean':>7}"
    if show_pgd: header += f"  {'PGD':>7}"
    if show_aa:  header += f"  {'AutoAttack':>10}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in rows:
        line = f"  {r['ckpt']:<30}  {r['clean_acc']:>7.4f}"
        if show_pgd:
            v = r.get("pgd_acc")
            line += f"  {v:>7.4f}" if v is not None else f"  {'—':>7}"
        if show_aa:
            v = r.get("autoattack_acc")
            line += f"  {v:>10.4f}" if v is not None else f"  {'—':>10}"
        print(line)

    # Robustness gaps (clean − robust) — useful diagnostic
    if show_pgd or show_aa:
        print("\n  Clean − Robust (= attack damage):")
        for r in rows:
            line = f"    {r['ckpt']:<30}"
            if show_pgd and r.get("pgd_acc") is not None:
                line += f"  PGD: {r['clean_acc'] - r['pgd_acc']:+.4f}"
            if show_aa  and r.get("autoattack_acc") is not None:
                line += f"  AA:  {r['clean_acc'] - r['autoattack_acc']:+.4f}"
            print(line)

    print("══════════════════════════════════════════════════════════")

    # ── CSV ───────────────────────────────────────────────────────────────
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        # Union of all keys across rows (some may have pgd/aa, some not)
        all_keys: list[str] = []
        for r in rows:
            for k in r:
                if k not in all_keys:
                    all_keys.append(k)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    main()
