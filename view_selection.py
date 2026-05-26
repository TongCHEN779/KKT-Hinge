"""
view_selection.py
=================
Phase-2 visualisation tool for a previously-computed scored pool.

Loads a `result.pt` produced by `run_search.py` (typically with
`--compute_only`), applies a fresh balanced top-k selection with the
chosen `--coreset_select` / `--num_support`, and regenerates the image
grid + dual-coefficient plot for that selection — without re-running
the expensive proxy / synthetic-search optimisation that produced the
c values in the first place.

Works identically for BOTH modes:

  coreset    Phase 1 ran the proxy and stored every training point's
             score; we now choose top/medium/bottom/even-k.

  synthetic  Phase 1 optimised the entire (x_i, c_i) pool of size
             --synthetic_pool; we now choose which slice of c-ranked
             synthetic points to display as the actual SV set.

In both cases the heavy work was done once in Phase 1 and we re-run
this selection-only step as many times as we want.

Usage — coreset:
    # Phase 1 — proxy over the full training set, no selection / eval
    python run_search.py --ckpt checkpoints/mnist.pt --dataset mnist \\
        --mode coreset --compute_only \\
        --out results/mnist_pool/

    # Phase 2 — slice it as top-200, then bottom-200, then even-200, …
    python view_selection.py --result results/mnist_pool/result.pt \\
        --dataset mnist --num_support 200 --coreset_select top \\
        --out results/mnist_pool/top_200/

    python view_selection.py --result results/mnist_pool/result.pt \\
        --dataset mnist --num_support 200 --coreset_select bottom \\
        --out results/mnist_pool/bottom_200/

Usage — synthetic:
    # Phase 1 — optimise 1000 synthetic (x_i, c_i) pairs, save them all
    python run_search.py --ckpt checkpoints/mnist.pt --dataset mnist \\
        --mode synthetic --method kkt \\
        --synthetic_pool 1000 --steps 3000 \\
        --compute_only \\
        --out results/mnist_synth_pool/

    # Phase 2 — pick the top 40 by c_i (the actual support vectors)
    python view_selection.py --result results/mnist_synth_pool/result.pt \\
        --dataset mnist --num_support 40 --coreset_select top \\
        --out results/mnist_synth_pool/top_40/

    # Same pool, contrast against the deep-interior synthetic samples
    python view_selection.py --result results/mnist_synth_pool/result.pt \\
        --dataset mnist --num_support 40 --coreset_select bottom \\
        --out results/mnist_synth_pool/bottom_40/

For the SV-only / random retraining gauges with hyperparameter sweeps,
use sweep_eval.py — it shares the same on-the-fly selection logic and
can also consume the selection_*.pt files saved by this script.
"""

from __future__ import annotations
import argparse
import os
from typing import Optional, Tuple

import numpy as np
import torch

from data_utils  import (get_num_classes, get_class_names)
from searcher    import SearchResult, select_balanced_topk
from visualise   import (plot_support_vectors, plot_dual_coefficients,
                          plot_loss_history)


def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Re-apply selection + re-plot for an existing scored pool.")
    p.add_argument("--result",   required=True,
                   help="result.pt produced by run_search.py")
    p.add_argument("--dataset",  default="mnist",
                   choices=["mnist", "cifar10"])
    p.add_argument("--out",      required=True,
                   help="Output directory for the new figures.")
    p.add_argument("--num_support",   type=int,   default=40,
                   help="Top-k size after selection.")
    p.add_argument("--coreset_select", default="top",
                   choices=["top", "medium", "bottom", "even",
                             "quantile", "uniform"],
                   help="Slicing strategy on the c-ranked pool.\n"
                        "  quantile : per-class samples at the "
                        "i/n_k-quantiles of c (uniform in CDF).\n"
                        "  uniform  : per-class samples uniformly spaced "
                        "in the c VALUE RANGE [c_min, c_max].")
    p.add_argument("--max_show",      type=int,   default=80,
                   help="Cap on how many cells to render in the image grid.")
    p.add_argument("--plot_loss",     action="store_true",
                   help="Also re-plot the loss history (synthetic mode).")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # ── Load scored pool ──────────────────────────────────────────────────
    ckpt = torch.load(args.result, map_location="cpu", weights_only=False)
    pool_x      = ckpt["x"].float()
    pool_c      = ckpt["c"].float()
    pool_labels = ckpt["labels"].long()
    initial_lbl = ckpt.get("initial_labels", None)
    binary_classes = ckpt.get("binary_classes", None)

    if binary_classes is not None:
        num_classes = 2
        full_names = get_class_names(args.dataset)
        class_names = [full_names[binary_classes[0]],
                       full_names[binary_classes[1]]]
        print(f"  binary subset: classes {tuple(binary_classes)}  → K=2")
    else:
        num_classes = get_num_classes(args.dataset)
        class_names = get_class_names(args.dataset)

    print(f"Pool: {pool_x.size(0)} samples, K = {num_classes}")
    print(f"  c range: [{float(pool_c.min()):.4f}, "
          f"{float(pool_c.max()):.4f}]")

    # ── Apply fresh selection ─────────────────────────────────────────────
    if args.num_support < pool_x.size(0):
        sel_mask = select_balanced_topk(
            pool_c, pool_labels, args.num_support, num_classes,
            mode=args.coreset_select)
    else:
        sel_mask = np.ones(pool_x.size(0), dtype=bool)

    sel_idx    = np.where(sel_mask)[0]
    order      = np.argsort(-pool_c.cpu().numpy()[sel_idx])
    sel_sorted = sel_idx[order]

    # ── Build the per-class breakdown for the printout ────────────────────
    sel_y_np = pool_labels.cpu().numpy()[sel_sorted]
    print(f"\nSelection: {args.coreset_select}-{int(sel_mask.sum())} "
          f"of {pool_x.size(0)}")
    if num_classes > 1:
        for k in range(num_classes):
            n_k = int((sel_y_np == k).sum())
            print(f"  class {k} ({class_names[k] if class_names else k}): {n_k}")

    # ── Relabel mask (gold border on cells that got re-labelled) ──────────
    if (initial_lbl is not None
            and isinstance(initial_lbl, torch.Tensor)
            and initial_lbl.numel() == pool_x.size(0)):
        diff_full = (initial_lbl.cpu().numpy()
                     != pool_labels.cpu().numpy())
        relabel_mask_sel = diff_full[sel_sorted]
    else:
        relabel_mask_sel = np.zeros(len(sel_sorted), dtype=bool)

    # ── Build a sub-result and render ─────────────────────────────────────
    sub = SearchResult(
        x       = pool_x[sel_sorted],
        c       = pool_c[sel_sorted],
        labels  = pool_labels[sel_sorted],
        losses  = ckpt.get("losses", {}),
        history = ckpt.get("history", []),
    )

    plot_support_vectors(
        sub, args.dataset, args.out, class_names,
        max_show     = min(args.max_show, sub.x.size(0)),
        relabel_mask = relabel_mask_sel,
        filename     = f"support_vectors_{args.coreset_select}_"
                       f"{args.num_support}.png",
    )
    plot_dual_coefficients(sub, args.out)

    if args.plot_loss and ckpt.get("history"):
        cfg = ckpt.get("config", {}) or {}
        method = cfg.get("method", "kkt")
        plot_loss_history(ckpt["history"], method, args.out)

    # ── Save the new selection mask alongside the pool ───────────────────
    sel_path = os.path.join(args.out,
                             f"selection_{args.coreset_select}_"
                             f"{args.num_support}.pt")
    torch.save({
        "sel_mask":       sel_mask,
        "sel_indices":    sel_sorted,
        "coreset_select": args.coreset_select,
        "num_support":    args.num_support,
        "source_result":  os.path.abspath(args.result),
    }, sel_path)
    print(f"\nSaved selection → {sel_path}")
    print(f"Plots saved in  → {args.out}/")


if __name__ == "__main__":
    main()
