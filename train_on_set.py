"""
train_on_set.py
===============
Train a fresh neural network on one of three dataset types, then evaluate
it on the full held-out test set.  Useful for measuring how much
information the coreset / synthetic set carries.

Dataset sources
---------------
  random_coreset   A random subset of the real training data, size-matched
                   to the comparison set so benchmarks are fair.

  algo_coreset     The real data samples identified as support vectors by
                   run_search.py (mode=coreset).  These are the N samples
                   with the largest dual coefficients c_i from result.pt.

  synthetic        The synthetic images produced by run_search.py
                   (mode=synthetic).  These are purely generated x_i
                   paired with their target labels.

All three use the same training loop (hinge loss by default, cross-entropy
optional) and the same fresh model architecture, so results are comparable.

Usage
-----
  # Train on algorithm coreset (top-k by dual coefficient)
  python train_on_set.py \
      --source algo_coreset \
      --result results/coreset_kkt/result.pt \
      --dataset mnist --top_k 200 \
      --epochs 50 --save checkpoints/retrain_algo.pt

  # Train on size-matched random coreset (baseline)
  python train_on_set.py \
      --source random_coreset \
      --dataset mnist --coreset_size 200 \
      --epochs 50 --save checkpoints/retrain_random.pt

  # Train on synthetic support vectors
  python train_on_set.py \
      --source synthetic \
      --result results/synth_kkt/result.pt \
      --dataset mnist \
      --epochs 100 --save checkpoints/retrain_synth.pt

  # Full comparison: all three in one run
  python train_on_set.py \
      --source all \
      --result results/coreset_kkt/result.pt \
      --dataset mnist --top_k 200 \
      --epochs 50
"""

from __future__ import annotations
import argparse
import os
import random
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import (
    DataLoader, Dataset, Subset, TensorDataset, random_split
)

from train_hinge import MNISTNet, CIFAR10Net, multiclass_hinge_loss, make_loss_fn
from data_utils  import (
    get_input_shape, get_num_classes, get_class_names,
    build_init_pool, load_dataset, _STATS,
)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset builders
# ──────────────────────────────────────────────────────────────────────────────

def build_random_coreset(dataset: str,
                          size: int,
                          data_root: str = "./data",
                          seed: int = 42) -> TensorDataset:
    """
    Draw `size` random samples from the real training split.
    Returned as a TensorDataset of (x_normalised, y) so it's comparable
    with the algo_coreset and synthetic datasets.
    Class-balanced: samples are stratified across classes where possible.
    """
    mean, std = _STATS[dataset]
    if dataset == "mnist":
        tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        ds = torchvision.datasets.MNIST(data_root, train=True,
                                         download=True, transform=tf)
    else:
        tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        ds = torchvision.datasets.CIFAR10(data_root, train=True,
                                           download=True, transform=tf)

    num_classes = get_num_classes(dataset)
    per_class   = size // num_classes
    remainder   = size % num_classes

    # Group indices by class
    rng = random.Random(seed)
    class_indices: dict[int, list] = {c: [] for c in range(num_classes)}
    for idx, (_, lbl) in enumerate(ds):
        class_indices[lbl].append(idx)

    chosen: list[int] = []
    for c in range(num_classes):
        n = per_class + (1 if c < remainder else 0)
        pool = class_indices[c]
        chosen.extend(rng.sample(pool, min(n, len(pool))))

    rng.shuffle(chosen)
    subset  = Subset(ds, chosen)
    loader  = DataLoader(subset, batch_size=len(chosen), shuffle=False)
    x, y    = next(iter(loader))
    print(f"[random_coreset]  {len(y)} samples "
          f"({[int((y==c).sum()) for c in range(num_classes)]})")
    return TensorDataset(x.float(), y.long())


def build_algo_coreset(result_path: str,
                        top_k: Optional[int] = None,
                        c_threshold: Optional[float] = None) -> TensorDataset:
    """
    Load the real-data coreset from a run_search.py result.pt file.

    In coreset mode x contains the actual training images (fixed during
    the search); c contains the optimised dual coefficients.

    Selection strategy (applied in order):
      1. If top_k is set    → keep the top_k samples by c_i value.
      2. If c_threshold set → keep all samples with c_i > threshold.
      3. Otherwise          → keep all samples.

    Returns a TensorDataset of (x_normalised, y).
    """
    ckpt = torch.load(result_path, map_location="cpu", weights_only=False)
    x    = ckpt["x"].float()    # (N, *input_shape)
    c    = ckpt["c"].float()    # (N,)
    y    = ckpt["labels"].long()

    if top_k is not None:
        idx = c.argsort(descending=True)[:top_k]
    elif c_threshold is not None:
        idx = (c > c_threshold).nonzero(as_tuple=False).squeeze(1)
    else:
        idx = torch.arange(len(c))

    x_sel, y_sel, c_sel = x[idx], y[idx], c[idx]
    print(f"[algo_coreset]    {len(y_sel)} samples selected  "
          f"(c range [{c_sel.min():.3f}, {c_sel.max():.3f}])")
    return TensorDataset(x_sel, y_sel)


def build_synthetic_set(result_path: str,
                         top_k: Optional[int] = None,
                         c_threshold: Optional[float] = None) -> TensorDataset:
    """
    Load the synthetic support-vector images from a run_search.py result.pt.

    In synthetic mode x contains the generated images found by the searcher.
    The same top_k / c_threshold filtering logic applies, so you can train
    only on the most confident support vectors.

    Returns a TensorDataset of (x_synthetic, y).
    """
    ckpt = torch.load(result_path, map_location="cpu")
    x    = ckpt["x"].float()
    c    = ckpt["c"].float()
    y    = ckpt["labels"].long()

    if top_k is not None:
        idx = c.argsort(descending=True)[:top_k]
    elif c_threshold is not None:
        idx = (c > c_threshold).nonzero(as_tuple=False).squeeze(1)
    else:
        idx = torch.arange(len(c))

    x_sel, y_sel, c_sel = x[idx], y[idx], c[idx]
    print(f"[synthetic]       {len(y_sel)} samples selected  "
          f"(c range [{c_sel.min():.3f}, {c_sel.max():.3f}])")
    return TensorDataset(x_sel, y_sel)


# ──────────────────────────────────────────────────────────────────────────────
# Optional: weight samples by their dual coefficient during training
# ──────────────────────────────────────────────────────────────────────────────

class WeightedTensorDataset(Dataset):
    """TensorDataset that also returns a per-sample weight (the dual coeff c_i)."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, w: torch.Tensor):
        assert len(x) == len(y) == len(w)
        self.x, self.y, self.w = x, y, w

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.w[idx]


def build_weighted_set(result_path: str,
                        top_k: Optional[int] = None) -> WeightedTensorDataset:
    """Same as build_algo/synthetic but keeps c_i as sample weight."""
    ckpt = torch.load(result_path, map_location="cpu")
    x, c, y = ckpt["x"].float(), ckpt["c"].float(), ckpt["labels"].long()
    if top_k is not None:
        idx = c.argsort(descending=True)[:top_k]
        x, c, y = x[idx], c[idx], y[idx]
    # Normalise weights to [0,1]
    w = (c - c.min()) / (c.max() - c.min() + 1e-8)
    print(f"[weighted]        {len(y)} samples  (w range [{w.min():.3f}, {w.max():.3f}])")
    return WeightedTensorDataset(x, y, w)


# ──────────────────────────────────────────────────────────────────────────────
# Model factory
# ──────────────────────────────────────────────────────────────────────────────

def make_fresh_model(dataset: str, feature_dim: int = 128) -> nn.Module:
    """Always returns a freshly initialised model (not a loaded checkpoint)."""
    num_classes = get_num_classes(dataset)
    if dataset == "mnist":
        return MNISTNet(num_classes=num_classes, feature_dim=feature_dim)
    else:
        return CIFAR10Net(num_classes=num_classes, feature_dim=feature_dim)


# ──────────────────────────────────────────────────────────────────────────────
# Test-set loader (full held-out split, always used for evaluation)
# ──────────────────────────────────────────────────────────────────────────────

def get_test_loader(dataset: str, data_root: str,
                    batch_size: int = 512) -> DataLoader:
    mean, std = _STATS[dataset]
    tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    if dataset == "mnist":
        ds = torchvision.datasets.MNIST(data_root, train=False, download=True, transform=tf)
    else:
        ds = torchvision.datasets.CIFAR10(data_root, train=False, download=True, transform=tf)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=2, pin_memory=True)


# ──────────────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────────────

def _per_sample_loss(logits: torch.Tensor, targets: torch.Tensor,
                     loss_name: str, args) -> torch.Tensor:
    """
    Return a (B,) tensor of per-sample losses for weighted training.
    Mirrors make_loss_fn but with reduction='none'.
    """
    import torch.nn.functional as F
    if loss_name == "hinge":
        B = logits.size(0)
        correct_s = logits[torch.arange(B), targets].unsqueeze(1)
        margins   = (logits - correct_s + args.hinge_margin).clamp(min=0)
        margins[torch.arange(B), targets] = 0.0
        return margins.sum(dim=1)
    elif loss_name in ("ce", "ce_ls"):
        sm = args.label_smoothing if loss_name == "ce_ls" else 0.0
        return nn.CrossEntropyLoss(label_smoothing=sm, reduction="none")(logits, targets)
    elif loss_name == "focal":
        log_p  = F.log_softmax(logits, dim=1)
        log_pt = log_p[torch.arange(logits.size(0)), targets]
        pt     = log_pt.exp()
        return -(1 - pt) ** args.focal_gamma * log_pt
    else:
        raise ValueError(f"Unknown loss: {loss_name!r}")


def train_one_epoch(model: nn.Module,
                    loader: DataLoader,
                    optimizer: optim.Optimizer,
                    device: torch.device,
                    loss_fn,
                    use_weights: bool = False,
                    loss_name: str = "hinge",
                    args=None) -> Tuple[float, float]:
    model.train()
    total_loss = correct = total = 0
    for batch in loader:
        if use_weights:
            x, y, w = batch
            w = w.to(device)
        else:
            x, y = batch[:2]
            w = None

        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)

        if w is not None:
            per_sample = _per_sample_loss(logits, y, loss_name, args)
            loss = (w * per_sample).mean()
        else:
            loss = loss_fn(logits, y)

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += x.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_model(model: nn.Module,
                   loader: DataLoader,
                   device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total   += x.size(0)
    return correct / total


# ──────────────────────────────────────────────────────────────────────────────
# Full training run for one dataset
# ──────────────────────────────────────────────────────────────────────────────

def run_training(name: str,
                 train_ds: Dataset,
                 test_loader: DataLoader,
                 dataset: str,
                 args,
                 device: torch.device,
                 use_weights: bool = False) -> dict:
    """
    Train a fresh model on `train_ds` and evaluate on `test_loader`.

    Returns a dict with training curves and final metrics.
    """
    print(f"\n{'═'*60}")
    print(f"  Training on: {name}  ({len(train_ds)} samples)")
    print(f"{'═'*60}")

    train_loader = DataLoader(
        train_ds,
        batch_size=min(args.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=0,   # tensor datasets don't need workers
        pin_memory=True,
        drop_last=False,
    )

    model     = make_fresh_model(dataset, args.feature_dim).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    loss_fn = make_loss_fn(args.loss,
                           label_smoothing=args.label_smoothing,
                           focal_gamma=args.focal_gamma,
                           hinge_margin=args.hinge_margin)

    history: list[dict] = []
    best_acc  = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, device,
            loss_fn=loss_fn, use_weights=use_weights,
            loss_name=args.loss, args=args)
        te_acc = evaluate_model(model, test_loader, device)
        scheduler.step()

        history.append({"epoch": epoch, "train_loss": tr_loss,
                         "train_acc": tr_acc, "test_acc": te_acc})

        if te_acc > best_acc:
            best_acc   = te_acc
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}

        if epoch % args.log_every == 0 or epoch == args.epochs or epoch == 1:
            print(f"  ep {epoch:4d} | loss={tr_loss:.4f}  "
                  f"train={tr_acc:.4f}  test={te_acc:.4f}")

    print(f"  ► Best test acc: {best_acc:.4f}")

    result = {
        "name":     name,
        "n_train":  len(train_ds),
        "best_acc": best_acc,
        "final_acc": history[-1]["test_acc"],
        "history":  history,
    }

    # Save checkpoint if requested
    if args.save and name != "all":
        save_path = args.save
    elif args.save:
        base, ext = os.path.splitext(args.save)
        safe_name = name.replace(" ", "_")
        save_path = f"{base}_{safe_name}{ext}"
    else:
        save_path = None

    if save_path and best_state is not None:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        torch.save({"model_state": best_state, "result": result,
                    "args": vars(args)}, save_path)
        print(f"  Saved → {save_path}")

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Comparison summary
# ──────────────────────────────────────────────────────────────────────────────

def print_comparison(results: list[dict]):
    print(f"\n{'═'*60}")
    print(f"  COMPARISON SUMMARY")
    print(f"{'═'*60}")
    print(f"  {'Source':<22}  {'N':>6}  {'Best acc':>9}  {'Final acc':>9}")
    print(f"  {'-'*22}  {'-'*6}  {'-'*9}  {'-'*9}")
    for r in results:
        print(f"  {r['name']:<22}  {r['n_train']:>6}  "
              f"{r['best_acc']:>9.4f}  {r['final_acc']:>9.4f}")
    print(f"{'═'*60}\n")


def plot_comparison(results: list[dict], out_path: str):
    """Plot test accuracy curves for all runs on one figure."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ["royalblue", "tomato", "seagreen", "darkorange", "mediumpurple"]
        for r, color in zip(results, colors):
            epochs = [h["epoch"]    for h in r["history"]]
            accs   = [h["test_acc"] for h in r["history"]]
            ax.plot(epochs, accs, label=f"{r['name']} (N={r['n_train']})",
                    color=color, linewidth=2)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Test Accuracy")
        ax.set_title("Training on Coreset / Synthetic vs Random Baseline")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Comparison plot → {out_path}")
    except ImportError:
        print("matplotlib not available — skipping plot")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train a fresh model on coreset / synthetic data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── what to train on ──────────────────────────────────────────────────
    p.add_argument(
        "--source", required=True,
        choices=["random_coreset", "algo_coreset", "synthetic",
                 "synthetic_weighted", "all"],
        help=(
            "random_coreset     : size-matched random subset of real training data\n"
            "algo_coreset       : real samples selected by dual-coeff ranking\n"
            "synthetic          : generated support-vector images\n"
            "synthetic_weighted : synthetic images weighted by their c_i\n"
            "all                : run all four and print a comparison table"
        ),
    )
    p.add_argument(
        "--result", default=None,
        help="Path to result.pt produced by run_search.py "
             "(required for algo_coreset / synthetic / synthetic_weighted / all)",
    )

    # ── dataset ───────────────────────────────────────────────────────────
    p.add_argument("--dataset",  default="mnist", choices=["mnist", "cifar10"])
    p.add_argument("--data_root",default="./data")

    # ── coreset size (used by random_coreset and as fallback for all) ─────
    p.add_argument(
        "--top_k", type=int, default=None,
        help="Keep top-k samples by dual coefficient.  "
             "If not set, all samples from result.pt are used.",
    )
    p.add_argument(
        "--coreset_size", type=int, default=200,
        help="Size of the random coreset baseline (also sets top_k for "
             "'all' mode if --top_k is not given).",
    )
    p.add_argument(
        "--c_threshold", type=float, default=None,
        help="Alternative to top_k: keep samples with c_i > threshold.",
    )

    # ── model ─────────────────────────────────────────────────────────────
    p.add_argument("--feature_dim", type=int,   default=128)

    # ── training ──────────────────────────────────────────────────────────
    p.add_argument("--epochs",          type=int,   default=50)
    p.add_argument("--batch_size",      type=int,   default=64)
    p.add_argument("--lr",              type=float, default=1e-3)
    p.add_argument("--wd",              type=float, default=1e-4)
    p.add_argument("--loss",            default="hinge",
                   choices=["hinge", "ce", "ce_ls", "focal"],
                   help=(
                       "hinge  : Crammer-Singer multiclass hinge (default)\n"
                       "ce     : std cross-entropy\n"
                       "ce_ls  : cross-entropy with label smoothing (--label_smoothing)\n"
                       "focal  : focal loss (--focal_gamma)"
                   ))
    p.add_argument("--hinge_margin",    type=float, default=1.0,
                   help="(hinge) margin value")
    p.add_argument("--label_smoothing", type=float, default=0.1,
                   help="(ce_ls) smoothing factor ∈ [0, 1)")
    p.add_argument("--focal_gamma",     type=float, default=2.0,
                   help="(focal) focusing parameter γ ≥ 0; 0 = std CE")
    p.add_argument("--log_every",       type=int,   default=10)
    p.add_argument("--seed",            type=int,   default=42)

    # ── output ────────────────────────────────────────────────────────────
    p.add_argument("--save",       default=None,
                   help="Checkpoint path.  For --source all, a suffix is appended.")
    p.add_argument("--plot",       default=None,
                   help="(--source all) path to save comparison plot, e.g. results/cmp.png")

    return p


def main():
    args   = build_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    print(f"Device:  {device}")
    print(f"Dataset: {args.dataset}   Loss: {args.loss}")

    # ── validate result path is given when needed ──────────────────────────
    needs_result = {"algo_coreset", "synthetic", "synthetic_weighted", "all"}
    if args.source in needs_result and args.result is None:
        raise ValueError(
            f"--result is required for --source {args.source}")

    # ── effective top_k for 'all' mode ────────────────────────────────────
    top_k = args.top_k
    if args.source == "all" and top_k is None:
        top_k = args.coreset_size
        print(f"[all mode] top_k not set → using --coreset_size={top_k}")

    # ── build test loader (shared) ─────────────────────────────────────────
    test_loader = get_test_loader(args.dataset, args.data_root)

    # ──────────────────────────────────────────────────────────────────────
    # Single-source training
    # ──────────────────────────────────────────────────────────────────────
    if args.source != "all":
        if args.source == "random_coreset":
            size  = args.coreset_size if top_k is None else top_k
            ds    = build_random_coreset(args.dataset, size, args.data_root, args.seed)
            label = f"random_coreset (N={size})"
            use_w = False

        elif args.source == "algo_coreset":
            ds    = build_algo_coreset(args.result, top_k, args.c_threshold)
            label = "algo_coreset"
            use_w = False

        elif args.source == "synthetic":
            ds    = build_synthetic_set(args.result, top_k, args.c_threshold)
            label = "synthetic"
            use_w = False

        elif args.source == "synthetic_weighted":
            ds    = build_weighted_set(args.result, top_k)
            label = "synthetic_weighted"
            use_w = True

        result = run_training(label, ds, test_loader, args.dataset,
                              args, device, use_weights=use_w)
        print_comparison([result])
        return

    # ──────────────────────────────────────────────────────────────────────
    # 'all' mode — run all four and compare
    # ──────────────────────────────────────────────────────────────────────
    results = []

    # 1. Random coreset baseline
    ds_rand = build_random_coreset(args.dataset, top_k, args.data_root, args.seed)
    results.append(run_training(
        "random_coreset", ds_rand, test_loader, args.dataset, args, device))

    # 2. Algorithm coreset
    ds_algo = build_algo_coreset(args.result, top_k, args.c_threshold)
    results.append(run_training(
        "algo_coreset", ds_algo, test_loader, args.dataset, args, device))

    # 3. Synthetic (unweighted)
    ds_synth = build_synthetic_set(args.result, top_k, args.c_threshold)
    results.append(run_training(
        "synthetic", ds_synth, test_loader, args.dataset, args, device))

    # 4. Synthetic (weighted by c_i)
    ds_synth_w = build_weighted_set(args.result, top_k)
    results.append(run_training(
        "synthetic_weighted", ds_synth_w, test_loader,
        args.dataset, args, device, use_weights=True))

    # ── Summary ────────────────────────────────────────────────────────────
    print_comparison(results)

    if args.plot:
        os.makedirs(os.path.dirname(args.plot) if os.path.dirname(args.plot) else ".", exist_ok=True)
        plot_comparison(results, args.plot)

    # Save all results as a single .pt
    if args.save:
        save_dir  = os.path.dirname(args.save) or "."
        save_stem = os.path.splitext(os.path.basename(args.save))[0]
        all_path  = os.path.join(save_dir, f"{save_stem}_all_results.pt")
        os.makedirs(save_dir, exist_ok=True)
        torch.save({"results": results, "args": vars(args)}, all_path)
        print(f"All results saved → {all_path}")


if __name__ == "__main__":
    main()
