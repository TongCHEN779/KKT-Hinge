"""
Support-vector vs non-support-vector coreset test (exact QP score), single fixed config.

The exact dual c_i is ~0 for most points (non-support-vectors) and >0 for support vectors.
This trains a fresh network -- with the SAME single hyperparameter config the full dataset was
trained with (read from the checkpoint) -- on each natural split, and compares to a class-wise
size-matched random subset and to full data:

    full                 all N points                          (ceiling)
    support-vectors      { i : c_i > tol }                     (sparse informative set)
    random @|SV|         random, matching |SV| PER CLASS       (same class-wise budget)
    non-support-vectors  { i : c_i <= tol }                    (redundant interior)
    random @|nonSV|      random, matching |nonSV| PER CLASS

Each cell is mean +/- std over --trials seeds at that one config (no grid sweep).  Fixed sets
(full/SV/nonSV) vary only the training seed; the random baselines resample per seed.

RUN (from the DSV root; use the EXACT score result.pt):
  python App1_coreset/eval_sv_split.py --result results/exact/cifar10/result.pt \
      --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt --tol 1e-6
"""
from __future__ import annotations
import argparse, os, csv, numpy as np, torch
from torch.utils.data import DataLoader

from data_utils import load_dataset, get_num_classes
from eval_ckpt import build_model, _canon           # noqa: F401 (build_model used via train_and_eval)
from eval_coreset import train_and_eval             # identical train/eval as the coreset script


def per_class_counts(y_np, idx, num_classes):
    """How many of `idx` fall in each class (the class-wise budget to match)."""
    return [int((y_np[idx] == c).sum()) for c in range(num_classes)]


def stratified_random(y_np, counts, num_classes, seed):
    """Random indices matching `counts[c]` samples PER CLASS c."""
    rng = np.random.RandomState(seed); out = []
    for c in range(num_classes):
        cls = np.where(y_np == c)[0]
        k = min(counts[c], len(cls))
        if k > 0:
            out.extend(rng.choice(cls, k, replace=False).tolist())
    return np.array(out, dtype=np.int64)


def run(a):
    device = torch.device(a.device if a.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(a.result, map_location="cpu", weights_only=False)
    x_pool = ckpt["x"].float(); y_pool = ckpt["labels"].long(); y_np = y_pool.numpy()
    c = np.abs(ckpt["c"].detach().float().cpu().numpy()).ravel()
    cfg = ckpt.get("config", {}) if isinstance(ckpt.get("config", {}), dict) else {}
    dataset = _canon(a.dataset or cfg.get("dataset"))
    num_classes = get_num_classes(dataset)
    N = len(c)

    # ── single config: inherit the full-dataset training hyperparameters from the checkpoint ──
    ck_args = {}
    ckpt_path = a.ckpt or cfg.get("ckpt")
    if ckpt_path and os.path.exists(ckpt_path):
        ck_args = torch.load(ckpt_path, map_location="cpu", weights_only=False).get("args", {}) or {}
    def pick(v, key, default):
        return v if v is not None else ck_args.get(key, default)
    conf = dict(lr=pick(a.lr, "lr", 1e-3), wd=pick(a.wd, "wd", 1e-4),
                ep=pick(a.epochs, "epochs", 30), bs=pick(a.batch_size, "batch_size", 128),
                loss=a.loss or ck_args.get("loss", "ce"), opt=a.optimizer)
    fd = a.feature_dim if a.feature_dim is not None else ck_args.get("feature_dim", cfg.get("feature_dim", 128))
    a.feature_dim = int(fd)

    all_idx = np.arange(N)
    sv = np.where(c > a.tol)[0]
    nonsv = np.where(c <= a.tol)[0]
    sv_counts = per_class_counts(y_np, sv, num_classes)
    nonsv_counts = per_class_counts(y_np, nonsv, num_classes)
    print(f"dataset={dataset}  N={N}  tol={a.tol}  |SV|={len(sv)} ({100*len(sv)/N:.1f}%)  "
          f"|nonSV|={len(nonsv)} ({100*len(nonsv)/N:.1f}%)  feature_dim={a.feature_dim}")
    print(f"config (single): {conf['opt']} lr={conf['lr']} bs={conf['bs']} wd={conf['wd']} "
          f"ep={conf['ep']} loss={conf['loss']}"
          + (f"  [inherited from {ckpt_path}]" if ck_args else "  [defaults]"))

    test_loader = DataLoader(load_dataset(dataset, a.data_root, train=False),
                             batch_size=1024, shuffle=False, num_workers=2)
    seeds = [a.seed + t for t in range(a.trials)]

    specs = [
        ("full",                lambda s: all_idx),
        ("support-vectors",     lambda s: sv),
        ("random @|SV|",        lambda s: stratified_random(y_np, sv_counts, num_classes, s)),
        ("non-support-vectors", lambda s: nonsv),
        ("random @|nonSV|",     lambda s: stratified_random(y_np, nonsv_counts, num_classes, s)),
    ]

    rows = []
    for name, idx_fn in specs:
        accs, n = [], 0
        for s in seeds:
            idx = idx_fn(s); n = len(idx)
            accs.append(train_and_eval(x_pool[idx], y_pool[idx], dataset, num_classes,
                                       test_loader, device, conf["lr"], conf["bs"], conf["wd"],
                                       conf["ep"], conf["loss"], a.feature_dim, s, optimizer=conf["opt"]))
        mean, std = float(np.mean(accs)), float(np.std(accs))
        rows.append((name, n, mean, std))
        print(f"  {name:20s} n={n:6d}  {mean:6.2f} ± {std:4.2f}%")

    print(f"\n{'subset':20s}{'n':>8}{'test acc':>16}")
    print("-" * 44)
    for name, n, mean, std in rows:
        print(f"{name:20s}{n:>8d}{mean:>9.2f}±{std:<5.2f}")

    csrc = str(cfg.get("c_source", "")).lower(); rp = a.result.replace("\\", "/")
    method = "exact" if ("exact" in csrc or "qp" in csrc or "/exact/" in rp) \
        else ("proxy" if "proxy" in csrc or "/proxy/" in rp else "unknown")
    out_dir = os.path.join(a.tables_dir, method); os.makedirs(out_dir, exist_ok=True)
    out_csv = a.out or os.path.join(out_dir, f"sv_split_{dataset}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["subset", "n", "acc_mean", "acc_std"])
        for name, n, mean, std in rows:
            w.writerow([name, n, f"{mean:.2f}", f"{std:.2f}"])
    print(f"\nsaved {out_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--result", required=True, help="EXACT-score result.pt (keys x / labels / c)")
    p.add_argument("--dataset", default=None)
    p.add_argument("--ckpt", default=None,
                   help="full-data checkpoint; inherits its single training config (lr/wd/epochs/"
                        "batch_size/loss/feature_dim). If omitted, taken from the result.pt config's ckpt.")
    p.add_argument("--tol", type=float, default=1e-6, help="c_i > tol counts as a support vector")
    p.add_argument("--data-root", dest="data_root", default="./data")
    p.add_argument("--trials", type=int, default=3, help="seeds (mean +/- std) at the single config")
    p.add_argument("--seed", type=int, default=42)
    # single-config overrides (else inherited from --ckpt, else defaults)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    p.add_argument("--wd", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--loss", default=None, choices=[None, "ce", "hinge"])
    p.add_argument("--feature-dim", dest="feature_dim", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--tables-dir", dest="tables_dir", default="tables")
    p.add_argument("--out", default=None, help="explicit CSV path")
    run(p.parse_args())
