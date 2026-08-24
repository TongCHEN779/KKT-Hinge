"""
eval_coreset.py -- ONE script: result.pt -> coreset -> train -> test accuracy table.

Replaces the old two-step flow (view_selection.py to slice a pool, then sweep_eval.py to train
and evaluate).  Given a result.pt (keys x / labels / c), it directly, for every selection mode
and every budget k (images per class):
    1. selects a balanced k-per-class coreset by the score c,
    2. trains a fresh network on it,
    3. evaluates clean test accuracy,
and prints the (mode x k) table -- the same layout used in the paper -- plus a CSV and,
optionally, a LaTeX table.

Selection modes (per class, over points sorted by score c):
    rand      random k per class (baseline; averaged over --trials seeds)
    top       highest c   (closest to the margin -- the support vectors)
    bottom    lowest  c   (deep interior)
    medium    middle of the c distribution
    even      1/3 top + 1/3 middle + 1/3 bottom
    quantile  k points at evenly spaced RANKS of c   (uniform in the CDF)
    uniform   k points at evenly spaced VALUES of c  (uniform in [c_min, c_max])

Per (mode, k) we sweep a small hyperparameter grid (lr x batch_size x weight_decay x epochs)
and report the BEST clean test accuracy -- matching sweep_eval.py's "best attainable at this
budget" semantics.  Shrink the grid (or pass --quick) for speed.

RUN (from the DSV root, so shared data/ resolves)
  python App1_coreset/eval_coreset.py --result results/mnist/result.pt --dataset mnist
  python App1_coreset/eval_coreset.py --result results/cifar10/result.pt --dataset cifar10 \
      --k 1,10,50 --modes rand,top,medium,bottom,even,quantile --latex out.tex
  # quick single-config pass (much faster, slightly lower numbers):
  python App1_coreset/eval_coreset.py --result results/mnist/result.pt --dataset mnist --quick
"""
from __future__ import annotations
import argparse, os, csv, numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim

from data_utils import load_dataset, get_num_classes
from eval_ckpt import build_model, _canon


# ───────────────────────────── selection ─────────────────────────────
def select_coreset(c, y, k, classes, mode, seed=0):
    """Boolean mask selecting k points PER CLASS from the pool by score c (mode as above)."""
    c = np.asarray(c, float).ravel(); y = np.asarray(y).ravel()
    mask = np.zeros(len(c), bool); rng = np.random.RandomState(seed)
    for cls in classes:
        idx = np.where(y == cls)[0]
        if len(idx) == 0:
            continue
        kk = int(min(k, len(idx)))
        order = idx[np.argsort(-c[idx])]              # high c -> low c
        n = len(order)
        if mode == "rand":
            pick = rng.choice(idx, kk, replace=False)
        elif mode == "top":
            pick = order[:kk]
        elif mode == "bottom":
            pick = order[n - kk:]
        elif mode == "medium":
            s = (n - kk) // 2; pick = order[s:s + kk]
        elif mode == "even":
            kt = kk // 3; km = kk // 3; kb = kk - kt - km
            s = (n - km) // 2
            pick = np.concatenate([order[:kt], order[s:s + km],
                                   order[n - kb:] if kb else order[:0]])
        elif mode == "quantile":                      # evenly spaced ranks (uniform in CDF)
            pos = np.unique(np.linspace(0, n - 1, kk).round().astype(int))
            pick = order[pos]
        elif mode == "uniform":                       # evenly spaced score values
            cv = c[idx]; targets = np.linspace(cv.min(), cv.max(), kk)
            pick = np.array([idx[np.argmin(np.abs(cv - t))] for t in targets])
        else:
            raise ValueError(f"unknown mode {mode!r}")
        mask[pick] = True
    return mask


# ───────────────────────────── train / eval ─────────────────────────────
def train_and_eval(x, y, dataset, num_classes, test_loader, device,
                   lr, batch_size, weight_decay, epochs, loss, feature_dim, seed):
    torch.manual_seed(seed)
    model = build_model(dataset, num_classes=num_classes, feature_dim=feature_dim).to(device)
    ds = TensorDataset(x.float(), y.long())
    loader = DataLoader(ds, batch_size=min(batch_size, len(x)), shuffle=True, drop_last=False)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if loss == "hinge":
        from train_hinge import multiclass_hinge_loss
        lossfn = lambda o, t: multiclass_hinge_loss(o, t, 1.0)
    else:
        lossfn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); lossfn(model(xb), yb).backward(); opt.step()
        sch.step()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item(); total += xb.size(0)
    return 100.0 * correct / max(total, 1)


def best_over_grid(x, y, dataset, num_classes, test_loader, device, a, seed):
    """Best clean test accuracy over the hyperparameter grid for one coreset."""
    best = -1.0
    for lr in a.lrs:
        for bs in a.batch_sizes:
            for wd in a.weight_decays:
                for ep in a.epochs:
                    acc = train_and_eval(x, y, dataset, num_classes, test_loader, device,
                                         lr, bs, wd, ep, a.loss, a.feature_dim, seed)
                    best = max(best, acc)
    return best


# ───────────────────────────── main ─────────────────────────────
def run(a):
    device = torch.device(a.device if a.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(a.result, map_location="cpu", weights_only=False)
    x_pool = ckpt["x"].float(); y_pool = ckpt["labels"].long()
    c = np.abs(ckpt["c"].detach().float().cpu().numpy()).ravel()
    cfg = ckpt.get("config", {}) if isinstance(ckpt.get("config", {}), dict) else {}
    dataset = _canon(a.dataset or cfg.get("dataset"))
    num_classes = get_num_classes(dataset)
    classes = list(range(num_classes))

    # ── SAME architecture as the full-dataset model ──
    # The fresh net trained on each coreset must match the net the full dataset was trained on,
    # else the coreset-vs-full comparison is confounded by capacity.  Resolve feature_dim from:
    #   explicit --feature-dim  >  --ckpt's saved args  >  result.pt config  >  128 (train_hinge default).
    fd = a.feature_dim
    if fd is None and a.ckpt:
        fd = torch.load(a.ckpt, map_location="cpu", weights_only=False).get("args", {}).get("feature_dim")
    if fd is None:
        fd = cfg.get("feature_dim")
    if fd is None:
        fd = 128                                     # train_hinge.py's --feature_dim default
    a.feature_dim = int(fd)
    arch = type(build_model(dataset, num_classes=num_classes, feature_dim=a.feature_dim)).__name__
    print(f"pool={x_pool.shape}  dataset={dataset}  classes={num_classes}  "
          f"c: graded={(c > c.min()*1.01+1e-12).sum()}/{len(c)}")
    print(f"architecture: {arch}(feature_dim={a.feature_dim})  "
          f"-- same as the full-dataset model")

    # test set once
    test_ds = load_dataset(dataset, a.data_root, train=False)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False, num_workers=2)

    ks = a.k
    table = {m: {} for m in a.modes}
    for mode in a.modes:
        for k in ks:
            trials = a.trials if mode == "rand" else 1     # rand averaged; others deterministic
            accs = []
            for t in range(trials):
                mask = select_coreset(c, y_pool.numpy(), k, classes, mode, seed=a.seed + t)
                xs, ys = x_pool[mask], y_pool[mask]
                accs.append(best_over_grid(xs, ys, dataset, num_classes, test_loader, device,
                                           a, seed=a.seed + t))
            table[mode][k] = float(np.mean(accs))
            print(f"  {mode:9s} k={k:<3d} -> {table[mode][k]:6.2f}%  "
                  f"(n={int(mask.sum())}{', avg %d trials' % trials if trials>1 else ''})")

    # ── print table (rows = modes, cols = k) ──
    hdr = "mode".ljust(10) + "".join(f"k={k:<8d}" for k in ks)
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for mode in a.modes:
        print(mode.ljust(10) + "".join(f"{table[mode][k]:<10.2f}" for k in ks))

    # ── CSV ──
    out_csv = a.out or os.path.join(os.path.dirname(a.result) or ".", f"coreset_eval_{dataset}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["mode"] + [f"k={k}" for k in ks])
        for mode in a.modes:
            w.writerow([mode] + [f"{table[mode][k]:.2f}" for k in ks])
    print(f"\nsaved {out_csv}")

    # ── optional LaTeX (rows = modes, cols = k; best per column bolded) ──
    if a.latex:
        best_per_k = {k: max(table[m][k] for m in a.modes) for k in ks}
        lines = [r"\begin{tabular}{l" + "c" * len(ks) + "}", r"  \toprule",
                 "  " + " & ".join(["mode"] + [f"$k={k}$" for k in ks]) + r" \\", r"  \midrule"]
        for mode in a.modes:
            cells = []
            for k in ks:
                v = f"{table[mode][k]:.2f}"
                if abs(table[mode][k] - best_per_k[k]) < 1e-9:
                    v = r"\textbf{" + v + "}"
                cells.append(v)
            lines.append("  " + " & ".join([mode] + cells) + r" \\")
        lines += [r"  \bottomrule", r"\end{tabular}"]
        with open(a.latex, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"saved {a.latex}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--result", required=True, help="result.pt with keys x / labels / c")
    p.add_argument("--dataset", default=None, help="defaults to the result.pt config's dataset")
    p.add_argument("--data-root", dest="data_root", default="./data")
    p.add_argument("--k", type=lambda s: [int(v) for v in s.split(",")], default=[1, 10, 50],
                   help="comma list of images-per-class budgets (default 1,10,50)")
    p.add_argument("--modes", type=lambda s: [m.strip() for m in s.split(",")],
                   default=["rand", "top", "medium", "bottom", "even", "quantile"],
                   help="comma list: rand,top,medium,bottom,even,quantile,uniform")
    p.add_argument("--trials", type=int, default=3, help="seeds to average for the rand baseline")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt", default=None,
                   help="full-dataset checkpoint; its saved feature_dim is inherited so the "
                        "coreset-retrained net matches the full-dataset architecture exactly")
    p.add_argument("--feature-dim", dest="feature_dim", type=int, default=None,
                   help="force the feature dim (else inherited from --ckpt / result.pt config, "
                        "else 128 = train_hinge.py default, matching the full-dataset model)")
    p.add_argument("--loss", default="ce", choices=["ce", "hinge"])
    # hyperparameter grid (best test acc over it is reported) -- matches sweep_eval defaults
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-4, 5e-4, 1e-3, 5e-3])
    p.add_argument("--batch-sizes", dest="batch_sizes", type=int, nargs="+", default=[16, 64, 128])
    p.add_argument("--weight-decays", dest="weight_decays", type=float, nargs="+", default=[0.0, 1e-4])
    p.add_argument("--epochs", type=int, nargs="+", default=[30, 60])
    p.add_argument("--quick", action="store_true",
                   help="single fast config (lr 1e-3, bs 64, wd 0, 30 epochs) instead of the grid")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="CSV path (default coreset_eval_<dataset>.csv beside result.pt)")
    p.add_argument("--latex", default=None, help="also write a LaTeX table to this path")
    a = p.parse_args()
    if a.quick:
        a.lrs, a.batch_sizes, a.weight_decays, a.epochs = [1e-3], [64], [0.0], [30]
    run(a)
