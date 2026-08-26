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
    rand      random k per class (baseline)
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
# Self-contained port of searcher.select_balanced_topk (byte-identical selection to the old
# sweep_eval pipeline), so eval_coreset does not depend on searcher.py / sweep_eval.py.
def _slice(ranked, n_k, mode, c_np):
    """Pick n_k indices from a class's c-descending-ranked list per `mode`."""
    size = ranked.size
    n_k = min(n_k, size)
    if n_k <= 0:
        return ranked[:0]
    if mode == "top":
        return ranked[:n_k]
    if mode == "bottom":
        return ranked[-n_k:]
    if mode == "medium":
        mid = size // 2; half = n_k // 2
        start = max(0, mid - half); end = min(size, start + n_k); start = max(0, end - n_k)
        return ranked[start:end]
    if mode == "quantile":
        asc = (np.arange(n_k) * size // n_k).astype(np.int64)   # value-quantiles i/n_k
        return ranked[(size - 1) - asc]                          # mirror into the descending list
    if mode == "uniform":
        c_class = c_np[ranked]; cmin = float(c_class.min()); cmax = float(c_class.max())
        if cmax - cmin < 1e-12:
            return ranked[:n_k]
        targets = np.linspace(cmin, cmax, n_k); avail = np.ones(size, bool); picks = []
        for t in targets:
            d = np.where(avail, np.abs(c_class - t), np.inf); p = int(np.argmin(d))
            picks.append(p); avail[p] = False
        return ranked[np.array(picks, dtype=np.int64)]
    # even: 1/3 top, 1/3 middle, 1/3 bottom (remainder favours top then middle)
    n_top = n_k // 3 + (1 if n_k % 3 >= 1 else 0)
    n_mid = n_k // 3 + (1 if n_k % 3 >= 2 else 0)
    n_bot = n_k - n_top - n_mid
    top = ranked[:n_top]; bot = ranked[-n_bot:] if n_bot > 0 else ranked[:0]
    if n_mid > 0:
        mc = size // 2; mh = n_mid // 2
        ms = max(n_top, mc - mh); me = min(size - n_bot, ms + n_mid); ms = max(n_top, me - n_mid)
        mid_part = ranked[ms:me] if ms < me else ranked[:0]
    else:
        mid_part = ranked[:0]
    return np.concatenate([top, mid_part, bot])


def select_balanced_topk_np(c_np, y_np, top_k, num_classes, mode):
    """Per-class balanced selection of `top_k` TOTAL points (searcher.select_balanced_topk port)."""
    N = len(c_np)
    if top_k is None or top_k >= N or top_k <= 0:
        return np.ones(N, dtype=bool)
    sel = []
    per_class = top_k // num_classes; remainder = top_k % num_classes
    for k in range(num_classes):
        idx = np.where(y_np == k)[0]
        if idx.size == 0:
            continue
        ranked = idx[np.argsort(-c_np[idx])]                     # c descending
        n_k = per_class + (1 if k < remainder else 0)
        sel.extend(_slice(ranked, n_k, mode, c_np).tolist())
    shortfall = top_k - len(sel)                                 # top up if a class was too small
    if shortfall > 0:
        already = set(sel)
        order = np.argsort(c_np).tolist() if mode == "bottom" else np.argsort(-c_np).tolist()
        sel.extend([i for i in order if i not in already][:shortfall])
    mask = np.zeros(N, dtype=bool); mask[np.array(sel, dtype=np.int64)] = True
    return mask


def select_mask(c, y_np, k, classes, num_classes, mode, seed):
    """Boolean mask for a per-class budget of `k` (IPC).  `rand` = balanced random per class;
    all score-region modes go through the select_balanced_topk port with total budget k*K."""
    c = np.asarray(c, float).ravel(); y_np = np.asarray(y_np).ravel()
    if mode == "rand":
        mask = np.zeros(len(c), bool); rng = np.random.RandomState(seed)
        for cls in classes:
            idx = np.where(y_np == cls)[0]
            if idx.size:
                mask[rng.choice(idx, int(min(k, idx.size)), replace=False)] = True
        return mask
    return select_balanced_topk_np(c, y_np, k * num_classes, num_classes, mode)


# ───────────────────────────── train / eval ─────────────────────────────
def train_and_eval(x, y, dataset, num_classes, test_loader, device,
                   lr, batch_size, weight_decay, epochs, loss, feature_dim, seed,
                   optimizer="adamw"):
    torch.manual_seed(seed)
    model = build_model(dataset, num_classes=num_classes, feature_dim=feature_dim).to(device)
    ds = TensorDataset(x.float(), y.long())
    loader = DataLoader(ds, batch_size=min(batch_size, len(x)), shuffle=True, drop_last=False)
    if optimizer == "sgd":
        opt = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
    else:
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


def best_config(c, x_pool, y_pool, classes, mode, k, dataset, num_classes,
                test_loader, device, a, seeds):
    """Optimal coreset performance: sweep the hyperparameter grid; for each config select the
    coreset and train once per seed, average the test accuracy over seeds, and keep the config
    with the best MEAN.  Returns (mean, std, cfg, n) at that best config -- so the reported number
    is the best attainable at this budget (as sweep_eval did), with an honest seed std at the
    chosen config rather than an optimistic per-seed max."""
    y_np = y_pool.numpy()
    best = None                                       # (mean, std, cfg, n)
    for opt_name in a.optimizers:
        for lr in a.lrs:
            for bs in a.batch_sizes:
                for wd in a.weight_decays:
                    for ep in a.epochs:
                        accs, n = [], 0
                        for s in seeds:
                            mask = select_mask(c, y_np, k, classes, num_classes, mode, seed=s)
                            n = int(mask.sum())
                            accs.append(train_and_eval(x_pool[mask], y_pool[mask], dataset,
                                                       num_classes, test_loader, device,
                                                       lr, bs, wd, ep, a.loss, a.feature_dim, s,
                                                       optimizer=opt_name))
                        mean, std = float(np.mean(accs)), float(np.std(accs))
                        if best is None or mean > best[0]:
                            best = (mean, std,
                                    dict(opt=opt_name, lr=lr, bs=bs, wd=wd, ep=ep), n)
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

    # scoring method (for tables/<method>/): from the result.pt's c_source, else the --result path
    csrc = str(cfg.get("c_source", "")).lower()
    rp = (a.result or "").replace("\\", "/")
    if a.method:
        method = a.method
    elif "proxy" in csrc or "/proxy/" in rp:
        method = "proxy"
    elif "exact" in csrc or "qp" in csrc or "/exact/" in rp:
        method = "exact"
    else:
        method = "unknown"
    tables_dir = os.path.join(a.tables_dir, method)
    os.makedirs(tables_dir, exist_ok=True)
    print(f"scoring method: {method}  ->  tables in {tables_dir}/")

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
    seeds = [a.seed + t for t in range(a.trials)]
    # For each (mode, k) we sweep the hyperparameter grid and report the BEST-mean config's
    # mean +/- std over `seeds` -- the coreset's optimal attainable accuracy at that budget.
    table = {m: {} for m in a.modes}                 # table[mode][k] = (mean, std)
    for mode in a.modes:
        for k in ks:
            mean, std, cfg, n = best_config(c, x_pool, y_pool, classes, mode, k, dataset,
                                            num_classes, test_loader, device, a, seeds)
            table[mode][k] = (mean, std)
            print(f"  {mode:9s} k={k:<3d} -> {mean:6.2f} ± {std:4.2f}%  "
                  f"(best cfg {cfg['opt']} lr={cfg['lr']} bs={cfg['bs']} wd={cfg['wd']} ep={cfg['ep']}; "
                  f"n={n}, {a.trials} seed{'s' if a.trials>1 else ''})")

    # ── print table (rows = modes, cols = k), mean ± std ──
    hdr = "mode".ljust(10) + "".join(f"k={k:<14d}" for k in ks)
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for mode in a.modes:
        print(mode.ljust(10) + "".join(f"{table[mode][k][0]:6.2f}±{table[mode][k][1]:<6.2f}" for k in ks))

    # ── CSV (separate mean and std columns per k) -> tables/<method>/ ──
    out_csv = a.out or os.path.join(tables_dir, f"coreset_eval_{dataset}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        head = ["mode"] + sum(([f"k={k}_mean", f"k={k}_std"] for k in ks), [])
        w.writerow(head)
        for mode in a.modes:
            row = [mode]
            for k in ks:
                m, s = table[mode][k]; row += [f"{m:.2f}", f"{s:.2f}"]
            w.writerow(row)
    print(f"\nsaved {out_csv}")

    # ── LaTeX: the paper's Table-1 ROW BLOCK for this dataset -> tables/<method>/ ──
    #   columns = Dataset & IPC & Random & <DSV regions in --modes order>, one row per IPC (k),
    #   \multirow dataset label, best MEAN per row bolded.  Paste under the dataset's \midrule.
    latex_path = a.latex or os.path.join(tables_dir, f"coreset_{dataset}.tex")
    cols = (["rand"] if "rand" in a.modes else []) + [m for m in a.modes if m != "rand"]
    lines = []
    for i, k in enumerate(ks):
        best = max(table[m][k][0] for m in cols)
        cells = []
        for mode in cols:
            m, s = table[mode][k]
            cell = f"{m:.2f}$\\pm${s:.2f}"
            if abs(m - best) < 1e-9:
                cell = r"\textbf{" + f"{m:.2f}" + "}" + f"$\\pm${s:.2f}"
            cells.append(cell)
        lead = f"\\multirow{{{len(ks)}}}{{*}}{{{dataset}}}" if i == 0 else ""
        lines.append(f"        {lead} & {k} & " + " & ".join(cells) + r" \\")
    with open(latex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    colnames = ["Dataset", "IPC"] + ["Random" if c == "rand" else c for c in cols]
    print(f"saved {latex_path}  (paper Table-1 row block; columns: {', '.join(colnames)})")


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
    p.add_argument("--trials", type=int, default=3,
                   help="seeds per (mode, k); reported as mean +/- std over these runs")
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
    p.add_argument("--optimizers", nargs="+", default=["adamw"], choices=["adamw", "sgd"],
                   help="optimizer(s) to sweep (matches sweep_eval; adamw default, add sgd to "
                        "reproduce runs where SGD-momentum was in the grid)")
    p.add_argument("--quick", action="store_true",
                   help="single fast config (adamw, lr 1e-3, bs 64, wd 0, 30 epochs) instead of the grid")
    p.add_argument("--device", default="auto")
    p.add_argument("--tables-dir", dest="tables_dir", default="tables",
                   help="base folder for output tables; results go to <tables-dir>/<method>/ "
                        "with method = exact | proxy (auto-detected from the result.pt / path)")
    p.add_argument("--method", default=None, choices=["exact", "proxy"],
                   help="override the auto-detected scoring method used for the tables/<method>/ folder")
    p.add_argument("--out", default=None,
                   help="explicit CSV path (default tables/<method>/coreset_eval_<dataset>.csv)")
    p.add_argument("--latex", default=None,
                   help="explicit LaTeX path (default tables/<method>/coreset_<dataset>.tex); "
                        "paper Table-1 row block, best mean/row bolded")
    a = p.parse_args()
    if a.quick:
        a.lrs, a.batch_sizes, a.weight_decays, a.epochs, a.optimizers = [1e-3], [64], [0.0], [30], ["adamw"]
    run(a)
