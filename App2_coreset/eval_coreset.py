"""
eval_coreset.py -- score-region coreset -> train -> test-accuracy table.

For every selection mode and budget k (images per class): select a balanced k-per-class coreset by
the DSV score region, train a fresh --net model on it, and report clean-test accuracy; prints the
(mode x k) table plus a CSV and LaTeX row block saved IN THE SCORE FOLDER (e.g.
results/exact/cifar10/).

Two independent axes (like the pruning app): --score_net picks which model's SCORES to select by;
--net picks the checkpoint that gives the retraining architecture + input pipeline.

Selection modes (per class, over points sorted by score c):
    rand      random k per class (baseline)
    top       highest c   (closest to the margin -- the support vectors)
    bottom    lowest  c   (deep interior)
    medium    middle of the c distribution
    even      1/3 top + 1/3 middle + 1/3 bottom
    quantile  k points at evenly spaced RANKS of c   (uniform in the CDF)
    uniform   k points at evenly spaced VALUES of c  (uniform in [c_min, c_max])
NOTE: on the EXACT score the non-SV mass is numerically ~0, so only `top` (the SVs) is meaningful
for the region modes; use --score proxy for spread-based modes (medium/bottom/quantile/uniform).

RUN (from the DSV root)
  python App2_coreset/eval_coreset.py --dataset cifar10 --score proxy --k 1,10,50
  python App2_coreset/eval_coreset.py --dataset cifar10 --score exact --score_net resnet_scratch --net dsv --modes rand,top
"""
from __future__ import annotations
import argparse, os, csv, numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torch.optim as optim

import sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data_utils import load_dataset, load_dataset_timm, get_num_classes
from eval_ckpt import build_model, _canon
from dsv_models import TimmModel

NET_CKPT_SUFFIX = {"dsv": "_ce", "resnet_scratch": "_res", "resnet_finetune": "_finetune"}
SCORE_NET_SUFFIX = {"dsv": "", "resnet_scratch": "_res", "resnet_finetune": "_finetune"}


# ───────────────────────────── selection (unchanged) ─────────────────────────────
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
        asc = (np.arange(n_k) * size // n_k).astype(np.int64)
        return ranked[(size - 1) - asc]
    if mode == "uniform":
        c_class = c_np[ranked]; cmin = float(c_class.min()); cmax = float(c_class.max())
        if cmax - cmin < 1e-12:
            return ranked[:n_k]
        targets = np.linspace(cmin, cmax, n_k); avail = np.ones(size, bool); picks = []
        for t in targets:
            d = np.where(avail, np.abs(c_class - t), np.inf); p = int(np.argmin(d))
            picks.append(p); avail[p] = False
        return ranked[np.array(picks, dtype=np.int64)]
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
    N = len(c_np)
    if top_k is None or top_k >= N or top_k <= 0:
        return np.ones(N, dtype=bool)
    sel = []
    per_class = top_k // num_classes; remainder = top_k % num_classes
    for k in range(num_classes):
        idx = np.where(y_np == k)[0]
        if idx.size == 0:
            continue
        ranked = idx[np.argsort(-c_np[idx])]
        n_k = per_class + (1 if k < remainder else 0)
        sel.extend(_slice(ranked, n_k, mode, c_np).tolist())
    shortfall = top_k - len(sel)
    if shortfall > 0:
        already = set(sel)
        order = np.argsort(c_np).tolist() if mode == "bottom" else np.argsort(-c_np).tolist()
        sel.extend([i for i in order if i not in already][:shortfall])
    mask = np.zeros(N, dtype=bool); mask[np.array(sel, dtype=np.int64)] = True
    return mask


def select_mask(c, y_np, k, classes, num_classes, mode, seed):
    c = np.asarray(c, float).ravel(); y_np = np.asarray(y_np).ravel()
    if mode == "rand":
        mask = np.zeros(len(c), bool); rng = np.random.RandomState(seed)
        for cls in classes:
            idx = np.where(y_np == cls)[0]
            if idx.size:
                mask[rng.choice(idx, int(min(k, idx.size)), replace=False)] = True
        return mask
    return select_balanced_topk_np(c, y_np, k * num_classes, num_classes, mode)


# ───────────────────────────── model + train / eval ─────────────────────────────
def make_model_factory(ck_args, dataset, num_classes):
    """Fresh (random-init) net matching the --net checkpoint's architecture."""
    is_timm = bool(ck_args.get("scratch_timm") or ck_args.get("pretrained") or ck_args.get("pretrained_timm"))
    arch = ck_args.get("arch") or "resnet18"; fd = ck_args.get("feature_dim")
    def factory():
        if is_timm:
            return TimmModel(arch=arch, num_classes=num_classes, pretrained=False, feature_dim=None)
        return build_model(dataset, num_classes=num_classes, **({} if fd is None else {"feature_dim": fd}))
    return factory


def train_and_eval(model_factory, train_subset, test_loader, device,
                   lr, batch_size, weight_decay, epochs, loss, seed, optimizer="adamw"):
    torch.manual_seed(seed)
    model = model_factory().to(device)
    loader = DataLoader(train_subset, batch_size=min(batch_size, max(1, len(train_subset))),
                        shuffle=True, num_workers=2, drop_last=False)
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


def best_config(c, y_np, train_full, factory, classes, mode, k, num_classes, test_loader, device, a, seeds):
    """Sweep the hyperparameter grid; per config select the coreset and train once per seed on a
    Subset of the --net-preprocessed training set; keep the config with the best MEAN test acc."""
    best = None
    for opt_name in a.optimizers:
        for lr in a.lrs:
            for bs in a.batch_sizes:
                for wd in a.weight_decays:
                    for ep in a.epochs:
                        accs, n = [], 0
                        for s in seeds:
                            mask = select_mask(c, y_np, k, classes, num_classes, mode, seed=s)
                            idx = np.where(mask)[0]; n = int(idx.size)
                            sub = Subset(train_full, [int(i) for i in idx])
                            accs.append(train_and_eval(factory, sub, test_loader, device,
                                                       lr, bs, wd, ep, a.loss, s, optimizer=opt_name))
                        mean, std = float(np.mean(accs)), float(np.std(accs))
                        if best is None or mean > best[0]:
                            best = (mean, std, dict(opt=opt_name, lr=lr, bs=bs, wd=wd, ep=ep), n)
    return best


# ───────────── special modes: whole DSV set / whole non-DSV set vs same-size random ─────────────
SPECIAL_MODES = {"rand_top", "rand_bottom"}


def _eval_fixed(idx_fn, cfg, a, factory, train_full, test_loader, device, seeds):
    """Mean±std test acc training on idx_fn(seed) with a SINGLE fixed config (no grid sweep)."""
    accs, n = [], 0
    for s in seeds:
        idx = idx_fn(s); n = len(idx)
        sub = Subset(train_full, [int(i) for i in idx])
        accs.append(train_and_eval(factory, sub, test_loader, device,
                                   cfg["lr"], cfg["bs"], cfg["wd"], cfg["ep"], a.loss, s, optimizer=cfg["opt"]))
    return float(np.mean(accs)), float(np.std(accs)), n


def run_special(a, c, y, train_full, factory, test_loader, device, seeds, dataset, cs_tag, tol=1e-6):
    """--modes rand_top / rand_bottom: train on the WHOLE DSV set (top, score>tol) or the WHOLE
    non-DSV set (bottom, score<=tol), vs a same-size global random set.  No --k (budget = |set|).
    Uses the FIXED full-dataset training recipe (--full-*), not the hyperparameter grid."""
    N = len(y)
    cfg = dict(opt=a.full_opt, lr=a.full_lr, bs=a.full_bs, wd=a.full_wd, ep=a.full_epochs)
    print(f"[full-setting] opt={cfg['opt']} lr={cfg['lr']} bs={cfg['bs']} wd={cfg['wd']} epochs={cfg['ep']} (no grid)")
    dsv = np.where(np.abs(c) > tol)[0]; nondsv = np.where(np.abs(c) <= tol)[0]
    modes = [m for m in a.modes if m in SPECIAL_MODES]
    rows = []
    for mode in modes:
        sel, lab = (dsv, "DSV (all SVs, top)") if mode == "rand_top" else (nondsv, "non-DSV (interior, bottom)")
        budget = len(sel)
        if budget == 0 or budget >= N:
            print(f"[{mode}] degenerate budget={budget}/{N}; skipping"); continue
        m_sel, sd_sel, _ = _eval_fixed(lambda s, u=sel: u, cfg, a, factory, train_full, test_loader, device, seeds)
        m_rnd, sd_rnd, _ = _eval_fixed(lambda s, b=budget: np.random.RandomState(s).choice(N, b, replace=False),
                                       cfg, a, factory, train_full, test_loader, device, seeds)
        print(f"[{mode}] budget={budget} ({budget/N:.1%})  random={m_rnd:.2f}±{sd_rnd:.2f}  "
              f"{lab}={m_sel:.2f}±{sd_sel:.2f}  Δ(sel−rand)={m_sel-m_rnd:+.2f}")
        rows.append((mode, budget, m_rnd, sd_rnd, m_sel, sd_sel, lab))
    out_dir = os.path.dirname(os.path.abspath(a.result)); os.makedirs(out_dir, exist_ok=True)
    tag = "_".join(modes)
    out_csv = a.out or os.path.join(out_dir, f"coreset_eval_{dataset}_net-{a.net}{cs_tag}_{tag}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "budget", "random_mean", "random_std", "selected_mean", "selected_std",
                    "selected_label", "delta"])
        for mode, budget, mr, sr, ms, ss, lab in rows:
            w.writerow([mode, budget, f"{mr:.2f}", f"{sr:.2f}", f"{ms:.2f}", f"{ss:.2f}", lab, f"{ms-mr:+.2f}"])
    print(f"saved {out_csv}")


# ───────────────────────────── main ─────────────────────────────
def run(a):
    device = torch.device(a.device if a.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    dsv_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    # exact_cs = Crammer-Singer score: same folder as exact, read key 'c_cs', tag outputs '_cs'.
    score_root = "exact" if a.score == "exact_cs" else a.score
    score_key = "c_cs" if a.score == "exact_cs" else "c"
    cs_tag = "_cs" if a.score == "exact_cs" else ""

    # --result / --ckpt implied by --score / --score_net / --net / --dataset (explicit values win)
    if a.result is None or a.ckpt is None:
        if not a.dataset:
            raise SystemExit("pass --dataset to derive --result/--ckpt from --score/--score_net/--net.")
        ds0 = _canon(a.dataset)
        a.ckpt = a.ckpt or os.path.join(dsv_root, "checkpoints", f"{ds0}{NET_CKPT_SUFFIX[a.net]}.pt")
        a.result = a.result or os.path.join(dsv_root, "results", score_root,
                                            f"{ds0}{SCORE_NET_SUFFIX[a.score_net]}", "result.pt")
    if not os.path.exists(a.result):
        raise SystemExit(f"result.pt not found: {a.result}  (produce it with solve_kkt_qp.py / solve_proxy_score.py)")

    ckpt = torch.load(a.result, map_location="cpu", weights_only=False)
    y = ckpt["labels"].long().numpy().ravel()
    if score_key not in ckpt:
        raise SystemExit(f"'{score_key}' not in {a.result} — run solve_cs_qp.py first to add the CS score.")
    c = np.abs(ckpt[score_key].detach().float().cpu().numpy()).ravel()
    cfg = ckpt.get("config", {}) if isinstance(ckpt.get("config", {}), dict) else {}
    dataset = _canon(a.dataset or cfg.get("dataset"))
    num_classes = get_num_classes(dataset); classes = list(range(num_classes)); N = len(y)

    # architecture + input pipeline from the --net checkpoint
    ck_args = torch.load(a.ckpt, map_location="cpu", weights_only=False).get("args", {}) if os.path.exists(a.ckpt) else {}
    factory = make_model_factory(ck_args, dataset, num_classes)
    is_timm = bool(ck_args.get("scratch_timm") or ck_args.get("pretrained") or ck_args.get("pretrained_timm"))
    img = ck_args.get("image_size", 224)
    load_tr = (lambda tr: load_dataset_timm(dataset, a.data_root, train=tr, image_size=img)) if is_timm \
        else (lambda tr: load_dataset(dataset, a.data_root, train=tr))
    train_full = load_tr(True)
    if len(train_full) != N:
        raise SystemExit(f"score/data mismatch: scores N={N} vs {dataset} train {len(train_full)}.")
    test_loader = DataLoader(load_tr(False), batch_size=1024, shuffle=False, num_workers=2)

    arch = "TimmModel" if is_timm else type(factory()).__name__
    print(f"[paths] result={a.result}\n        ckpt={a.ckpt}")
    print(f"dataset={dataset} N={N} classes={num_classes}  score={a.score} score_net={a.score_net} "
          f"train_net={a.net} ({arch})")

    seeds = [a.seed + t for t in range(a.trials)]

    # special DSV-budget modes (rand_top / rand_bottom): no --k; compare to same-size random.
    if set(a.modes) & SPECIAL_MODES:
        if any(m not in SPECIAL_MODES for m in a.modes):
            print(f"[note] ignoring non-special modes {[m for m in a.modes if m not in SPECIAL_MODES]} "
                  f"in rand_top/rand_bottom run")
        run_special(a, c, y, train_full, factory, test_loader, device, seeds, dataset, cs_tag)
        return

    ks = a.k
    table = {m: {} for m in a.modes}
    for mode in a.modes:
        for k in ks:
            mean, std, bcfg, n = best_config(c, y, train_full, factory, classes, mode, k,
                                             num_classes, test_loader, device, a, seeds)
            table[mode][k] = (mean, std)
            print(f"  {mode:9s} k={k:<3d} -> {mean:6.2f} ± {std:4.2f}%  "
                  f"(best {bcfg['opt']} lr={bcfg['lr']} bs={bcfg['bs']} wd={bcfg['wd']} ep={bcfg['ep']}; n={n})")

    hdr = "mode".ljust(10) + "".join(f"k={k:<14d}" for k in ks)
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for mode in a.modes:
        print(mode.ljust(10) + "".join(f"{table[mode][k][0]:6.2f}±{table[mode][k][1]:<6.2f}" for k in ks))

    # ── CSV + LaTeX -> the SCORE FOLDER (next to result.pt), e.g. results/exact/cifar10/ ──
    out_dir = os.path.dirname(os.path.abspath(a.result)); os.makedirs(out_dir, exist_ok=True)
    out_csv = a.out or os.path.join(out_dir, f"coreset_eval_{dataset}_net-{a.net}{cs_tag}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode"] + sum(([f"k={k}_mean", f"k={k}_std"] for k in ks), []))
        for mode in a.modes:
            row = [mode]
            for k in ks:
                m, s = table[mode][k]; row += [f"{m:.2f}", f"{s:.2f}"]
            w.writerow(row)
    print(f"\nsaved {out_csv}")

    latex_path = a.latex or os.path.join(out_dir, f"coreset_{dataset}_net-{a.net}{cs_tag}.tex")
    cols = (["rand"] if "rand" in a.modes else []) + [m for m in a.modes if m != "rand"]
    lines = []
    for i, k in enumerate(ks):
        best = max(table[m][k][0] for m in cols)
        cells = []
        for mode in cols:
            m, s = table[mode][k]
            cell = (r"\textbf{" + f"{m:.2f}" + "}" if abs(m - best) < 1e-9 else f"{m:.2f}") + f"$\\pm${s:.2f}"
            cells.append(cell)
        lead = f"\\multirow{{{len(ks)}}}{{*}}{{{dataset}}}" if i == 0 else ""
        lines.append(f"        {lead} & {k} & " + " & ".join(cells) + r" \\")
    with open(latex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {latex_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=None, help="needed to derive --result/--ckpt (or read from result.pt)")
    p.add_argument("--score", default="exact", choices=["exact", "proxy", "exact_cs"],
                   help="exact_cs = Crammer-Singer score (key 'c_cs' in the exact folder); outputs get a _cs suffix")
    p.add_argument("--score_net", default="dsv", choices=["dsv", "resnet_scratch", "resnet_finetune"],
                   help="which model's SCORES to select by -> results/<score>/<ds>{'',_res,_finetune}/")
    p.add_argument("--net", default="dsv", choices=["dsv", "resnet_scratch", "resnet_finetune"],
                   help="model to TRAIN each coreset with -> checkpoints/<ds>{_ce,_res,_finetune}.pt")
    p.add_argument("--result", default=None, help="result.pt (default: implied by score/score_net/dataset)")
    p.add_argument("--ckpt", default=None, help="checkpoint for the training architecture (implied by net)")
    p.add_argument("--data-root", dest="data_root", default="./data")
    p.add_argument("--k", type=lambda s: [int(v) for v in s.split(",")], default=[1, 10, 50],
                   help="comma list of images-per-class budgets (default 1,10,50)")
    p.add_argument("--modes", type=lambda s: [m.strip() for m in s.split(",")],
                   default=["rand", "top", "medium", "bottom", "even", "quantile"],
                   help="comma list: rand,top,medium,bottom,even,quantile,uniform (per-class, need --k). "
                        "OR the special budget modes rand_top / rand_bottom = train on the WHOLE DSV set "
                        "(all SVs) / WHOLE non-DSV set vs same-size random (no --k needed).")
    p.add_argument("--trials", type=int, default=3, help="seeds per (mode,k)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--loss", default="ce", choices=["ce", "hinge"])
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-4, 5e-4, 1e-3, 5e-3])
    p.add_argument("--batch-sizes", dest="batch_sizes", type=int, nargs="+", default=[16, 64, 128])
    p.add_argument("--weight-decays", dest="weight_decays", type=float, nargs="+", default=[0.0, 1e-4])
    p.add_argument("--epochs", type=int, nargs="+", default=[30, 60])
    p.add_argument("--optimizers", nargs="+", default=["adamw"], choices=["adamw", "sgd"])
    # fixed full-dataset recipe used by the special modes rand_top / rand_bottom (no grid sweep)
    p.add_argument("--full-opt", dest="full_opt", default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--full-lr", dest="full_lr", type=float, default=1e-3)
    p.add_argument("--full-bs", dest="full_bs", type=int, default=128)
    p.add_argument("--full-wd", dest="full_wd", type=float, default=1e-4)
    p.add_argument("--full-epochs", dest="full_epochs", type=int, default=60)
    p.add_argument("--quick", action="store_true",
                   help="single fast config (adamw, lr 1e-3, bs 64, wd 0, 30 epochs) instead of the grid")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="explicit CSV path (default: <score folder>/coreset_eval_<ds>_net-<net>.csv)")
    p.add_argument("--latex", default=None, help="explicit LaTeX path (default: <score folder>/coreset_<ds>_net-<net>.tex)")
    a = p.parse_args()
    if a.quick:
        a.lrs, a.batch_sizes, a.weight_decays, a.epochs, a.optimizers = [1e-3], [64], [0.0], [30], ["adamw"]
    run(a)
