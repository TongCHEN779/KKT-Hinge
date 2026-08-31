"""
eval_coreset_prune.py -- PRUNE-then-CORESET, compared against coreset-on-the-full-pool.

Idea.  Prune the DSV boundary, then ask whether a classic coreset selector on that PRUNED pool
beats the same selector on the FULL pool -- i.e. does removing the aleatoric boundary first give a
better coreset.

Pipeline
  1. Prune (two rules):
        default   keep normalised score<=--eps (with |c|<=tol); eps=0 (default) prunes ALL SVs.
        --ratio   OVERRIDES eps: drop the top `ratio` by |c| (keep the (1-ratio) lowest).
     FULL pool is the baseline.
  2. Select a balanced k-per-class coreset on each pool by --methods:
        random    balanced random per class
        kcenter   greedy k-center (farthest-first) per class, in the --net checkpoint's phi space
  3. Train a fresh --net model on each coreset and report clean-test accuracy.  Prints full vs
     pruned and the delta per (method, k).

Extensible: add a selector to SELECTORS (herding, forgetting, ...) or a DC branch later.

RUN (from the DSV root).  Two independent axes: --score_net picks which model's SCORES to prune by;
--net picks the checkpoint that gives phi (k-center) + the retraining architecture + input pipeline.
Default prunes all SVs (eps=0); pass --ratio to drop a fixed top-%% instead:
  python App2_coreset/eval_coreset_prune.py --dataset cifar10 --score exact --k 1,10,50
  python App2_coreset/eval_coreset_prune.py --dataset cifar10 --score exact --score_net resnet_scratch --net dsv --ratio 0.2
  # override paths explicitly if needed:
  python App2_coreset/eval_coreset_prune.py --dataset mnist --result results/exact/mnist/result.pt \
      --ckpt checkpoints/mnist_ce.pt
"""
from __future__ import annotations
import argparse, os, csv
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torch.optim as optim

import sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval_ckpt import _load_model, build_model, _canon
from data_utils import load_dataset, load_dataset_timm, get_num_classes   # shared DSV/data_utils.py (root)
from dsv_models import TimmModel


# ───────────────────────────── prune rules (eps threshold OR top-ratio) ─────────────────────────────
def eps_keep_indices(c, eps, tol=1e-6):
    """Global indices to KEEP: min-max-normalise |c| and keep s_norm<=eps; also always keep
    effectively-zero (non-SV) points |c|<=tol, so eps=0 means "keep non-SVs / prune all SVs" even
    when the QP solver returns ~1e-11 for interior points.  Matches App1's threshold_keep_indices."""
    s = np.abs(np.asarray(c, float)).ravel()
    lo, hi = float(s.min()), float(s.max())
    s_norm = (s - lo) / (hi - lo + 1e-12)
    return np.where((s_norm <= eps) | (s <= tol))[0]


def top_prune_keep_indices(c, ratio):
    """Global indices to KEEP: drop the top `ratio` fraction by |score| (the highest-score boundary
    / support-vector points), keeping the (1-ratio) lowest-score points.  Matches App1's
    top_prune_keep_indices, so the two apps prune identically."""
    s = np.abs(np.asarray(c, float)).ravel()
    n_drop = int(round(ratio * len(s)))
    order = np.argsort(s)                      # ascending: low score (interior) first
    return order[: len(s) - n_drop]


# ───────────────────────────── coreset selectors (per class, balanced) ─────────────────────────────
def _kcenter_greedy(feats, k, rng):
    """Farthest-first traversal: indices (into feats) of a size-k k-center coreset."""
    n = len(feats)
    if k >= n:
        return np.arange(n)
    start = rng.randint(n)
    sel = [start]
    d = np.linalg.norm(feats - feats[start], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(feats - feats[i], axis=1))
    return np.array(sel, dtype=np.int64)


def select_coreset(method, pool_idx, y, phi, k, classes, rng):
    """Return GLOBAL indices of a balanced k-per-class coreset drawn from `pool_idx`."""
    picks = []
    for cls in classes:
        cls_idx = pool_idx[y[pool_idx] == cls]           # global indices of this class in the pool
        if cls_idx.size == 0:
            continue
        kk = int(min(k, cls_idx.size))
        if method == "random":
            picks.extend(rng.choice(cls_idx, kk, replace=False).tolist())
        elif method == "kcenter":
            local = _kcenter_greedy(phi[cls_idx], kk, rng)
            picks.extend(cls_idx[local].tolist())
        else:
            raise ValueError(f"unknown method {method!r}")
    return np.array(picks, dtype=np.int64)


SELECTORS = ["random", "kcenter"]     # extend here (herding, forgetting, ...) later


# ─────────────────────── --net / --score_net -> checkpoint + score paths ───────────────────────
# Two independent axes (like App2):
#   --net       the model that provides phi (k-center) AND the retraining architecture
#               -> checkpoints/<ds>{_ce,_res,_finetune}.pt
#   --score_net the model whose SCORES we prune by
#               -> results/<score>/<ds>{"",_res,_finetune}/result.pt
NET_CKPT_SUFFIX = {"dsv": "_ce", "resnet_scratch": "_res", "resnet_finetune": "_finetune"}
SCORE_NET_SUFFIX = {"dsv": "", "resnet_scratch": "_res", "resnet_finetune": "_finetune"}


def resolve_paths(dsv_root, net, score_net, score, dataset):
    """(ckpt_path, result_path) implied by --net (checkpoint) and --score_net (scores)."""
    ckpt = os.path.join(dsv_root, "checkpoints", f"{dataset}{NET_CKPT_SUFFIX[net]}.pt")
    result = os.path.join(dsv_root, "results", score,
                          f"{dataset}{SCORE_NET_SUFFIX[score_net]}", "result.pt")
    return ckpt, result


# ───────────────────────────── train / eval a fresh coreset model ─────────────────────────────
def train_and_eval(model_factory, train_subset, test_loader, device, a, seed):
    """Train a fresh model on a Subset of the (already --net-preprocessed) training set."""
    torch.manual_seed(seed)
    model = model_factory().to(device)
    loader = DataLoader(train_subset, batch_size=min(a.batch_size, max(1, len(train_subset))),
                        shuffle=True, num_workers=2, drop_last=False)
    opt = optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    lossfn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(a.epochs):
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


def make_model_factory(ck_args, dataset, num_classes):
    """Fresh (random-init) net matching the checkpoint that produced the scores, so the
    coreset-vs-full comparison is not confounded by architecture."""
    is_timm = bool(ck_args.get("scratch_timm") or ck_args.get("pretrained") or ck_args.get("pretrained_timm"))
    arch = ck_args.get("arch") or "resnet18"
    fd = ck_args.get("feature_dim")
    def factory():
        if is_timm:
            return TimmModel(arch=arch, num_classes=num_classes, pretrained=False, feature_dim=None)
        return build_model(dataset, num_classes=num_classes,
                           **({} if fd is None else {"feature_dim": fd}))
    return factory


@torch.no_grad()
def extract_phi(model, dataset, device, batch=256, workers=2):
    """phi for every point in `dataset`, in order (shuffle=False)."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers)
    return np.concatenate([model.phi(xb.to(device)).cpu().numpy() for xb, _ in loader], 0)


# ───────────────────────────── main ─────────────────────────────
def run(a):
    device = torch.device(a.device if a.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    dsv_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    # exact_cs = Crammer-Singer score: same folder as exact, read key 'c_cs', tag outputs '_cs'.
    score_root = "exact" if a.score == "exact_cs" else a.score
    score_key = "c_cs" if a.score == "exact_cs" else "c"
    cs_tag = "_cs" if a.score == "exact_cs" else ""

    # --result / --ckpt are implied by --net + --score + --dataset (explicit values still win).
    if a.result is None or a.ckpt is None:
        if not a.dataset:
            raise SystemExit("pass --dataset (needed to derive the --result/--ckpt paths from --net), "
                             "or give --result and --ckpt explicitly.")
        ck_auto, res_auto = resolve_paths(dsv_root, a.net, a.score_net, score_root, _canon(a.dataset))
        a.ckpt = a.ckpt or ck_auto
        a.result = a.result or res_auto
        print(f"[paths] net={a.net} (ckpt/phi) score_net={a.score_net} (scores)\n"
              f"        ckpt={a.ckpt}\n        result={a.result}")
    if not os.path.exists(a.result):
        raise SystemExit(f"result.pt not found: {a.result}\n  (produce it with App1's "
                         f"solve_kkt_qp.py / solve_proxy_score.py, or pass --result).")

    # SCORES + labels come from the score result.pt (aligned by sample index); the IMAGES do NOT --
    # they must use the --net model's own preprocessing, so we load them fresh below.
    ckpt = torch.load(a.result, map_location="cpu", weights_only=False)
    y = ckpt["labels"].long().numpy().ravel()
    if score_key not in ckpt:
        raise SystemExit(f"'{score_key}' not in {a.result} — run solve_cs_qp.py first to add the CS score.")
    c = np.abs(ckpt[score_key].detach().float().cpu().numpy()).ravel()
    cfg = ckpt.get("config", {}) if isinstance(ckpt.get("config", {}), dict) else {}
    dataset = _canon(a.dataset or cfg.get("dataset"))
    num_classes = get_num_classes(dataset); classes = list(range(num_classes))
    N = len(y)

    # prune rule: --ratio (top-%% by score) overrides when set; otherwise --eps threshold (default 0).
    use_ratio = a.ratio is not None
    prune_tag = f"ratio{a.ratio}" if use_ratio else f"eps{a.eps}"

    # the --net model: gives phi (for k-center) + the retraining architecture + the input pipeline
    if a.ckpt and not os.path.exists(a.ckpt):
        raise SystemExit(f"checkpoint not found: {a.ckpt}\n  (train it with train_hinge.py, or pass "
                         f"--ckpt; k-center + architecture matching need it).")
    model, ck_args = _load_model(a.ckpt, dataset, device)
    factory = make_model_factory(ck_args, dataset, num_classes)
    is_timm = bool(ck_args.get("scratch_timm") or ck_args.get("pretrained") or ck_args.get("pretrained_timm"))
    img = ck_args.get("image_size", 224)

    # training + test images with the --NET model's preprocessing (native for dsv, timm 224 for resnet)
    load_tr = (lambda tr: load_dataset_timm(dataset, a.data_root, train=tr, image_size=img)) if is_timm \
        else (lambda tr: load_dataset(dataset, a.data_root, train=tr))
    train_full = load_tr(True)
    if len(train_full) != N:
        raise SystemExit(f"score/data mismatch: scores have N={N} but the {dataset} train set has "
                         f"{len(train_full)} samples.")
    test_loader = DataLoader(load_tr(False), batch_size=1024, shuffle=False, num_workers=2)

    phi = extract_phi(model, train_full, device) if "kcenter" in a.methods else None

    pruned = top_prune_keep_indices(c, a.ratio) if use_ratio else eps_keep_indices(c, a.eps)
    pools = {"full": np.arange(N), "pruned": pruned}
    desc = f"drop top {a.ratio:.0%} by score" if use_ratio else f"keep score<={a.eps} (eps, prune SVs)"
    print(f"dataset={dataset} N={N} classes={num_classes}  {desc}  "
          f"pruned pool = {len(pools['pruned'])}/{N} kept ({len(pools['pruned'])/N:.1%})")
    print(f"methods={a.methods}  k={a.k}  arch={'TimmModel' if is_timm else type(factory()).__name__}")

    seeds = [a.seed + t for t in range(a.trials)]
    # table[method][pool][k] = (mean, std)
    table = {m: {p: {} for p in pools} for m in a.methods}
    for method in a.methods:
        for pool_name, pool_idx in pools.items():
            for k in a.k:
                accs = []
                for s in seeds:
                    rng = np.random.RandomState(s)
                    sel = select_coreset(method, pool_idx, y, phi, k, classes, rng)
                    sub = Subset(train_full, [int(i) for i in sel])
                    accs.append(train_and_eval(factory, sub, test_loader, device, a, s))
                table[method][pool_name][k] = (float(np.mean(accs)), float(np.std(accs)), len(sel))
                mean, std, n = table[method][pool_name][k]
                print(f"  {method:8s} {pool_name:6s} k={k:<3d} -> {mean:6.2f} ± {std:4.2f}%  (n={n})")

    # ── comparison table: full vs pruned vs delta, per (method, k) ──
    print("\n" + "=" * 64)
    hdr = f"{'method':8s} {'pool':7s}" + "".join(f"k={k:<10d}" for k in a.k)
    print(hdr + "\n" + "-" * len(hdr))
    for method in a.methods:
        for pool_name in ("full", "pruned"):
            row = f"{method:8s} {pool_name:7s}"
            for k in a.k:
                m, sd, _ = table[method][pool_name][k]; row += f"{m:5.2f}±{sd:<5.2f}"
            print(row)
        drow = f"{'':8s} {'Δ(p-f)':7s}"
        for k in a.k:
            d = table[method]["pruned"][k][0] - table[method]["full"][k][0]
            drow += f"{d:+5.2f}     "
        print(drow + "\n")

    # ── CSV -> <DSV root>/tables/<score-folder>/ ──
    # folder keyed by --score_net: tables/exact, exact_res, exact_finetune (and proxy*)
    tables_dir = a.tables_dir if os.path.isabs(a.tables_dir) else os.path.join(dsv_root, a.tables_dir)
    score_folder = f"{score_root}{SCORE_NET_SUFFIX[a.score_net]}"   # exact_cs -> exact folder
    out_dir = os.path.join(tables_dir, score_folder)
    os.makedirs(out_dir, exist_ok=True)
    out_csv = a.out or os.path.join(out_dir, f"prune_coreset_{dataset}_net-{a.net}_{prune_tag}{cs_tag}.csv")
    prune_col = "ratio" if use_ratio else "eps"
    prune_val = a.ratio if use_ratio else a.eps
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "pool", prune_col] + sum(([f"k={k}_mean", f"k={k}_std"] for k in a.k), []))
        for method in a.methods:
            for pool_name in pools:
                row = [method, pool_name, prune_val]
                for k in a.k:
                    m, sd, _ = table[method][pool_name][k]; row += [f"{m:.2f}", f"{sd:.2f}"]
                w.writerow(row)
    print(f"saved {out_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=None,
                   help="dataset; needed to auto-derive --result/--ckpt from --net (or read from result.pt)")
    p.add_argument("--net", default="dsv",
                   choices=["dsv", "resnet_scratch", "resnet_finetune"],
                   help="model providing phi (k-center) + the retraining architecture -> "
                        "checkpoints/<ds>{_ce,_res,_finetune}.pt (default dsv).")
    p.add_argument("--score_net", default="dsv",
                   choices=["dsv", "resnet_scratch", "resnet_finetune"],
                   help="model whose SCORES we prune by -> results/<score>/<ds>{'',_res,_finetune}/ "
                        "(default dsv).  Independent of --net.")
    p.add_argument("--score", default="exact", choices=["exact", "proxy", "exact_cs"],
                   help="which score root (results/<score>/...) the result.pt lives under")
    p.add_argument("--result", default=None,
                   help="result.pt with keys x/labels/c (default: implied by --net/--score/--dataset)")
    p.add_argument("--ckpt", default=None,
                   help="checkpoint behind the scores; gives phi (k-center) + retraining architecture "
                        "(default: implied by --net/--dataset)")
    p.add_argument("--eps", type=float, default=0.0,
                   help="DEFAULT prune rule (used unless --ratio is given): keep normalised score<=eps "
                        "(with |c|<=tol tolerance). Default 0.0 = keep non-SVs / prune ALL support vectors.")
    p.add_argument("--ratio", type=float, default=None,
                   help="if set, OVERRIDES --eps: drop the top `ratio` highest-score points "
                        "(keep the (1-ratio) lowest). e.g. --ratio 0.1 drops the top 10%.")
    p.add_argument("--methods", type=lambda s: [m.strip() for m in s.split(",")],
                   default=["random", "kcenter"], help=f"comma list from {SELECTORS}")
    p.add_argument("--k", type=lambda s: [int(v) for v in s.split(",")], default=[1, 10, 50],
                   help="images-per-class budgets (default 1,10,50)")
    p.add_argument("--trials", type=int, default=3, help="seeds per (method,pool,k)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", dest="data_root", default="./data")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=64)
    p.add_argument("--weight-decay", dest="weight_decay", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--device", default="auto")
    p.add_argument("--tables-dir", dest="tables_dir", default="tables")
    p.add_argument("--out", default=None, help="explicit CSV path")
    a = p.parse_args()
    bad = [m for m in a.methods if m not in SELECTORS]
    if bad:
        p.error(f"unknown methods {bad}; choose from {SELECTORS}")
    run(a)
