"""
forgettability.py -- self-contained: for each region-selected coreset U, train on S\\U and measure
the forgettability  F(U) = acc(S) - acc(S \\ U).

Where eval_coreset.py trains ON the coreset U (does it carry the info?), this trains on everything
EXCEPT U (does removing it hurt?).  Large F = U is important / hard to forget; F~0 = redundant;
F<0 = harmful (removing helps).

For a removal fraction --ratio (|U| = ratio*N, balanced per class), and each --modes region, U is
the top / bottom / medium / random `ratio` of the data by the DSV score; we train a fresh --net
model on S\\U with a FIXED recipe (the same setting as the full model), and compare to the Full run.

Axes (like the other apps): --score_net = which model's SCORES select U; --net = which model to
train (architecture + input pipeline).  Output -> DSV/forget/<score-folder>/<net>/.

RUN (from the DSV root)
  python App3_forget/forgettability.py --dataset cifar10 --score exact --net dsv --ratio 0.1
  python App3_forget/forgettability.py --dataset cifar10 --score exact --score_net resnet_scratch --net dsv \
      --ratio 0.2 --modes rand,top,bottom --epochs 40
"""
from __future__ import annotations
import argparse, os, csv, sys
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torch.optim as optim

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))   # shared root
from data_utils import load_dataset, load_dataset_timm, get_num_classes                # noqa: E402
from dsv_models import build_model, TimmModel, _canon                                   # noqa: E402

NET_TAG = {"dsv": "dsv_model", "resnet_scratch": "resnet_scratch", "resnet_finetune": "resnet_finetune"}
SCORE_NET_SUFFIX = {"dsv": "", "resnet_scratch": "_res", "resnet_finetune": "_finetune"}


# ───────────────────────────── selection (which `budget` points form U) ─────────────────────────────
def _slice(ranked, n_k, mode, c_np):
    size = ranked.size; n_k = min(n_k, size)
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
    raise ValueError(f"unknown mode {mode!r}")


def removal_indices(c, y, budget, mode, num_classes, seed):
    """Global indices of the U set to REMOVE: `budget` points total, balanced per class, chosen by
    `mode` (rand / top / bottom / medium / quantile) over the per-class DSV-score ranking."""
    c = np.asarray(c, float).ravel(); y = np.asarray(y).ravel()
    per = budget // num_classes; rem = budget % num_classes
    out = []
    for cls in range(num_classes):
        idx = np.where(y == cls)[0]
        if idx.size == 0:
            continue
        n_k = per + (1 if cls < rem else 0)
        if mode == "rand":
            rng = np.random.RandomState(seed + cls)
            out.extend(rng.choice(idx, int(min(n_k, idx.size)), replace=False).tolist())
        else:
            ranked = idx[np.argsort(-c[idx])]                    # score descending
            out.extend(_slice(ranked, n_k, mode, c).tolist())
    return np.array(out, dtype=np.int64)


# ───────────────────────────── model + train / eval ─────────────────────────────
def make_factory(net, dataset, num_classes):
    """Fresh model matching --net (and its full-model init): dsv -> the DSV net; resnet_scratch ->
    random-init timm ResNet-18; resnet_finetune -> ImageNet-pretrained ResNet-18."""
    if net == "dsv":
        return lambda: build_model(dataset, num_classes=num_classes)
    pretrained = (net == "resnet_finetune")
    return lambda: TimmModel(arch="resnet18", num_classes=num_classes,
                             pretrained=pretrained, feature_dim=None)


def train_and_eval(factory, train_subset, test_loader, device, a, seed):
    torch.manual_seed(seed)
    model = factory().to(device)
    loader = DataLoader(train_subset, batch_size=min(a.batch_size, max(1, len(train_subset))),
                        shuffle=True, num_workers=2, drop_last=False)
    opt = optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    if a.loss == "hinge":
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "App2_coreset"))
        from train_hinge import multiclass_hinge_loss
        lossfn = lambda o, t: multiclass_hinge_loss(o, t, 1.0)
    else:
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


# ───────────────────────────── scores ─────────────────────────────
def load_scores_labels(result_path):
    d = torch.load(result_path, map_location="cpu", weights_only=False)
    c = np.abs(d["c"].detach().float().cpu().numpy()).ravel()
    y = d["labels"].long().numpy().ravel()
    return c, y


# ───────────────────────────── main ─────────────────────────────
def run(a):
    device = torch.device(a.device if a.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    dataset = _canon(a.dataset)
    num_classes = get_num_classes(dataset)

    result = a.result or os.path.join(root, "results", a.score,
                                      f"{dataset}{SCORE_NET_SUFFIX[a.score_net]}", "result.pt")
    if not os.path.exists(result):
        raise SystemExit(f"scores not found: {result}  (run solve_kkt_qp.py / solve_proxy_score.py)")
    c, y = load_scores_labels(result); N = len(y)
    budget = int(round(a.ratio * N))                       # |U| = ratio * dataset size

    is_timm = a.net in ("resnet_scratch", "resnet_finetune")
    load_tr = (lambda tr: load_dataset_timm(dataset, a.data_root, train=tr, image_size=a.image_size)) if is_timm \
        else (lambda tr: load_dataset(dataset, a.data_root, train=tr))
    train_full = load_tr(True)
    if len(train_full) != N:
        raise SystemExit(f"score/data mismatch: scores N={N} vs {dataset} train {len(train_full)}.")
    test_loader = DataLoader(load_tr(False), batch_size=1024, shuffle=False, num_workers=2)
    factory = make_factory(a.net, dataset, num_classes)

    out_dir = os.path.join(root, "forget", f"{a.score}{SCORE_NET_SUFFIX[a.score_net]}", NET_TAG[a.net])
    os.makedirs(out_dir, exist_ok=True)
    print(f"[paths] scores={result}")
    print(f"dataset={dataset} N={N} classes={num_classes}  score={a.score} score_net={a.score_net} "
          f"net={a.net} ({'TimmModel' if is_timm else type(factory()).__name__})  ratio={a.ratio} (|U|={budget})")
    print(f"[paths] out_dir={out_dir}\n")

    seeds = [a.seed + t for t in range(a.trials)]
    # Full reference: train on all of S (same recipe).
    acc_full = float(np.mean([train_and_eval(factory, Subset(train_full, list(range(N))),
                                             test_loader, device, a, s) for s in seeds]))
    print(f"acc(full S) = {acc_full:.2f}%   (removing ratio={a.ratio}, |U|={budget})")
    col_acc, col_f = "acc(S\\U)", "F=acc(S)-acc(S\\U)"
    print(f"    {'U (removed)':14}{col_acc:>10}{col_f:>20}   interpretation")

    rows = []
    for mode in a.modes:
        accs = []
        for s in seeds:
            U = removal_indices(c, y, budget, mode, num_classes, seed=s)
            keep = np.setdiff1d(np.arange(N), U)
            accs.append(train_and_eval(factory, Subset(train_full, [int(i) for i in keep]),
                                       test_loader, device, a, s))
        acc = float(np.mean(accs)); F = acc_full - acc
        tag = ("hard to forget" if F > 1.0 else "easy to forget" if abs(F) <= 1.0 else "helps to remove")
        print(f"    {mode:14}{acc:>9.2f}%{F:>+19.2f}   {tag}")
        rows.append((mode, acc, F, float(np.std(accs))))

    out_csv = os.path.join(out_dir, f"forget_{dataset}_ratio{a.ratio}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "ratio", "budget", "acc_full", "acc_kept", "forgettability_F", "acc_kept_std"])
        for mode, acc, F, sd in rows:
            w.writerow([mode, a.ratio, budget, f"{acc_full:.2f}", f"{acc:.2f}", f"{F:+.2f}", f"{sd:.2f}"])
    print(f"\nsaved {out_csv}")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(6.5, 4.2))
    colors = {"rand": "gray", "top": "crimson", "bottom": "forestgreen", "medium": "darkorange",
              "quantile": "purple"}
    plt.bar([m for m, _, _, _ in rows], [F for _, _, F, _ in rows],
            color=[colors.get(m, "steelblue") for m, _, _, _ in rows])
    plt.axhline(0, color="k", lw=.8)
    plt.ylabel("Forgettability  F = acc(S) − acc(S\\U)  (pp)")
    plt.title(f"Forgettability of removed regions ({dataset}, ratio={a.ratio}, |U|={budget})")
    plt.grid(axis="y", alpha=.3); plt.tight_layout()
    out_png = os.path.join(out_dir, f"forget_{dataset}_ratio{a.ratio}.png")
    plt.savefig(out_png, dpi=140, bbox_inches="tight"); print(f"saved {out_png}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--score", default="exact", choices=["exact", "proxy"])
    p.add_argument("--score_net", default="dsv", choices=["dsv", "resnet_scratch", "resnet_finetune"],
                   help="which model's SCORES select U -> results/<score>/<ds>{'',_res,_finetune}/")
    p.add_argument("--net", default="dsv", choices=["dsv", "resnet_scratch", "resnet_finetune"],
                   help="which model to TRAIN on S\\U (architecture + input pipeline)")
    p.add_argument("--result", default=None, help="explicit result.pt (else implied by score/score_net/dataset)")
    p.add_argument("--ratio", type=float, default=0.1,
                   help="fraction of the dataset to remove as U (balanced per class); "
                        "e.g. --ratio 0.1 measures forgettability of the top/bottom/rand 10%.")
    p.add_argument("--modes", type=lambda s: [m.strip() for m in s.split(",")],
                   default=["rand", "top", "bottom"], help="rand,top,bottom,medium,quantile")
    p.add_argument("--data-root", dest="data_root", default="./data")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--loss", default="ce", choices=["ce", "hinge"])
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--trials", type=int, default=1, help="seeds (training + random-U); F is the mean")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    run(p.parse_args())
