"""
Pruning app -- prune the training set by a DSV score, then train NORMALLY (no curriculum) on the
pruned pool with train_hinge.train_subset (from the coreset app), and compare against the full set.

Two experiments:
  chunk : ablation.  Either a --threshold eps sweep (Full + one keep{score<=eps} pool per eps) or a
          top/middle/bottom 10% chunk removal.  Writes model + per-epoch stats to
          thres_history/<score>/<net>/ and accuracy curves to thres_plots/<score>/<net>/.
  3way  : Full vs Random vs DSV-threshold pruning at a fixed --eps (default 0 = prune all SVs).
          Writes to prune_history / prune_plots.

Each run saves {model_state, history, config, indices} as a .pt and plots the accuracy-vs-epoch curve.

RUN (from the DSV root or this app's folder)
  python run_experiments.py chunk --dataset cifar10 --score exact --net dsv --threshold 0.1,0.3,0.5 --epochs 40
  python run_experiments.py 3way  --dataset cifar10 --score exact --net dsv --epochs 40
"""
import os
import sys
import argparse
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import glob
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_here, ".."))
sys.path.insert(0, _root)                                 # shared data_utils.py / dsv_models.py
# train_hinge.py lives in the coreset app folder (name may change); find it rather than hardcode.
for _d in sorted(glob.glob(os.path.join(_root, "*"))):
    if os.path.isdir(_d) and os.path.isfile(os.path.join(_d, "train_hinge.py")):
        sys.path.insert(0, _d)
        break
else:
    raise SystemExit("train_hinge.py not found in any DSV sibling folder (the coreset app).")
from train_hinge import train_subset                      # noqa: E402
from data_utils import load_dataset                       # noqa: E402


# ───────────────────────── scores + labels ─────────────────────────
def _load_scores(scores_file, key="c"):
    if scores_file.endswith(".pt"):
        d = torch.load(scores_file, map_location="cpu")
        if isinstance(d, dict):
            if key not in d:
                raise SystemExit(f"'{key}' not in {scores_file} — run solve_cs_qp.py first for the CS score.")
            return d[key].numpy().squeeze()
        return np.asarray(d).squeeze()
    return np.load(scores_file).squeeze()


def load_scores_labels(scores_file, dataset, data_root, key="c"):
    """Scores and their aligned labels.  `key` selects 'c' (OvR exact) or 'c_cs' (Crammer-Singer).
    Labels come from the score result.pt when present; otherwise from the dataset (native order)."""
    scores = _load_scores(scores_file, key)
    if scores_file.endswith(".pt"):
        d = torch.load(scores_file, map_location="cpu")
        if isinstance(d, dict) and "labels" in d:
            y = d["labels"]
            return scores, (y.numpy() if torch.is_tensor(y) else np.asarray(y)).ravel()
    ds = load_dataset(dataset, data_root, train=True)
    return scores, np.array(ds.labels if hasattr(ds, "labels") else ds.targets)


def resolve_scores_path(dataset, scores_dir, suffix=""):
    """Locate the score file for <dataset><suffix> under scores_dir (falls back to <dataset>)."""
    ds = dataset.lower()
    variants = ([ds + suffix] if suffix and not ds.endswith(suffix) else []) + [ds]
    for d in variants:
        for p in (os.path.join(scores_dir, d, "result.pt"),
                  os.path.join(scores_dir, f"result_{d}.pt"),
                  os.path.join(scores_dir, f"c_qp_{d}.npy")):
            if os.path.exists(p):
                return p
    raise SystemExit(f"DSV scores for '{ds}{suffix}' not found under {scores_dir} "
                     f"(produce them with App1's solve_kkt_qp.py / solve_proxy_score.py).")


# ───────────────────────── index builders ─────────────────────────
def threshold_keep_indices(scores, eps, tol=1e-6):
    """KEEP points whose min-max-normalised |score| <= eps (prune the > eps boundary).  Also always
    keep effectively-zero (non-SV) points |c|<=tol, so eps=0 means "keep non-SVs / prune all SVs"
    even when the QP solver returns ~1e-11 for interior points instead of exact 0."""
    s = np.abs(scores).astype(float)
    lo, hi = float(s.min()), float(s.max())
    s_norm = (s - lo) / (hi - lo + 1e-12)
    return np.where((s_norm <= eps) | (s <= tol))[0]


def chunk_keep_indices(scores, labels, region, frac=0.10):
    """KEEP everything except the `region` `frac` chunk, per class (ranked by score descending:
    top = nearest boundary, bottom = interior)."""
    keep = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        order = idx[np.argsort(scores[idx])[::-1]]
        n = len(order); k = int(n * frac)
        if region == "top":
            sel = order[k:]
        elif region == "bottom":
            sel = order[:-k] if k > 0 else order
        elif region == "middle":
            ms, me = int(n * 0.45), int(n * 0.55)
            sel = np.concatenate([order[:ms], order[me:]])
        else:
            raise ValueError(region)
        keep.extend(sel.tolist())
    return np.array(keep)


def random_match_indices(N, size, seed=0):
    """A uniform random subset of EXACTLY `size` indices out of N -- the size-matched baseline for
    the global DSV threshold pool (which is not class-balanced, so we match it with a global random
    subset rather than a per-class budget that would truncate)."""
    rng = np.random.RandomState(seed)
    return rng.choice(N, min(size, N), replace=False)


def top_prune_keep_indices(scores, ratio):
    """KEEP the (1-ratio) fraction with the LOWEST |score| -- i.e. drop the top `ratio` by score
    (the highest-score boundary / support-vector points), globally."""
    s = np.abs(scores).astype(float)
    n_drop = int(round(ratio * len(s)))
    order = np.argsort(s)                     # ascending: low score (interior) first
    return order[: len(s) - n_drop]           # keep the low-score (1-ratio); drop the top n_drop


# ───────────────────────── train + save + plot ─────────────────────────
def train_and_save(args, indices, name):
    """Train the DSV net on `indices` via train_hinge, save {model_state, history, config,
    indices} to <history_dir>/<name>.pt, and return the history."""
    print(f"[train] {name}: n={len(indices)}  epochs={args.epochs}")
    model, history = train_subset(
        args.dataset, train_indices=indices, net=args.net, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, loss=args.loss, data_root=args.data_root, seed=args.seed, verbose=True)
    out = os.path.join(args.history_dir, f"{name}.pt")
    torch.save({"model_state": model.state_dict(), "history": history,
                "indices": np.asarray(indices, dtype=np.int64),
                "config": {"dataset": args.dataset, "net": args.net, "score_net": args.score_net,
                           "score": args.score, "epochs": args.epochs, "loss": args.loss,
                           "n": int(len(indices))}}, out)
    print(f"        saved {out}  (best test acc {max(e['test_acc'] for e in history):.4f})")
    return history


def plot_curves(curves, title, out_filename):
    """curves: list of (label, history, color, linestyle).  Plots test accuracy (%) vs epoch."""
    plt.figure(figsize=(11, 7))
    plt.title(title, fontsize=14)
    plt.xlabel("Epoch", fontsize=12); plt.ylabel("Test Accuracy (%)", fontsize=12)
    for label, history, color, ls in curves:
        if not history:
            continue
        xs = [e["epoch"] for e in history]; ys = [100.0 * e["test_acc"] for e in history]
        plt.plot(xs, ys, label=label, color=color, linestyle=ls, linewidth=2.5)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=11); plt.tight_layout()
    plt.savefig(out_filename, dpi=200)
    print(f"[plot] saved {out_filename}")


# ───────────────────────── main ─────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=["2way", "3way", "chunk"],
                   help="2way = Random-prune vs DSV top-%%-prune (both drop --prune_ratio, size-matched); "
                        "3way = Full vs Random vs DSV-threshold pruning (fixed --eps); "
                        "chunk = the top/mid/bottom or --threshold eps ablation.")
    p.add_argument("--dataset", default="cifar10")
    p.add_argument("--data_root", default=os.path.join(_root, "data"),
                   help="shared DSV/data root (downloaded once)")
    p.add_argument("--score", default="exact", choices=["exact", "proxy", "exact_cs"],
                   help="exact_cs = Crammer-Singer score (key 'c_cs' in the exact folder); outputs get a _cs suffix")
    p.add_argument("--scores_dir", default=None, help="default ../results/<score>")
    p.add_argument("--scores_file", default=None, help="explicit score .pt/.npy (else auto-resolved)")
    p.add_argument("--history_dir", default=None)
    p.add_argument("--plots_dir", default=None)
    p.add_argument("--score_net", default="dsv", type=str.lower,
                   choices=["dsv", "resnet_scratch", "resnet_finetune"],
                   help="which model computed the SCORES to prune by: dsv -> results/<score>/<ds>, "
                        "resnet_scratch -> <ds>_res, resnet_finetune -> <ds>_finetune")
    p.add_argument("--net", default="dsv", type=str.lower,
                   choices=["dsv", "resnet_scratch", "resnet_finetune"],
                   help="which model to TRAIN on the pruned pool: dsv (from-scratch DSV net), "
                        "resnet_scratch (raw timm ResNet), resnet_finetune (pretrained timm ResNet). "
                        "Independent of --score_net -> many score x train combinations.")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--loss", default="ce", choices=["ce", "hinge", "ce_ls", "focal"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prune_ratio", type=float, default=0.10,
                   help="2way: fraction dropped (top-by-score for DSV, uniform for random). "
                        "chunk (top/mid/bottom): fraction removed per region.")
    p.add_argument("--threshold", type=lambda s: [float(x) for x in s.split(",")], default=None,
                   help="comma list of eps in [0,1] for the chunk sweep (keep score<=eps).")
    p.add_argument("--eps", type=float, default=0.0,
                   help="3way DSV-prune threshold: keep points with normalised score<=eps (default 0.0 = "
                        "keep non-SVs |c|<=tol / prune ALL support vectors, via the tolerance).")
    args = p.parse_args()

    # exact_cs = Crammer-Singer score: same folder as exact, read key 'c_cs', tag outputs '_cs'.
    score_root = "exact" if args.score == "exact_cs" else args.score
    score_key = "c_cs" if args.score == "exact_cs" else "c"
    args.cs_tag = "_cs" if args.score == "exact_cs" else ""
    if args.scores_dir is None:
        args.scores_dir = os.path.join(_root, "results", score_root)
    # --score_net -> which score source (results/<score>/<ds><suffix>) AND the score-folder name
    #   (exact / exact_res / exact_finetune ...).  --net -> which model to train (its own subfolder).
    SCORE_SUFFIX = {"dsv": "", "resnet_scratch": "_res", "resnet_finetune": "_finetune"}
    NET_TAG = {"dsv": "dsv_model", "resnet_scratch": "resnet_scratch", "resnet_finetune": "resnet_finetune"}
    score_suffix = SCORE_SUFFIX[args.score_net]
    score_folder = f"{score_root}{score_suffix}"          # exact, exact_res, exact_finetune, proxy, ...
    net_tag = NET_TAG[args.net]                            # training-net subfolder
    hist_base, plot_base = (("prune_history", "prune_plots") if args.experiment in ("2way", "3way")
                            else ("thres_history", "thres_plots"))
    if args.history_dir is None:
        args.history_dir = os.path.join(_root, hist_base, score_folder, net_tag)
    if args.plots_dir is None:
        args.plots_dir = os.path.join(_root, plot_base, score_folder, net_tag)
    os.makedirs(args.history_dir, exist_ok=True); os.makedirs(args.plots_dir, exist_ok=True)

    scores_file = args.scores_file or resolve_scores_path(args.dataset, args.scores_dir, score_suffix)
    scores, labels = load_scores_labels(scores_file, args.dataset, args.data_root, key=score_key)
    N = len(labels); full_idx = np.arange(N)
    print(f"[paths] scores_file={scores_file}  (score_net={args.score_net})")
    print(f"[paths] history_dir={args.history_dir}\n        plots_dir={args.plots_dir}  train_net={args.net}")
    print(f"[data]  N={N}  classes={len(np.unique(labels))}")

    if args.experiment == "2way":
        ratio = args.prune_ratio                          # fraction to DROP
        dsv_idx = top_prune_keep_indices(scores, ratio)   # drop the top `ratio` by score
        rnd_idx = random_match_indices(N, len(dsv_idx), seed=args.seed)   # drop a random `ratio`
        print(f"[2way] drop top {ratio:.0%} by score -> keep {len(dsv_idx)}/{N}; random drops the same count")
        curves = [
            (f"Random prune {ratio:.0%}", train_and_save(args, rnd_idx, f"{args.dataset}_2way_random{args.cs_tag}"), "gray", "-"),
            (f"DSV top-prune {ratio:.0%}", train_and_save(args, dsv_idx, f"{args.dataset}_2way_top{args.cs_tag}"), "crimson", "-"),
        ]
        plot_curves(curves, f"Random vs DSV top-prune ({args.dataset}, drop {ratio:.0%})",
                    os.path.join(args.plots_dir, f"comparison_{args.dataset}_2way{args.cs_tag}.png"))

    elif args.experiment == "3way":
        eps = args.eps                                    # fixed DSV-prune threshold (default 0.5)
        dsv_idx = threshold_keep_indices(scores, eps)
        rnd_idx = random_match_indices(N, len(dsv_idx), seed=args.seed)   # exact size match to DSV
        print(f"[3way] eps={eps}: DSV keep(score<={eps}) -> {len(dsv_idx)}/{N}; random matched {len(rnd_idx)}")

        curves = [
            ("Full", train_and_save(args, full_idx, f"{args.dataset}_3way_full{args.cs_tag}"), "blue", "--"),
            ("Random (size-matched)", train_and_save(args, rnd_idx, f"{args.dataset}_3way_random{args.cs_tag}"), "gray", "-"),
            (f"DSV prune (keep<= {eps})", train_and_save(args, dsv_idx, f"{args.dataset}_3way_dsv{args.cs_tag}"), "crimson", "-"),
        ]
        plot_curves(curves, f"Full vs Random vs DSV-prune ({args.dataset}, eps={eps})",
                    os.path.join(args.plots_dir, f"comparison_{args.dataset}_3way{args.cs_tag}.png"))

    else:  # chunk
        if args.threshold is not None:
            import matplotlib.cm as cm
            curves = [("Full", train_and_save(args, full_idx, f"{args.dataset}_chunk_full{args.cs_tag}"), "blue", "--")]
            cols = cm.viridis(np.linspace(0, 0.9, len(args.threshold)))
            for eps, col in zip(args.threshold, cols):
                keep = threshold_keep_indices(scores, eps)
                print(f"[threshold] keep(score<={eps}) -> {len(keep)}/{N}")
                h = train_and_save(args, keep, f"{args.dataset}_chunk_thr{eps}{args.cs_tag}")
                curves.append((f"keep score<={eps}", h, col, "-"))
            plot_curves(curves, f"DSV Threshold Ablation ({args.dataset})",
                        os.path.join(args.plots_dir, f"comparison_{args.dataset}_threshold{args.cs_tag}.png"))
        else:
            specs = [("Full", full_idx, "full", "blue", "--"),
                     ("Pruned Top 10%", chunk_keep_indices(scores, labels, "top"), "top", "crimson", "-"),
                     ("Pruned Mid 10%", chunk_keep_indices(scores, labels, "middle"), "mid", "darkorange", "-"),
                     ("Pruned Bot 10%", chunk_keep_indices(scores, labels, "bottom"), "bot", "forestgreen", "-")]
            curves = []
            for label, idx, tag, color, ls in specs:
                h = train_and_save(args, idx, f"{args.dataset}_chunk_{tag}{args.cs_tag}")
                curves.append((label, h, color, ls))
            plot_curves(curves, f"DSV Chunk Ablation ({args.dataset})",
                        os.path.join(args.plots_dir, f"comparison_{args.dataset}_chunk{args.cs_tag}.png"))


if __name__ == "__main__":
    main()
