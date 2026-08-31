"""
Graded PROXY boundary score -- for CORESET selection.

Why a second score.  The exact QP dual c_i (solve_kkt_qp.py) is sparse: ~99% of points are
exactly 0 (non-support-vectors).  That crisp support-vector structure is ideal for PRUNING and
unlearning, but it is degenerate for spread-based coreset selection -- quantile / medium over a
rank axis that is 99% tied at zero just picks arbitrary interior points.  This script computes a
GRADED proxy that ranks EVERY point continuously by margin proximity (the smooth score the earlier
coreset experiments used), so quantile / medium selection spreads meaningfully boundary->interior.

Score (an exact port of searcher.proxy_coreset_scores, run_search.py's one-pass coreset proxy):
    c_i = exp( -max(0, m_min)^2 / sigma^2 )  +  1e-3 * sigmoid(-m_min/sigma)
with the margin m_min in one of two modes (run_search's --multiclass; auto picks by #classes):
    ww  (default K>2): m_min = f_{y_i} - max_{k!=y_i} f_k - 1     (Weston-Watkins pair margin)
    ovr (default K=2): m_min = min_k ( y_pm1[i,k] * f_k - 1 )     (min one-vs-rest hinge slack)
High near the boundary, ~0 in the interior; the 1e-3 sigmoid bonus keeps saturated (m_min<=0)
points rankable, so the score stays graded even on CE-trained checkpoints.

Outputs (into --out-dir, default results/proxy/<dataset>): result.pt (keys x / labels / c, a
drop-in for eval_coreset.py), c_proxy.npy, c_proxy_hist.png.

RUN (from the DSV root)
  python App2_coreset/solve_proxy_score.py --dataset mnist  --ckpt checkpoints/mnist_ce.pt
  python App2_coreset/solve_proxy_score.py --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt
  # or reuse an existing result.pt's images/labels (+ the checkpoint named in its config):
  python App2_coreset/solve_proxy_score.py --result results/exact/mnist/result.pt
"""
from __future__ import annotations
import argparse, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

import sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval_ckpt import _load_model, _canon
from data_utils import load_dataset, load_dataset_timm   # shared DSV/data_utils.py (root, on sys.path above)


@torch.no_grad()
def _logits_labels(a):
    """Return (logits, labels, x_or_None, dataset, res_or_None) via the direct or --result path."""
    dev = torch.device(a.device if a.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    if a.result:
        res = torch.load(a.result, map_location="cpu", weights_only=False)
        cfg = res.get("config", {}) if isinstance(res.get("config", {}), dict) else {}
        dataset = _canon(a.dataset or cfg.get("dataset"))
        ckpt = a.ckpt or cfg.get("ckpt")
        if not ckpt:
            raise SystemExit("--result has no ckpt in its config; pass --ckpt explicitly.")
        model, _ = _load_model(ckpt, dataset, dev)
        X = res["x"].float(); y = res["labels"].long().cpu().numpy().ravel()
        logits = np.concatenate([model(X[i:i+a.phi_batch].to(dev)).cpu().numpy()
                                 for i in range(0, len(X), a.phi_batch)], 0)
        return logits, y, (X if a.store_x else None), dataset, res
    # direct: dataset + ckpt
    dataset = _canon(a.dataset)
    model, margs = _load_model(a.ckpt, dataset, dev)
    # timm checkpoints (<dataset>_res.pt via --scratch_timm/--pretrained) need the ImageNet eval
    # transform (resize to image_size + ImageNet norm), not the native-resolution one.
    if margs.get("scratch_timm") or margs.get("pretrained") or margs.get("pretrained_timm"):
        ds = load_dataset_timm(dataset, a.data_root, train=True,
                               image_size=margs.get("image_size", 224))
    else:
        ds = load_dataset(dataset, a.data_root, train=True)
    print(f"extracting logits for the full {dataset} training set ({len(ds)}) with {a.ckpt} ...")
    xs, ys, lg = [], [], []
    for xb, yb in DataLoader(ds, batch_size=a.phi_batch, shuffle=False, num_workers=2):
        lg.append(model(xb.to(dev)).cpu().numpy()); ys.append(yb.numpy())
        if a.store_x:
            xs.append(xb.cpu())
    x = torch.cat(xs, 0) if a.store_x else None
    return np.concatenate(lg, 0), np.concatenate(ys, 0).ravel(), x, dataset, None


def proxy_score(logits, y, sigma, multiclass="auto"):
    """Exact numpy port of searcher.proxy_coreset_scores:
        score_i = exp(-max(0, m_min)^2 / (sigma^2+1e-8))  +  1e-3 * sigmoid(-m_min/sigma)
    with the margin m_min in one of two modes (matching run_search's --multiclass):
        ww  (default for K>2): m_min = f_{y_i} - max_{k!=y_i} f_k - 1     (Weston-Watkins pair margin)
        ovr (default for K=2): m_min = min_k ( y_pm1[i,k] * f_k - 1 )     (min one-vs-rest hinge slack)
    The exp term is high near the boundary and ~0 in the interior; the 1e-3 sigmoid bonus breaks
    ties so even saturated (m_min<=0) points stay rankable."""
    logits = np.asarray(logits, dtype=np.float64); y = np.asarray(y).astype(int)
    n, K = logits.shape
    if multiclass == "auto":
        multiclass = "ww" if K > 2 else "ovr"
    if multiclass == "ww":
        idx = np.arange(n)
        f_y = logits[idx, y]
        masked = logits.copy(); masked[idx, y] = -np.inf
        m_min = f_y - masked.max(axis=1) - 1.0
    elif multiclass == "ovr":
        pm1 = -np.ones((n, K)); pm1[np.arange(n), y] = 1.0
        m_min = (pm1 * logits - 1.0).min(axis=1)
    else:
        raise ValueError(f"multiclass must be auto/ovr/ww, got {multiclass!r}")
    score = np.exp(-np.maximum(m_min, 0.0) ** 2 / (sigma ** 2 + 1e-8))
    bonus = 1e-3 / (1.0 + np.exp(m_min / (sigma + 1e-8)))     # 1e-3 * sigmoid(-m_min/sigma)
    return score + bonus


def run(a):
    logits, y, x, dataset, res = _logits_labels(a)
    c = proxy_score(logits, y, a.sigma, a.multiclass)
    print(f"proxy c: n={len(c)}  min={c.min():.3g} max={c.max():.3g} mean={c.mean():.3g}  "
          f"zeros(<=1e-6)={(c<=1e-6).mean():.3f}  distinct={len(np.unique(np.round(c,6)))}")

    # folder keyed off the checkpoint (so <dataset>_res.pt -> results/proxy/<dataset>_res/,
    # <dataset>_ce.pt -> results/proxy/<dataset>/); falls back to the dataset name.
    ckpt = a.ckpt or (res.get("config", {}).get("ckpt") if isinstance(res, dict) else None)
    if ckpt:
        stem = os.path.splitext(os.path.basename(ckpt))[0]
        tag = stem[:-3] if stem.endswith("_ce") else stem
    else:
        tag = dataset
    out_dir = a.out_dir or os.path.join("results", "proxy", tag)
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, a.out), c); print(f"saved {os.path.join(out_dir, a.out)}")

    plt.figure(figsize=(6, 4.2))
    plt.hist(c, bins=60, color="#3b6fb6", alpha=.85, log=True)
    plt.xlabel("proxy $c_i$"); plt.ylabel("count (log)")
    plt.title(f"graded proxy score  ({dataset}, $\\sigma$={a.sigma})")
    plt.tight_layout(); figp = os.path.join(out_dir, a.out.replace(".npy", "_hist.png"))
    plt.savefig(figp, dpi=140, bbox_inches="tight"); print(f"saved {figp}")

    # result.pt in the same format as the exact score (drop-in for eval_coreset.py)
    ckpt = res if res is not None else {}
    ckpt["labels"] = torch.from_numpy(y.astype(np.int64))
    ckpt["c"] = torch.from_numpy(c.astype(np.float32))
    if x is not None:
        ckpt["x"] = x
    elif "x" not in ckpt:
        print("  [note] no images stored (use --dataset/--ckpt without --no-store-x for a full result.pt).")
    cfg = ckpt.get("config", {}) if isinstance(ckpt.get("config", {}), dict) else {}
    cfg.update({"dataset": dataset, "c_source": "proxy_margin", "sigma": a.sigma})
    ckpt["config"] = cfg
    ckpt.pop("sel_mask", None); ckpt.pop("kkt", None)
    out_pt = os.path.join(out_dir, "result.pt")
    torch.save(ckpt, out_pt)
    print(f"saved {out_pt}  (c = graded proxy; use for coreset selection in eval_coreset.py)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=None)
    p.add_argument("--ckpt", default=None, help="checkpoint providing the read-out logits (margin)")
    p.add_argument("--result", default=None, help="reuse an existing result.pt's x/labels (+ its ckpt)")
    p.add_argument("--data-root", dest="data_root", default="./data")
    p.add_argument("--sigma", type=float, default=1.0, help="bandwidth of the hinge-proximity score")
    p.add_argument("--multiclass", default="auto", choices=["auto", "ovr", "ww"],
                   help="margin form (matches run_search): auto = ww if K>2 else ovr")
    p.add_argument("--phi-batch", dest="phi_batch", type=int, default=512)
    p.add_argument("--no-store-x", dest="store_x", action="store_false")
    p.set_defaults(store_x=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", dest="out_dir", default=None,
                   help="output folder (default: results/proxy/<dataset>)")
    p.add_argument("--out", default="c_proxy.npy")
    a = p.parse_args()
    if not (a.result or (a.dataset and a.ckpt)):
        p.error("provide --dataset D --ckpt CKPT, or --result result.pt")
    run(a)
