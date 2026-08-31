"""
Solve the KKT dual coefficients c_i with an EXACT quadratic-programming solver (instead of the
gradient KKT-residual fit).  Works for any number of classes and EVERY dataset in the project
(mnist, fashionmnist, cifar10, cifar100, svhn, tinyimagenet, imagenet).

Why a model is needed (not just the dataset)
--------------------------------------------
The exact score is the dual of the trained network's IMPLICIT SVM, solved on the features
phi(x) -- the penultimate representation -- NOT on the raw pixels.  So the inputs are always
(dataset images + a trained checkpoint to compute phi).  A raw-pixel SVM would be a different,
non-boundary score.  A result.pt is NOT required: it was only a container bundling x/labels/phi.

Three input modes (pick one)
----------------------------
  * --dataset D --ckpt CKPT   : DIRECT.  Load dataset D, extract phi with the checkpoint (the
        architecture is auto-dispatched by eval_ckpt), solve, and save.  No result.pt needed.
        Simplest for mnist / fashionmnist / cifar10 / cifar100 / svhn / tinyimagenet.
  * --features F.npy --labels Y.npy : bring your own phi.  Dataset-agnostic; recommended for
        imagenet-scale pools (extract phi once with your own loader, then solve here).
  * --result result.pt        : phi from phi_cache.npz beside it, else extracted from the
        checkpoint named in the result.pt config.

For each class (one-vs-rest) we solve the primal soft-margin linear SVM on the frozen features
phi and read the Lagrange multiplier of the margin constraint (= the dual coefficient
alpha_i in [0, C]).  Per-point score: c_i = sum_k alpha_i^{(k)}.

CIFAR-100 notes
---------------
K=100 means 100 QP solves, and each one-vs-rest problem is imbalanced (~500 positives vs
~49,500 negatives).  Two knobs make this tractable and correct:
  --neg-subsample M : cap the negatives per class to M (default 4000).  Far negatives are
        non-support-vectors (alpha=0), so keeping all positives + a sample of negatives is
        near-exact AND shrinks each QP from ~50k to ~M+500 variables -> minutes, not hours.
        Set 0 to use all negatives (exact but slow).
  --balanced        : up-weight the rare positive class in the slack penalty so the SVM does
        not ignore it (recommended when classes are small, e.g. CIFAR-100).

Inputs (either):
  --features F.npy --labels Y.npy   : frozen phi and integer labels (most flexible; use this
                                      for CIFAR-100 -- extract phi however you like).
  --result result.pt                : DSV pipeline output; reads labels + (for comparison) the
                                      gradient c_i, and phi from phi_cache.npz beside it.

Outputs (into --out-dir; default results/<dataset>/ so a sweep won't overwrite itself)
-------------------------------------------------------------------------------------
  result.pt   : the exact scores stored in the SAME format as the previous (gradient) scores
                -- keys x / c / labels / config, with c := the exact QP c_i.  The scores ARE
                inside result.pt (as `c`); c_qp.npy below is just a redundant raw copy.  Drop-in
                consumed directly by eval_coreset.py (selection + train + test).
  c_qp.npy    : the raw score vector, aligned to the pool order (== result.pt["c"]).
  c_qp_hist.png : histogram of the scores.
  phi_cache.npz : copied beside result.pt (only for the --result path) so phi isn't re-extracted.

RUN (from the DSV root, so the shared checkpoints/ and data/ resolve)
  # DIRECT from the dataset -- no result.pt needed; writes results/exact/result.pt (+ c_qp.npy):
  python App2_coreset/solve_kkt_qp.py --dataset mnist --ckpt checkpoints/mnist_ce.pt --solver OSQP
  python App2_coreset/solve_kkt_qp.py --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt \
                         --solver OSQP --out-dir scores/cifar10_exact
  # From your own features (imagenet-scale):
  python App2_coreset/solve_kkt_qp.py --features imagenet_phi.npy --labels imagenet_y.npy \
                         --balanced --solver OSQP --out-dir scores/imagenet_exact
  # From an existing result.pt (as before):
  python App2_coreset/solve_kkt_qp.py --result scores/mnist_result/result.pt --solver OSQP
"""
from __future__ import annotations
import argparse, os, sys, time, numpy as np
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # shared DSV root (data_utils, dsv_models)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler


def load_pool(a):
    """Return standardised phi, integer labels y, the gradient proxy c_i (optional), and the
    source result.pt dict `res` (None on the --features path).  `res` is cloned when we write
    the exact scores back out as a result.pt (same format as the input).

    Three input modes:
      --features F.npy --labels Y.npy : bring-your-own phi (dataset-agnostic).
      --dataset D --ckpt CKPT         : DIRECT -- load dataset D, extract phi with the
                                        checkpoint, no result.pt needed.
      --result result.pt              : phi from phi_cache.npz beside it (or extracted).
    """
    res = None
    if a.features and a.labels:
        phi = np.load(a.features).astype(np.float64)
        y = np.load(a.labels).ravel().astype(int)
        c_grad = np.abs(np.load(a.scores)).ravel() if a.scores else None
    elif not a.result and a.dataset and a.ckpt:
        # ---- DIRECT: dataset + checkpoint -> phi (no result.pt required) ----
        import torch
        from eval_ckpt import _load_model
        from data_utils import load_dataset, load_dataset_timm
        from torch.utils.data import DataLoader
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model, margs = _load_model(a.ckpt, a.dataset, dev)
        # timm checkpoints (<dataset>_res.pt via --scratch_timm/--pretrained) need the ImageNet
        # eval transform (resize to image_size + ImageNet norm), not the native-resolution one.
        if margs.get("scratch_timm") or margs.get("pretrained") or margs.get("pretrained_timm"):
            ds = load_dataset_timm(a.dataset, a.data_root, train=True,
                                   image_size=margs.get("image_size", 224))
        else:
            ds = load_dataset(a.dataset, a.data_root, train=True)
        print(f"extracting phi(x) for the full {a.dataset} training set "
              f"({len(ds)} samples) with {a.ckpt} ...")
        xs, ys, phis = [], [], []
        with torch.no_grad():
            for xb, yb in DataLoader(ds, batch_size=a.phi_batch, shuffle=False, num_workers=2):
                phis.append(model.phi(xb.to(dev)).cpu().numpy().astype(np.float64))
                ys.append(yb.numpy())
                if a.store_x:
                    xs.append(xb.cpu())
        phi = np.concatenate(phis, 0)
        y = np.concatenate(ys, 0).ravel().astype(int)
        c_grad = None
        res = {"labels": torch.from_numpy(y.astype(np.int64)),
               "config": {"dataset": a.dataset, "ckpt": a.ckpt, "data_root": a.data_root}}
        if a.store_x:                              # keep images so the result.pt is reusable
            res["x"] = torch.cat(xs, 0)
        else:
            print("  [--no-store-x] result.pt will hold c + labels only (no images x).")
    else:
        import torch
        res = torch.load(a.result, map_location="cpu", weights_only=False)
        y = res["labels"].long().detach().cpu().numpy().ravel()
        c_grad = np.abs(res["c"].detach().float().cpu().numpy()).ravel()
        cache = os.path.join(os.path.dirname(a.result), "phi_cache.npz")
        if os.path.exists(cache):
            phi = np.load(cache)["phi"].astype(np.float64)
        else:                                       # extract phi from the checkpoint once
            from eval_ckpt import _load_model
            cfg = res.get("config", {})
            ckpt = a.ckpt or cfg.get("ckpt"); dataset = a.dataset or cfg.get("dataset")
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            model, _ = _load_model(ckpt, dataset, dev)   # dispatches to the right architecture
            X = res["x"].float().detach()
            bs = a.phi_batch
            with torch.no_grad():
                phi = np.concatenate([model.phi(X[i:i + bs].to(dev)).cpu().numpy()
                                      for i in range(0, len(X), bs)], 0).astype(np.float64)
            np.savez(cache, phi=phi.astype(np.float32)); print(f"cached phi -> {cache}")
    phi = StandardScaler().fit_transform(phi)
    return phi, y, c_grad, res


def _solve_qp(cp, sol, phi, yb, wslack, solver, eps, max_iter):
    d = phi.shape[1]
    w = cp.Variable(d); b = cp.Variable(); xi = cp.Variable(len(yb), nonneg=True)
    con = [cp.multiply(yb, phi @ w + b) >= 1 - xi]
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(w) + cp.sum(cp.multiply(wslack, xi))), con)
    kw = dict(eps_abs=eps, eps_rel=eps, max_iter=max_iter, verbose=False) if solver == "OSQP" else {}
    prob.solve(solver=sol, **kw)
    alpha = np.clip(np.asarray(con[0].dual_value).ravel(), 0, None)
    return alpha, np.asarray(w.value).ravel(), float(b.value), prob.status


def svm_dual_ovr(phi, y, C, solver, eps, max_iter, init_neg=3000, add_per=3000,
                 rounds=10, balanced=False, seed=0, tol=1e-3):
    """One-vs-rest exact SVM duals via a primal QP per class; returns c_i = sum_k alpha_i^k.
    Uses ACTIVE-SET / working-set negative selection: solve on all positives + a candidate
    set of negatives, then add any negatives that violate the margin (would be support
    vectors) and re-solve, until none violate.  Excluded negatives provably have alpha=0, so
    this converges to the EXACT full-data solution while each QP stays small -- essential when
    K and N are large (CIFAR-100).  Set init_neg=0 & rounds=1 for a plain full solve."""
    import cvxpy as cp
    n, d = phi.shape
    classes = np.unique(y); K = len(classes)
    c = np.zeros(n); sol = getattr(cp, solver, None); rng = np.random.RandomState(seed)
    full = (init_neg == 0)
    for ci, k in enumerate(classes):
        pos = np.where(y == k)[0]; neg = np.where(y != k)[0]
        t0 = time.time()
        work = neg.copy() if full or len(neg) <= init_neg else rng.choice(neg, init_neg, replace=False)
        work = set(work.tolist())
        for r in range(rounds):
            idx = np.concatenate([pos, np.fromiter(work, int, len(work))])
            yb = np.where(y[idx] == k, 1.0, -1.0)
            if balanced:
                npos = len(pos); nneg = len(idx) - npos
                wslack = np.where(yb > 0, C * len(idx) / (2.0 * npos), C * len(idx) / (2.0 * max(nneg, 1)))
            else:
                wslack = np.full(len(idx), C)
            alpha, wv, bv, status = _solve_qp(cp, sol, phi[idx], yb, wslack, solver, eps, max_iter)
            if full:
                break
            rest = neg[np.isin(neg, np.fromiter(work, int, len(work)), invert=True)]  # negatives not in working set
            if len(rest) == 0:
                break
            score = phi[rest] @ wv + bv                     # negatives want score <= -1
            viol = rest[score > -1 + tol]                   # these would be support vectors
            if len(viol) == 0:
                break
            add = viol[np.argsort(-(phi[viol] @ wv + bv))[:add_per]]
            work.update(add.tolist())
        # scatter alpha back (indices from the last solve)
        c[idx] += alpha
        if K <= 12 or ci % max(1, K // 20) == 0 or ci == K - 1:
            print(f"  class {ci+1}/{K}: {status}  rounds={r+1}  |work|={len(work)}  "
                  f"SV={(alpha>1e-4).sum()}  ({time.time()-t0:.1f}s)")
    return c


def _dataset_tag(a, res):
    """Output-folder name.  Keyed off the CHECKPOINT so different backbones write to different
    folders: <dataset>_res.pt -> '<dataset>_res', <dataset>_ce.pt -> '<dataset>' (default _ce
    dropped), <dataset>_hinge.pt -> '<dataset>_hinge'.  Falls back to --dataset / config / file."""
    cfg = res.get("config", {}) if isinstance(res, dict) else {}
    ckpt = a.ckpt or cfg.get("ckpt")
    if ckpt:
        stem = os.path.splitext(os.path.basename(ckpt))[0]
        return stem[:-3] if stem.endswith("_ce") else stem
    if a.dataset:
        return str(a.dataset)
    if cfg.get("dataset"):
        return str(cfg["dataset"])
    for pth in (a.result, a.features):
        if pth:
            return os.path.splitext(os.path.basename(pth))[0]
    return "exact"


def save_result_pt(a, res, c_qp, out_dir):
    """Write the exact QP scores back out as a result.pt in the SAME format as the input
    (keys x / c / labels / config ...), with `c` replaced by the exact scores -- so eval_coreset.py
    consumes it exactly like the previous (gradient) scores.  Also copies the phi_cache so the
    folder is self-contained.  Returns the result.pt path, or None if it could not be written."""
    import torch, shutil
    out_pt = os.path.join(out_dir, "result.pt")
    if res is not None:                              # clone the source result.pt, swap in c
        n_src = int(res["labels"].numel())
        if len(c_qp) != n_src:
            print(f"  [skip result.pt] exact scores ({len(c_qp)}) != source pool ({n_src}); "
                  f"pool was subsampled -- result.pt needs the full aligned pool.")
            return None
        res["c"] = torch.from_numpy(c_qp.astype(np.float32))
        res.pop("sel_mask", None); res.pop("kkt", None)   # stale under the new scores
        cfg = res.get("config", {})
        if isinstance(cfg, dict):
            cfg["c_source"] = "exact_qp_solve_kkt_qp"; res["config"] = cfg
        torch.save(res, out_pt)
        # keep the feature cache beside the new result.pt (so phi need not be re-extracted).
        # Only applies when the input was a result.pt with a cache beside it; the DIRECT
        # (--dataset/--ckpt) path has no source cache, and downstream re-extracts from x.
        src_cache = os.path.join(os.path.dirname(a.result), "phi_cache.npz") if a.result else ""
        dst_cache = os.path.join(out_dir, "phi_cache.npz")
        if src_cache and os.path.exists(src_cache) and not os.path.exists(dst_cache):
            try:
                shutil.copy2(src_cache, dst_cache); print(f"copied phi_cache -> {dst_cache}")
            except OSError as e:
                print(f"  (could not copy phi_cache: {e})")
    else:                                            # --features path: no source images/pool
        torch.save({"c": torch.from_numpy(c_qp.astype(np.float32)),
                    "labels": torch.from_numpy(np.asarray(a._y).astype(np.int64)),
                    "config": {"c_source": "exact_qp_solve_kkt_qp",
                               "features": a.features, "labels_file": a.labels}}, out_pt)
        print("  [note] --features path: result.pt holds c + labels only (no images x).")
    return out_pt


def run(a):
    import cvxpy as cp
    phi, y, c_grad, res = load_pool(a)
    a._y = y                                         # stash for the --features result.pt path
    n = len(phi)
    did_subsample = bool(a.pool and a.pool < n)
    if did_subsample:
        idx = np.random.RandomState(0).choice(n, a.pool, replace=False)
        phi, y = phi[idx], y[idx]; c_grad = c_grad[idx] if c_grad is not None else None; n = len(phi)
        print(f"subsampled pool -> {n}")

    solver = a.solver
    if solver == "auto":
        inst = cp.installed_solvers()
        solver = "GUROBI" if "GUROBI" in inst else ("OSQP" if "OSQP" in inst else "ECOS")
    K = len(np.unique(y))
    print(f"n={n}  d={phi.shape[1]}  classes={K}  C={a.C}  solver={solver}  "
          f"init_neg={a.init_neg}  add_per={a.add_per}  rounds={a.rounds}  balanced={a.balanced}")

    t0 = time.time()
    c_qp = svm_dual_ovr(phi, y, a.C, solver, a.eps, a.max_iter,
                        init_neg=a.init_neg, add_per=a.add_per, rounds=a.rounds, balanced=a.balanced)
    print(f"total {(time.time()-t0)/60:.1f} min")

    print(f"\nc_qp: min={c_qp.min():.4g} max={c_qp.max():.4g} mean={c_qp.mean():.4g}  "
          f"SV(c>1e-4)={(c_qp>1e-4).sum()} ({100*(c_qp>1e-4).mean():.1f}%)")
    if c_grad is not None:
        print(f"Spearman(c_qp, gradient c_i) = {spearmanr(c_qp, c_grad).correlation:+.3f}")

    # ---- outputs go into a per-dataset folder so a sweep doesn't overwrite itself ----
    if a.out_dir is None:                            # auto: results/exact/<dataset>
        a.out_dir = os.path.join("results", "exact", _dataset_tag(a, res))
        print(f"[out-dir] {a.out_dir}  (auto, per-dataset; pass --out-dir to override)")
    out_dir = a.out_dir
    os.makedirs(out_dir, exist_ok=True)

    npy_path = os.path.join(out_dir, a.out)          # raw scores as .npy (aligned to the pool)
    np.save(npy_path, c_qp); print(f"saved {npy_path}")

    plt.figure(figsize=(6, 4.2))
    plt.hist(c_qp, bins=60, color="#2e8b57", alpha=.8, log=True)
    plt.xlabel("$c_i$"); plt.ylabel("count (log)")
    plt.title(f"exact QP dual $c_i$  (K={K}, solver={solver})")
    plt.tight_layout(); figp = os.path.join(out_dir, a.out.replace(".npy", "_hist.png"))
    plt.savefig(figp, dpi=140, bbox_inches="tight"); print(f"saved {figp}")

    # store the scores in a result.pt (same format as the previous/gradient scores)
    if did_subsample:
        print("  [skip result.pt] pool was subsampled (--pool); the .npy above is the score. "
              "Re-run without --pool to write an aligned result.pt.")
    else:
        pt = save_result_pt(a, res, c_qp, out_dir)
        if pt:
            print(f"saved {pt}  (c = exact QP scores; use it anywhere the gradient result.pt is used)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--result", default=None, help="DSV result.pt (labels + phi_cache beside it)")
    p.add_argument("--features", default=None, help="phi .npy (use with --labels; most flexible)")
    p.add_argument("--labels", default=None, help="integer labels .npy")
    p.add_argument("--scores", default=None, help="optional gradient c_i .npy for comparison")
    p.add_argument("--ckpt", default=None,
                   help="trained checkpoint (train_hinge.py format) used to map images -> phi. "
                        "With --dataset (and NO --result/--features) this is the DIRECT path: "
                        "load the dataset, extract phi, solve -- no result.pt needed.")
    p.add_argument("--dataset", default=None,
                   help="mnist | fashionmnist | cifar10 | cifar100 | svhn | tinyimagenet | "
                        "imagenet. Used to load the dataset in the DIRECT path (--dataset+--ckpt), "
                        "and to pick the architecture when extracting phi.")
    p.add_argument("--data-root", dest="data_root", default="./data",
                   help="dataset root for the DIRECT path (default ./data; shared DSV/data)")
    p.add_argument("--no-store-x", dest="store_x", action="store_false",
                   help="(DIRECT path) do NOT store images x in the output result.pt -- keeps it "
                        "small but downstream tools can't re-extract phi from it")
    p.set_defaults(store_x=True)
    p.add_argument("--phi-batch", dest="phi_batch", type=int, default=512,
                   help="batch size for phi(x) extraction from the checkpoint; lower it for "
                        "large inputs (e.g. 64-128 for imagenet 224x224) to avoid OOM")
    p.add_argument("--C", type=float, default=1.0, help="SVM soft-margin penalty")
    p.add_argument("--init-neg", dest="init_neg", type=int, default=3000,
                   help="active-set: initial negatives per class (0 = full solve, exact but slow). "
                        "The working set then grows by adding margin-violating negatives.")
    p.add_argument("--add-per", dest="add_per", type=int, default=3000,
                   help="active-set: max violating negatives added per round")
    p.add_argument("--rounds", type=int, default=10, help="active-set: max working-set rounds")
    p.add_argument("--balanced", action="store_true",
                   help="up-weight the rare positive class in the slack penalty (recommended for CIFAR-100)")
    p.add_argument("--pool", type=int, default=0, help="subsample the training pool for speed (0=full)")
    p.add_argument("--solver", default="auto", help="auto | GUROBI | OSQP | ECOS")
    p.add_argument("--eps", type=float, default=1e-6); p.add_argument("--max-iter", dest="max_iter", type=int, default=200000)
    p.add_argument("--out-dir", dest="out_dir", default=None,
                   help="folder for all outputs: result.pt (exact scores in the previous-scores "
                        "format), the raw c_qp .npy, and the histogram. Default: "
                        "results/exact/<dataset> (proxy scores go to results/proxy/<dataset>)")
    p.add_argument("--out", default="c_qp.npy", help="filename for the raw scores .npy inside --out-dir")
    a = p.parse_args()
    if not (a.result or (a.features and a.labels) or (a.dataset and a.ckpt)):
        p.error("provide one input: --dataset D --ckpt CKPT (direct from the dataset), "
                "OR --result result.pt, OR --features F.npy --labels Y.npy")
    run(a)
