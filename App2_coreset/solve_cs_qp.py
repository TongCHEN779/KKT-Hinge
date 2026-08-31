"""
solve_cs_qp.py -- exact per-point scores from the CRAMMER-SINGER multiclass SVM (one QP for all
classes at once), as a head-to-head with the one-vs-rest exact score (solve_kkt_qp.py).

Where solve_kkt_qp solves K independent binary SVMs and sums the duals (c_i = Σ_k α_i^(k), an
integer-peaked "confusability count"), this solves the single true multiclass SVM whose loss
matches training (Crammer-Singer hinge), and reads ONE bounded dual mass per point.

Primal (in the frozen, standardized feature space φ):
    min_{W,ξ}  ½ Σ_k ‖w_k‖² + C Σ_i ξ_i
    s.t.       w_{y_i}ᵀφ_i − w_kᵀφ_i ≥ 1[k≠y_i] − ξ_i   ∀ i,k ,   ξ_i ≥ 0.
Score (per point) = total dual mass over its rival-margin constraints:
    s_i = Σ_{k≠y_i} τ_{i,k} ∈ [0, C]   (τ = dual of the margin constraints).
s_i = 0 ⇒ non-SV (correct beyond the multiclass margin); s_i → C ⇒ hard/violating.  Unlike the OvR
score this is a single [0,C] value (no summation, no integer peaks).

SCALE: this is ONE coupled QP with n·K constraints (no active-set decomposition), so it is only
practical for small/medium n -- use --pool to subsample (recommended ~2000-8000).  Run OvR with the
same --pool for a fair comparison.

RUN (from the DSV root)
  python App2_coreset/solve_cs_qp.py --dataset mnist  --ckpt checkpoints/mnist_ce.pt  --pool 4000
  python App2_coreset/solve_cs_qp.py --dataset cifar10 --ckpt checkpoints/cifar10_ce.pt --pool 4000 \
      --scores results/exact/cifar10/c_qp.npy      # print Spearman vs the OvR score
"""
from __future__ import annotations
import argparse, os, sys, time, numpy as np
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from solve_kkt_qp import load_pool, _dataset_tag          # reuse phi/label loading + folder tag


def cs_dual(phi, y, C, solver, eps, max_iter):
    """Crammer-Singer multiclass SVM primal solved once; returns per-point dual mass s_i∈[0,C]."""
    import cvxpy as cp
    n, d = phi.shape
    classes = np.unique(y); K = len(classes)
    y_idx = np.searchsorted(classes, y)                  # 0..K-1
    Yoh = np.zeros((n, K)); Yoh[np.arange(n), y_idx] = 1.0
    E = 1.0 - Yoh                                         # margin target: 1 for rivals, 0 for own class

    W = cp.Variable((K, d)); xi = cp.Variable(n, nonneg=True)
    f = phi @ W.T                                         # (n,K) class scores
    fy = cp.sum(cp.multiply(f, Yoh), axis=1)             # (n,) true-class score
    FY = cp.reshape(fy, (n, 1), order="C") @ np.ones((1, K))    # broadcast true-class score to (n,K)
    XI = cp.reshape(xi, (n, 1), order="C") @ np.ones((1, K))
    con = [FY - f + XI >= E]                              # w_{y}φ - w_kφ + ξ ≥ 1[k≠y]  (k=y ⇒ ξ≥0)
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(W) + C * cp.sum(xi)), con)
    sol = getattr(cp, solver, None)
    kw = dict(eps_abs=eps, eps_rel=eps, max_iter=max_iter, verbose=False) if solver == "OSQP" else {}
    prob.solve(solver=sol, **kw)
    tau = np.clip(np.asarray(con[0].dual_value), 0, None)      # (n,K), duals of margin constraints
    s = (tau * (1.0 - Yoh)).sum(axis=1)                        # Σ_{k≠y} τ_{i,k}  ∈ [0,C]
    print(f"  CS QP status={prob.status}  K={K}  n={n}")
    return s


def run(a):
    import cvxpy as cp
    phi, y, c_grad, res = load_pool(a); a._y = y
    n = len(phi)
    if a.pool and a.pool < n:
        idx = np.random.RandomState(0).choice(n, a.pool, replace=False)
        phi, y = phi[idx], y[idx]; c_grad = c_grad[idx] if c_grad is not None else None; n = len(phi)
        print(f"subsampled pool -> {n}")
    if n * len(np.unique(y)) > 120000:
        print(f"  [warn] n·K = {n*len(np.unique(y))} constraints -- one coupled QP; this may be slow / "
              f"memory-heavy. Consider --pool 2000-8000.")

    solver = a.solver
    if solver == "auto":
        inst = cp.installed_solvers()
        solver = "GUROBI" if "GUROBI" in inst else ("OSQP" if "OSQP" in inst else "ECOS")
    print(f"n={n}  d={phi.shape[1]}  classes={len(np.unique(y))}  C={a.C}  solver={solver}  (Crammer-Singer)")

    t0 = time.time()
    s = cs_dual(phi, y, a.C, solver, a.eps, a.max_iter)
    print(f"total {(time.time()-t0)/60:.1f} min")
    print(f"c_cs: min={s.min():.4g} max={s.max():.4g} mean={s.mean():.4g}  "
          f"SV(s>1e-4)={(s>1e-4).sum()} ({100*(s>1e-4).mean():.1f}%)")
    if c_grad is not None:
        print(f"Spearman(c_cs, OvR/other c) = {spearmanr(s, c_grad).correlation:+.3f}")

    if a.out_dir is None:                                # same folder as the exact/OvR QP scores
        a.out_dir = os.path.join("results", "exact", _dataset_tag(a, res))
        print(f"[out-dir] {a.out_dir}  (auto; same as the QP scores)")
    os.makedirs(a.out_dir, exist_ok=True)
    np.save(os.path.join(a.out_dir, a.out), s); print(f"saved {os.path.join(a.out_dir, a.out)}")

    plt.figure(figsize=(6, 4.2))
    plt.hist(s, bins=60, color="#8e44ad", alpha=.85, log=True)
    plt.xlabel("$s_i$ (Crammer-Singer dual mass, $\\in[0,C]$)"); plt.ylabel("count (log)")
    plt.title(f"CS multiclass dual score  (C={a.C})")
    plt.tight_layout(); figp = os.path.join(a.out_dir, a.out.replace(".npy", "_hist.png"))
    plt.savefig(figp, dpi=140, bbox_inches="tight"); print(f"saved {figp}")

    # Add c_cs to the result.pt ALONGSIDE the OvR exact score `c` (don't overwrite it).
    if a.pool and a.pool < len(a._y):
        print("  [note] pool subsampled -> result.pt not updated (c_cs would be partial); the .npy is the score.")
    else:
        import torch
        out_pt = os.path.join(a.out_dir, "result.pt")
        d = (torch.load(out_pt, map_location="cpu", weights_only=False) if os.path.exists(out_pt) else res)
        if d is None:
            print("  [note] no result.pt / source pool to update; the .npy is the score.")
        else:
            nlab = int(d["labels"].numel()) if "labels" in d else len(s)
            if nlab != len(s):
                print(f"  [skip result.pt] c_cs ({len(s)}) != result.pt labels ({nlab}); not aligned.")
            else:
                d["c_cs"] = torch.from_numpy(s.astype(np.float32))
                cfg = d.get("config", {})
                if isinstance(cfg, dict):
                    cfg["c_cs_source"] = "exact_cs_crammer_singer"; d["config"] = cfg
                torch.save(d, out_pt)
                print(f"added key 'c_cs' to {out_pt}  (OvR score 'c' kept intact)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--result", default=None, help="result.pt with x/labels (+ its ckpt in config)")
    p.add_argument("--features", default=None, help="phi .npy (use with --labels)")
    p.add_argument("--labels", default=None, help="integer labels .npy")
    p.add_argument("--scores", default=None, help="another c_i .npy (e.g. OvR) for Spearman comparison")
    p.add_argument("--ckpt", default=None, help="checkpoint mapping images->phi (DIRECT path with --dataset)")
    p.add_argument("--dataset", default=None)
    p.add_argument("--data-root", dest="data_root", default="./data")
    p.add_argument("--no-store-x", dest="store_x", action="store_false"); p.set_defaults(store_x=True)
    p.add_argument("--phi-batch", dest="phi_batch", type=int, default=512)
    p.add_argument("--C", type=float, default=1.0, help="SVM soft-margin penalty (matches OvR)")
    p.add_argument("--pool", type=int, default=0, help="subsample the pool (STRONGLY recommended, e.g. 4000)")
    p.add_argument("--solver", default="auto", help="auto | GUROBI | OSQP | ECOS")
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--max-iter", dest="max_iter", type=int, default=200000)
    p.add_argument("--out-dir", dest="out_dir", default=None,
                   help="default results/exact/<dataset> (same folder as the QP scores): writes "
                        "c_cs.npy + c_cs_hist.png and adds key 'c_cs' to that folder's result.pt")
    p.add_argument("--out", default="c_cs.npy")
    a = p.parse_args()
    if not (a.result or (a.features and a.labels) or (a.dataset and a.ckpt)):
        p.error("provide --dataset D --ckpt CKPT, or --result result.pt, or --features F.npy --labels Y.npy")
    run(a)
