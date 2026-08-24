"""
Boundary-pruned coreset / dataset-condensation, driven by your KKT c_i.

Hypothesis: on real data the decision-boundary points are often outliers / noisy /
adversarial, so putting them in a coreset hurts.  Prune them FIRST (by high |c_i|), then
run a standard selection-DC method on the cleaned pool S\\{boundary}; the resulting
coreset should capture the class feature distribution better.

We compare, at several images-per-class (ipc) budgets, coresets built by:
    random / S           random / S\\bnd
    k-center / S         k-center / S\\bnd          (farthest-first in phi space)
    DM(herding) / S      DM(herding) / S\\bnd       (mean-matching selection, Welling herding
                                                     = the selection form of distribution matching)
Each coreset is evaluated by training a linear head on phi(coreset) and testing on
phi(test) -- i.e. how well the coreset's feature distribution supports classification.
(phi = the pretrained extractor that c_i was computed in.)

RUN (from the DSV folder):
  python coreset_prune_boundary.py                       # prune 15%, ipc 1..50
  python coreset_prune_boundary.py --prune 0.20 --ipc 1,5,10,20,50 --trials 5
  python coreset_prune_boundary.py --result results/std/cifar10_coreset_ce_30000/result.pt

Notes
  * phi(x) is cached next to result.pt (phi_cache.npz), shared with forget_benchmark.py.
  * --eval head (default, fast, tests feature-distribution capture) or scratch (train a
    net from scratch on the coreset -- much slower, needs a GPU).
"""
from __future__ import annotations
import argparse, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from eval_ckpt import _load_model
from data_utils import load_dataset


# ----------------------------------------------------------- feature extraction (cached)
@torch.no_grad()
def _phi(model, X, device, bs=512):
    return np.concatenate([model.phi(X[i:i+bs].to(device)).cpu().numpy()
                           for i in range(0, len(X), bs)], 0)

def get_features(a, device):
    res = torch.load(a.result, map_location="cpu", weights_only=False)
    cfg = res.get("config", {})
    ckpt = a.ckpt or cfg.get("ckpt"); dataset = a.dataset or cfg.get("dataset", "cifar10")
    data_root = a.data_root or cfg.get("data_root", "./data")
    X = res["x"].float().detach(); c = np.abs(res["c"].detach().float().cpu().numpy()).ravel()
    y = res["labels"].long().cpu().numpy().ravel()
    if c.ndim == 2:
        c = np.abs(c).sum(1)
    cache = os.path.join(os.path.dirname(a.result), "phi_cache.npz")
    if os.path.exists(cache) and not a.refresh:
        d = np.load(cache); phi, phite, yte = d["phi"], d["phite"], d["yte"]
        print(f"loaded cached features {cache}  phi={phi.shape}")
    else:
        model, _ = _load_model(ckpt, dataset, device)
        print("extracting phi(x) ...")
        phi = _phi(model, X, device)
        ds = load_dataset(dataset, data_root, train=False); Z, Y = [], []
        with torch.no_grad():
            for xb, yb in DataLoader(ds, batch_size=512, shuffle=False, num_workers=2):
                Z.append(model.phi(xb.to(device)).detach().cpu().numpy()); Y.append(yb.numpy())
        phite, yte = np.concatenate(Z, 0), np.concatenate(Y, 0)
        np.savez(cache, phi=phi, phite=phite, yte=yte); print(f"cached -> {cache}")
    return phi.astype(np.float32), y, c, phite.astype(np.float32), yte, dataset


# ----------------------------------------------------------- selection methods
def kcenter(feat, m, seed):
    rng = np.random.RandomState(seed); f0 = rng.randint(len(feat)); ch = [f0]
    d = ((feat - feat[f0]) ** 2).sum(1)
    for _ in range(min(m, len(feat)) - 1):
        i = int(np.argmax(d)); ch.append(i); d = np.minimum(d, ((feat - feat[i]) ** 2).sum(1))
    return ch

def herding(feat, m):                          # Welling herding = mean-matching (DM) selection
    mu = feat.mean(0); cur = np.zeros_like(mu); avail = list(range(len(feat))); ch = []
    for t in range(min(m, len(feat))):
        j = int(np.argmax(feat[avail] @ (mu * (t + 1) - cur)))
        ch.append(avail[j]); cur = cur + feat[avail[j]]; avail.pop(j)
    return ch


# ------------------------------------------- EXACT KKT score (solve the linear SVM on phi)
def _dcd_binary(X, yb, C, epochs, tol=1e-3, seed=0):
    """L1-loss linear-SVM dual coordinate descent (Hsieh 2008); returns alpha in [0,C]."""
    n, d = X.shape
    alpha = np.zeros(n); w = np.zeros(d); Q = (X * X).sum(1) + 1e-12
    rng = np.random.RandomState(seed); idx = np.arange(n)
    for _ in range(epochs):
        rng.shuffle(idx); mpg = 0.0
        for i in idx:
            G = yb[i] * (X[i] @ w) - 1.0; a = alpha[i]
            pg = G if 0 < a < C else (min(G, 0.0) if a <= 0 else max(G, 0.0))
            mpg = max(mpg, abs(pg))
            if abs(pg) > 1e-12:
                an = min(max(a - G / Q[i], 0.0), C)
                if an != a:
                    w += (an - a) * yb[i] * X[i]; alpha[i] = an
        if mpg < tol:
            break
    return alpha

def exact_kkt_c(phi, y, C=1.0, epochs=15, cache=None, refresh=False):
    """Exact per-point KKT dual coefficient c_i = sum_k alpha_i^k over one-vs-rest hinge SVMs,
    solved directly on the features phi.  Cached to disk (one-time cost)."""
    if cache and os.path.exists(cache) and not refresh:
        print(f"loaded exact-KKT c_i from {cache}"); return np.load(cache)
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(phi).astype(np.float64)
    c = np.zeros(len(Z))
    for ki, k in enumerate(np.unique(y)):
        print(f"  solving exact KKT SVM  class {ki+1}/{len(np.unique(y))} ...", flush=True)
        c += _dcd_binary(Z, np.where(y == k, 1.0, -1.0), C, epochs)
    if cache:
        np.save(cache, c); print(f"cached exact-KKT c_i -> {cache}")
    return c


# ------------------------------------------- buddy distance (model-free boundary proxy)
def compute_buddy(phi, y, device, chunk=1000, cache=None, refresh=False):
    """Buddy distance = distance to the nearest OPPOSITE-class point in phi (small = near
    boundary). Returned as a per-point distance; the boundary SCORE is -buddy (high=boundary).
    Standardises phi, computes in chunks on `device`. Cached to disk (one-time cost)."""
    if cache and os.path.exists(cache) and not refresh:
        print(f"loaded buddy distances from {cache}"); return np.load(cache)
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(phi).astype(np.float32)
    P = torch.tensor(Z, device=device); yt = torch.tensor(np.asarray(y), device=device)
    pn = (P * P).sum(1); n = len(P); bd = torch.empty(n, device=device)
    with torch.no_grad():
        for i in range(0, n, chunk):
            qn = pn[i:i + chunk]
            d2 = qn[:, None] + pn[None, :] - 2.0 * (P[i:i + chunk] @ P.T)
            same = yt[i:i + chunk][:, None] == yt[None, :]
            d2 = d2.masked_fill(same, float("inf")).clamp_min_(0.0)
            bd[i:i + chunk] = d2.min(1).values.sqrt()
    bd = bd.cpu().numpy()
    if cache:
        np.save(cache, bd); print(f"cached buddy distances -> {cache}")
    return bd


# ------------------------------------------- Gabriel graph boundary score (Delaunay proxy)
def _knn_idx(P, k, chunk):
    """k nearest-neighbour indices (excluding self) for rows of P, chunked on P.device."""
    n = len(P); pn = (P * P).sum(1); out = torch.empty((n, k), dtype=torch.long)
    with torch.no_grad():
        for i in range(0, n, chunk):
            d2 = pn[i:i + chunk, None] + pn[None, :] - 2.0 * (P[i:i + chunk] @ P.T)
            out[i:i + chunk] = torch.topk(d2, k + 1, largest=False).indices[:, 1:k + 1].cpu()
    return out.numpy()

def compute_gabriel(phi, y, device, k=20, chunk=1000, cache=None, refresh=False):
    """Gabriel-graph boundary score on phi (tractable stand-in for Delaunay, which is
    intractable in high dimension). A point is a boundary point if it has an OPPOSITE-class
    Gabriel edge (no third point inside the diametral sphere), checked within its kNN.
    Returns a rankable score: -(nearest opposite-class Gabriel-edge distance); interior
    points (no such edge) get a large negative value.  Cached to disk."""
    if cache and os.path.exists(cache) and not refresh:
        print(f"loaded Gabriel scores from {cache}"); return np.load(cache)
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(phi).astype(np.float32)
    nbr = _knn_idx(torch.tensor(Z, device=device), k, chunk)
    yy = np.asarray(y); n = len(Z); gd = np.full(n, np.inf, np.float64)
    for i in range(n):
        ni = nbr[i]; opp = ni[yy[ni] != yy[i]]                 # opp-class kNN, nearest-first
        for j in opp:
            cand = np.union1d(ni, nbr[j]); cand = cand[(cand != i) & (cand != j)]
            dij2 = float(((Z[i] - Z[j]) ** 2).sum())
            di2 = ((Z[cand] - Z[i]) ** 2).sum(1); dj2 = ((Z[cand] - Z[j]) ** 2).sum(1)
            if not np.any(di2 + dj2 < dij2 - 1e-6):            # Gabriel: diametral ball empty
                gd[i] = np.sqrt(dij2); break
    nb = int(np.isfinite(gd).sum())
    print(f"  Gabriel boundary points: {nb}/{n} ({100*nb/n:.1f}%)")
    c = np.where(np.isfinite(gd), -gd, -1e18)                  # boundary ranked above interior
    if cache:
        np.save(cache, c); print(f"cached Gabriel scores -> {cache}")
    return c


# ------------------------------------------- PURE-style aleatoric (noise) score  [Bai et al. 2026]
def compute_pure_score(phi, y, trees=300, seed=0, cache=None, refresh=False):
    """PURE's Boundary-Aware-Pruning signal: train a Random Forest on frozen phi, read its
    out-of-bag class-confidence, and score each point by ALEATORIC uncertainty
        s_i = p_i(most-confident wrong class) - p_i(true class).
    High s_i = the model is confidently WRONG -> mislabeled/noisy (prune).  Low/negative =
    easy (high true-class conf) or epistemic/boundary (spread conf) -> keep.  This targets
    NOISE, unlike c_i / buddy / Gabriel which target the boundary.  Cached to disk."""
    if cache and os.path.exists(cache) and not refresh:
        print(f"loaded PURE aleatoric scores from {cache}"); return np.load(cache)
    from sklearn.ensemble import RandomForestClassifier
    y = np.asarray(y).astype(int); C = int(y.max()) + 1
    rf = RandomForestClassifier(n_estimators=trees, oob_score=True, bootstrap=True,
                                n_jobs=-1, random_state=seed).fit(phi, y)
    P = np.nan_to_num(rf.oob_decision_function_, nan=1.0 / C)   # (n, C) OOB class probs
    idx = np.arange(len(y)); py = P[idx, y]
    Pw = P.copy(); Pw[idx, y] = -1.0; pc = Pw.max(1)            # max wrong-class conf
    s = pc - py
    print(f"  RF OOB accuracy={rf.oob_score_:.3f}   aleatoric-score range [{s.min():.2f},{s.max():.2f}]")
    if cache:
        np.save(cache, s); print(f"cached PURE scores -> {cache}")
    return s


# ------------------------------------------- KKT-split: margin-native aleatoric score (ours)
def compute_kkt_split(phi, y, C=1.0, folds=5, cache=None, refresh=False):
    """KKT/margin-native analog of PURE's aleatoric split, from the network's own linear
    SVM read-out on phi (the KKT decision function) rather than an auxiliary Random Forest.
    Score each point OUT-OF-FOLD by
        s_i = max_{c != y_i} f_c(x_i)  -  f_{y_i}(x_i),
    i.e. how much the model's margin points at a competing class instead of the assigned
    label.  High = a bound-SV violator pointing at a wrong class -> aleatoric / mislabel
    (prune); low = margin agrees (clean boundary or interior) -> keep.  Cached to disk."""
    if cache and os.path.exists(cache) and not refresh:
        print(f"loaded kkt-split scores from {cache}"); return np.load(cache)
    from sklearn.svm import LinearSVC
    from sklearn.model_selection import cross_val_predict
    y = np.asarray(y).astype(int)
    F = cross_val_predict(LinearSVC(C=C, max_iter=5000), phi, y, cv=folds,
                          method="decision_function", n_jobs=-1)
    if F.ndim == 1:                                # binary -> two columns
        F = np.column_stack([-F, F])
    idx = np.arange(len(y)); my = F[idx, y]
    Fw = F.copy(); Fw[idx, y] = -np.inf; mw = Fw.max(1)
    s = mw - my
    print(f"  kkt-split (out-of-fold margin-disagreement) range [{s.min():.2f},{s.max():.2f}]")
    if cache:
        np.save(cache, s); print(f"cached kkt-split -> {cache}")
    return s


# ----------------------------------------------------------- experiment (pure numpy/sklearn)
def coreset_experiment(phi, y, c, phite, yte, a):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    phi = np.asarray(phi, dtype=np.float32); phite = np.asarray(phite, dtype=np.float32)
    y = np.asarray(y).ravel().astype(np.int64); yte = np.asarray(yte).ravel().astype(np.int64)
    c = np.asarray(c).ravel().astype(np.float64)
    sc = StandardScaler().fit(phi); phi = sc.transform(phi); phite = sc.transform(phite)
    classes = np.unique(y); n = len(phi)
    print(f"[dtypes] phi={phi.shape}/{phi.dtype}  y={y.shape}/{y.dtype}  c={c.shape}/{c.dtype}  "
          f"test={phite.shape}  labels={classes.tolist()}")
    # boundary = the highest-c_i points, by RANK (robust to a c_i floor / ties)
    n_bnd = int(round(a.prune * n))
    boundary = np.zeros(n, dtype=bool); boundary[np.argsort(-c)[:n_bnd]] = True
    Sfull = np.arange(n, dtype=np.int64); Sprune = np.where(~boundary)[0].astype(np.int64)
    graded = int((c > c.min() * 1.01 + 1e-12).sum())     # points above the c_i floor
    print(f"n={n}  prune top {int(a.prune*100)}% by c_i -> boundary={int(boundary.sum())}  "
          f"pruned pool={len(Sprune)}  classes={len(classes)}  graded-c_i pts~{graded}")
    if graded < n_bnd:
        print(f"  WARNING: only ~{graded} points have c_i above the floor, but you are pruning "
              f"{n_bnd}. Most pruned points are floor-tied (arbitrary) -> the boundary signal is "
              f"weak here. Use a graded-c_i file (e.g. *_kkt_proxy/result.pt).")
    if len(Sprune) == 0:
        raise SystemExit("pruned pool empty -- lower --prune")

    def select(method, pool, m, seed):
        out = []
        for cl in classes:
            ci = pool[y[pool] == cl]
            if len(ci) == 0:
                continue
            mm = int(min(m, len(ci)))
            if method == "random":
                out += list(np.random.RandomState(int(seed * 97 + cl)).choice(ci, mm, replace=False))
            elif method == "kcenter":
                out += list(ci[kcenter(phi[ci], mm, int(seed * 13 + cl))])
            else:  # herding / DM
                out += list(ci[herding(phi[ci], mm)])
        return np.asarray(out, dtype=np.int64)

    def ev(idx):
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) == 0 or len(np.unique(y[idx])) < 2:
            return float("nan")               # can't train on <2 classes
        m = LogisticRegression(max_iter=300, C=1.0).fit(phi[idx], y[idx])
        return float((m.predict(phite) == yte).mean())

    methods = [("random / S", Sfull, "random"), ("random / S\\bnd", Sprune, "random"),
               ("k-center / S", Sfull, "kcenter"), ("k-center / S\\bnd", Sprune, "kcenter"),
               ("DM / S", Sfull, "herding"), ("DM / S\\bnd", Sprune, "herding")]
    ipcs = a.ipc
    print(f"\n{'method':18}" + "".join(f"ipc{m:<5}" for m in ipcs))
    results = {}
    for nm, pool, meth in methods:
        row = []
        for m in ipcs:
            if meth == "random":
                row.append(np.mean([ev(select("random", pool, m, s)) for s in range(a.trials)]))
            else:                               # deterministic; herding fixed, kcenter avg few seeds
                seeds = range(a.trials) if meth == "kcenter" else range(1)
                row.append(np.mean([ev(select(meth, pool, m, s)) for s in seeds]))
        results[nm] = row
        print(f"{nm:18}" + "".join(f"{v:.3f}   " for v in row))
    return results, ipcs, boundary


def _plot(results, ipcs, dataset, a, tag, out):
    plt.figure(figsize=(8, 5.2))
    sty = {"random / S": ("#aaa", "-o"), "random / S\\bnd": ("#666", "--o"),
           "k-center / S": ("#d24b4b", "-s"), "k-center / S\\bnd": ("#7b1f1f", "--s"),
           "DM / S": ("#2e8b57", "-^"), "DM / S\\bnd": ("#134a2a", "--^")}
    for nm, row in results.items():
        col, mk = sty[nm]
        plt.plot(range(len(ipcs)), row, mk, color=col, label=nm, lw=2, ms=6)
    plt.xticks(range(len(ipcs)), ipcs); plt.xlabel("images per class (coreset budget)")
    plt.ylabel("test accuracy (linear head on $\\phi$)")
    plt.title(f"Boundary-pruned coreset / DC on {dataset}  (prune top {int(a.prune*100)}% by {tag} $c_i$)\n"
              f"dashed = pruned pool $S\\setminus$boundary,  solid = full $S$")
    plt.grid(alpha=.25); plt.legend(fontsize=9); plt.tight_layout()
    plt.savefig(out, dpi=140, bbox_inches="tight"); print(f"saved {out}")


def run(a):
    from scipy.stats import spearmanr
    device = torch.device(a.device if a.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    phi, y, c_proxy, phite, yte, dataset = get_features(a, device)

    if a.noise > 0:                               # inject symmetric label noise (train only)
        y = np.asarray(y).copy(); C = int(y.max()) + 1
        rngn = np.random.RandomState(1); fl = rngn.rand(len(y)) < a.noise
        for i in np.where(fl)[0]:
            y[i] = rngn.choice([c for c in range(C) if c != y[i]])
        print(f"[noise={a.noise}] flipped {int(fl.sum())} training labels ({100*fl.mean():.1f}%); "
              f"test labels stay clean.\n  NOTE: computed scores (buddy/gabriel/pure/exact-svm) and "
              f"the coreset head use the NOISY labels; the precomputed --result 'proxy' (and a "
              f"--exact-result 'exact') c_i were computed on CLEAN labels and are unchanged.")

    want = [s.strip() for s in a.score.split(",") if s.strip()]
    d = os.path.dirname(a.result)
    sfx = f"_n{a.noise}" if a.noise > 0 else ""    # label-dependent caches are noise-specific
    scores = {}
    for tag in want:
        if tag == "proxy":
            scores["proxy"] = c_proxy
        elif tag == "buddy":                      # model-free: -distance to nearest opp-class pt
            cache = os.path.join(d, f"buddy_dist{sfx}.npy")
            print(f"\ncomputing buddy distance on phi (one-time, cached) ...")
            scores["buddy"] = -compute_buddy(phi, y, device, a.buddy_chunk, cache, a.refresh)
        elif tag in ("gabriel", "delaunay"):      # Gabriel = tractable Delaunay proxy
            cache = os.path.join(d, f"gabriel_score{sfx}.npy")
            print(f"\ncomputing Gabriel boundary score on phi (Delaunay is intractable in "
                  f"high-d; Gabriel is the computable subgraph) ...")
            scores["gabriel"] = compute_gabriel(phi, y, device, a.gabriel_k, a.buddy_chunk,
                                                cache, a.refresh)
        elif tag in ("pure", "aleatoric"):        # PURE (Bai 2026): prune NOISE, not boundary
            cache = os.path.join(d, f"pure_score{sfx}.npy")
            print(f"\ncomputing PURE aleatoric (noise) score via Random-Forest OOB on phi ...")
            scores["pure"] = compute_pure_score(phi, y, a.rf_trees, 0, cache, a.refresh)
        elif tag in ("kkt-split", "kkt_split", "kktsplit"):   # ours: margin-native aleatoric
            cache = os.path.join(d, f"kkt_split{sfx}.npy")
            print(f"\ncomputing KKT-split (margin-native aleatoric) from the linear SVM read-out ...")
            scores["kkt-split"] = compute_kkt_split(phi, y, a.svm_C, cache=cache, refresh=a.refresh)
        elif tag == "exact":
            if a.exact_npy:                       # a precomputed c_i .npy (e.g. from solve_kkt_qp.py)
                ce = np.abs(np.load(a.exact_npy)).ravel()
                if len(ce) != len(phi):
                    raise SystemExit(f"exact-npy length {len(ce)} != pool {len(phi)}")
                print(f"\nexact c_i loaded from {a.exact_npy}  "
                      f"graded-pts~{int((ce > ce.min()*1.01 + 1e-12).sum())}/{len(ce)}")
                scores["exact"] = ce
            elif a.exact_result:                  # use a stored c_i (e.g. the *_kkt_30000 file)
                r2 = torch.load(a.exact_result, map_location="cpu", weights_only=False)
                ce = np.abs(r2["c"].detach().float().cpu().numpy()).ravel()
                if len(ce) != len(phi):
                    raise SystemExit(f"exact c_i length {len(ce)} != pool {len(phi)}")
                print(f"\nexact c_i loaded from {a.exact_result}  "
                      f"graded-pts~{int((ce > ce.min()*1.01 + 1e-12).sum())}/{len(ce)}")
                scores["exact"] = ce
            else:                                 # or solve an exact KKT SVM on phi
                cache = os.path.join(d, f"exact_kkt_c{sfx}.npy")
                print("\ncomputing EXACT KKT c_i on phi (one-time, cached) ...")
                scores["exact"] = exact_kkt_c(phi, y, C=a.svm_C, epochs=a.svm_epochs,
                                              cache=cache, refresh=a.refresh)
        else:
            raise SystemExit(f"unknown --score '{tag}' (use proxy, buddy, gabriel, pure, kkt-split, exact)")

    tables, boundaries = {}, {}
    for tag, c in scores.items():
        print(f"\n================= boundary score: {tag.upper()} =================")
        res, ipcs, bnd = coreset_experiment(phi, y, c, phite, yte, a)
        tables[tag] = res; boundaries[tag] = bnd
        _plot(res, ipcs, dataset, a, tag, a.out.replace(".png", f"_{tag}.png"))

    # pairwise comparison of every other score against the first one
    tags = list(scores)
    for base in tags[:1]:
        for other in tags[1:]:
            jac = (boundaries[base] & boundaries[other]).sum() / (boundaries[base] | boundaries[other]).sum()
            rho = spearmanr(scores[base], scores[other]).correlation
            print(f"\n----- {other.upper()} vs {base.upper()} -----")
            print(f"Spearman({base}, {other}) = {rho:+.3f}   "
                  f"Jaccard(top-{int(a.prune*100)}% boundary) = {jac:.3f}")
            print(f"{'method':18}" + "".join(f"ipc{m:<5}" for m in a.ipc) +
                  f"   ({other} - {base} accuracy)")
            for nm in tables[base]:
                diff = np.array(tables[other][nm]) - np.array(tables[base][nm])
                print(f"{nm:18}" + "".join(f"{d:+.3f}  " for d in diff))
            gain = np.mean([np.array(tables[other][nm]) - np.array(tables[base][nm])
                            for nm in tables[base] if "S\\bnd" in nm])
            print(f"mean gain of {other.upper()} over {base.upper()} (pruned methods) = {gain:+.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--result", default="results/std/cifar10_coreset_kkt_proxy/result.pt",
                   help="use a result.pt whose c_i is GRADED over the pool (e.g. *_kkt_proxy); "
                        "the *_30000 files concentrate c_i on ~20 points and are not rankable")
    p.add_argument("--ckpt", default=None); p.add_argument("--dataset", default=None)
    p.add_argument("--data-root", dest="data_root", default=None)
    p.add_argument("--prune", type=float, default=0.15, help="fraction of highest-c_i (boundary) points to drop")
    p.add_argument("--ipc", type=lambda s: [int(x) for x in s.split(",")],
                   default=[1, 2, 5, 10, 20, 50], help="comma list of images-per-class budgets")
    p.add_argument("--trials", type=int, default=5, help="seeds for random / k-center averaging")
    p.add_argument("--score", default="proxy,buddy,gabriel",
                   help="comma list of scores to run/compare: proxy (--result c_i), buddy "
                        "(nearest opp-class dist on phi), gabriel (Gabriel-graph = tractable "
                        "Delaunay proxy), pure (PURE RF-OOB aleatoric NOISE score, Bai 2026 -- "
                        "prunes noise not boundary), kkt-split (ours: margin-native aleatoric from "
                        "the linear SVM read-out, no forest), exact (--exact-result c_i)")
    p.add_argument("--rf-trees", dest="rf_trees", type=int, default=300,
                   help="number of trees for the PURE Random-Forest OOB score")
    p.add_argument("--noise", type=float, default=0.0,
                   help="flip this fraction of TRAINING labels (symmetric); test stays clean. "
                        "Computed scores + coreset head use noisy labels; precomputed proxy c_i does not")
    p.add_argument("--buddy-chunk", dest="buddy_chunk", type=int, default=1000,
                   help="chunk size for buddy / kNN distance computations")
    p.add_argument("--gabriel-k", dest="gabriel_k", type=int, default=20,
                   help="kNN restriction for the Gabriel-edge test")
    p.add_argument("--exact-result", dest="exact_result",
                   default="results/std/cifar10_coreset_kkt_30000/result.pt",
                   help="result.pt whose stored c_i is used as the EXACT KKT score "
                        "(same training set as --result); set '' to instead solve an SVM on phi")
    p.add_argument("--exact-npy", dest="exact_npy", default=None,
                   help="precomputed exact c_i as .npy (e.g. c_qp.npy from solve_kkt_qp.py); "
                        "takes priority over --exact-result for --score exact")
    p.add_argument("--svm-C", dest="svm_C", type=float, default=1.0, help="C for the SVM exact-KKT fallback")
    p.add_argument("--svm-epochs", dest="svm_epochs", type=int, default=15, help="dual-CD epochs for SVM fallback")
    p.add_argument("--device", default="auto")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--out", default="coreset_prune_boundary.png")
    run(p.parse_args())
