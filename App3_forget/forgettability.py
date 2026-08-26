"""
Forgettability from App2's chunk-ablation results (no retraining, no torch).

Definition.  For a removed subset U, forgettability is the drop in test accuracy of a model
trained on S vs S\\U:
        F(U) = acc(S) - acc(S \\ U).
Large F  = U is important / memorised => HARD to forget (removing it hurts).
F ~ 0    = U is redundant             => EASY to forget.
F < 0    = U was harmful (e.g. noise) => removing it helps.

We reuse App2's `chunk` experiment, which already trains Full and the Top / Middle / Bottom
10% (by DSV score) pruned sets.  This script just reads those history files and computes the
gap for each region -- so the "forgettability of different coresets" falls straight out of the
pruning curves you already ran.

Inputs.  App2 writes pickled histories to ../curri_history/<score>/<net>/ as
    <dataset>_chunk_full_history, _chunk_top_history, _chunk_mid_history, _chunk_bot_history
each a dict with a `val_acc` curve (fraction).  Point --results-dir at that folder.

RUN (from App3_forget/, or anywhere):
  python forgettability.py --dataset cifar10
  python forgettability.py --dataset cifar10 --results-dir ../checkpoints --metric best --latex forget.tex
  python forgettability.py --datasets cifar10,mnist --ratio 10%
"""
from __future__ import annotations
import argparse, os, pickle, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REGIONS = [("top", "Top"), ("mid", "Middle"), ("bot", "Bottom")]


def _load_curve(path):
    """Return the val-accuracy curve (as %) from an App2 history pickle, or None if absent."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        h = pickle.load(f)
    if isinstance(h, list):                          # list of per-repeat dicts -> average
        h = {"val_acc": np.mean([np.asarray(r["val_acc"]) for r in h], axis=0)}
    va = np.asarray(h.get("val_acc", []), dtype=float).ravel()
    return va * 100.0 if va.size else None


def _scalar(curve, metric):
    if curve is None or curve.size == 0:
        return None
    return float(curve[-1] if metric == "final" else curve.max())


def forgettability_for(dataset, results_dir, metric):
    """Return (acc_full, {region: (acc, F)}) for one dataset, or (None, {}) if full is missing."""
    def path(region):
        return os.path.join(results_dir, f"{dataset}_chunk_{region}_history")
    acc_full = _scalar(_load_curve(path("full")), metric)
    out = {}
    for key, _ in REGIONS:
        acc = _scalar(_load_curve(path(key)), metric)
        out[key] = (acc, None if (acc is None or acc_full is None) else acc_full - acc)
    return acc_full, out


def run(a):
    datasets = a.datasets or [a.dataset]
    rows = []                                        # (dataset, region_label, acc, F)
    print(f"metric={a.metric}   results-dir={os.path.abspath(a.results_dir)}\n")
    for ds in datasets:
        acc_full, regions = forgettability_for(ds, a.results_dir, a.metric)
        if acc_full is None:
            print(f"[{ds}] no '{ds}_chunk_full_history' in {a.results_dir} -- run App2 `chunk` first.")
            continue
        print(f"[{ds}]  acc(full S) = {acc_full:.2f}%   (removing the {a.ratio} chunk)")
        col_acc, col_f = "acc(S\\U)", "F = acc(S)-acc(S\\U)"
        print(f"    {'region':8}{col_acc:>10}{col_f:>22}   interpretation")
        for key, label in REGIONS:
            acc, F = regions[key]
            if acc is None:
                print(f"    {label:8}{'--':>10}{'(missing)':>22}")
                continue
            tag = ("hard to forget" if F > 1.0 else
                   "easy to forget" if abs(F) <= 1.0 else "helps to remove")
            print(f"    {label:8}{acc:>9.2f}%{F:>+21.2f}   {tag}")
            rows.append((ds, label, acc, F))
        print()

    if not rows:
        return
    # ---- bar chart: forgettability F per region, grouped by dataset ----
    dsets = list(dict.fromkeys(r[0] for r in rows))
    labels = [lab for _, lab in REGIONS]
    x = np.arange(len(labels)); w = 0.8 / max(len(dsets), 1)
    plt.figure(figsize=(7, 4.4))
    for i, ds in enumerate(dsets):
        vals = [next((F for (d, lab, _, F) in rows if d == ds and lab == lb), 0.0) for lb in labels]
        plt.bar(x + i * w, vals, w, label=ds)
    plt.axhline(0, color="k", lw=.8)
    plt.xticks(x + w * (len(dsets) - 1) / 2, [f"{lb} {a.ratio}" for lb in labels])
    plt.ylabel("Forgettability  F = acc(S) − acc(S\\U)  (pp)")
    plt.title(f"Forgettability by pruned region ({a.metric} test acc)")
    plt.legend(); plt.grid(axis="y", alpha=.3); plt.tight_layout()
    plt.savefig(a.out, dpi=140, bbox_inches="tight"); print(f"saved {a.out}")

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            wtr = csv.writer(f); wtr.writerow(["dataset", "region", "acc_pruned", "forgettability_F"])
            wtr.writerows([(d, lab, f"{acc:.2f}", f"{F:.2f}") for d, lab, acc, F in rows])
        print(f"saved {a.csv}")
    if a.latex:
        with open(a.latex, "w") as f:
            f.write("\\begin{tabular}{ll" + "r" * 2 + "}\n  \\toprule\n")
            f.write("  dataset & region & acc(S$\\setminus$U) & $F$ \\\\\n  \\midrule\n")
            for d, lab, acc, F in rows:
                f.write(f"  {d} & {lab} {a.ratio} & {acc:.2f} & {F:+.2f} \\\\\n")
            f.write("  \\bottomrule\n\\end{tabular}\n")
        print(f"saved {a.latex}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10")
    p.add_argument("--datasets", type=lambda s: [d.strip() for d in s.split(",")], default=None,
                   help="comma list to compare several datasets at once (overrides --dataset)")
    p.add_argument("--results-dir", dest="results_dir", default="../curri_history/exact/dsv_model",
                   help="folder with App2's *_chunk_*_history files "
                        "(App2's --history_dir, i.e. ../curri_history/<score>/<net>)")
    p.add_argument("--metric", choices=["final", "best"], default="final",
                   help="scalar taken from each val-accuracy curve")
    p.add_argument("--ratio", default="10%", help="label for the chunk size (App2 chunk uses 10%)")
    p.add_argument("--out", default="forgettability.png")
    p.add_argument("--csv", default=None)
    p.add_argument("--latex", default=None)
    run(p.parse_args())
