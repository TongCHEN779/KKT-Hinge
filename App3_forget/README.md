# App3 — Forgettability

Forgettability measures how hard a subset `U` is to unlearn, by the drop in test accuracy of a
model trained on `S` versus on `S \ U`:

```
F(U) = acc(S) - acc(S \ U)
```

* **Large F** → `U` is important / memorised → **hard to forget** (removing it hurts).
* **F ≈ 0**  → `U` is redundant → **easy to forget**.
* **F < 0**  → `U` was harmful (e.g. label noise) → removing it *helps*.

## Idea: reuse the pruning app's results (no retraining)

the pruning app's `chunk` experiment already trains **Full** and the **Top / Middle / Bottom 10%** pruned
sets (chunks chosen by DSV score) and saves their accuracy curves. App3 just reads those curves
and takes the gap — so the forgettability of each DSV-defined region falls straight out of the
pruning runs you already did. No models are retrained here, and this script needs **no torch**.

Interpretation by region:

| Removed chunk | DSV score | Expected F |
|---------------|-----------|------------|
| Top 10%    | highest `c` (near-boundary / support vectors, memorised) | large — hard to forget |
| Middle 10% | mid `c` | moderate |
| Bottom 10% | lowest `c` (deep interior, redundant) | ≈ 0 — easy to forget |

## Prerequisite: run the pruning app's chunk ablation

```
cd ../App1_pruning
python run_experiments.py chunk --dataset cifar10 --score exact --net dsv --epochs 40
```

This writes the chunk runs to `../thres_history/<score>/<net>/` (e.g.
`thres_history/exact/dsv_model/`):
`cifar10_chunk_full.pt`, `_chunk_top.pt`, `_chunk_mid.pt`, `_chunk_bot.pt`.

## Run

```
python forgettability.py --dataset cifar10                         # default ../thres_history/exact/dsv_model
python forgettability.py --dataset cifar10 --results-dir ../thres_history/exact/dsv_model --metric best --latex forget.tex
python forgettability.py --datasets cifar10,cifar100              # compare several datasets
```

Prints the per-region accuracy and `F`, and saves a bar chart (`forgettability.png`); add
`--csv` / `--latex` for tables.

## Flags
* `--dataset` / `--datasets`: dataset(s) to analyse (default cifar10)
* `--results-dir`: the pruning app's `<dataset>_chunk_*.pt` folder (default `../thres_history/exact/dsv_model`;
  point it at the specific `<score>/<net>` setting you want)
* `--metric`: `final` (last eval) or `best` (max) test accuracy from each curve (default `final`)
* `--ratio`: label for the chunk size (the pruning app's `chunk` uses 10%)
* `--out` / `--csv` / `--latex`: output paths

## Files
| File | Role |
|------|------|
| `forgettability.py` | read pruning-app chunk histories → forgettability gap per region → table + bar chart |

## Note on 5% vs 10%
the pruning app's `chunk` currently drops a fixed **10%** chunk. To also measure 5%, parameterise the pruning app's
chunk ratio and write its histories to a separate folder, then point `--results-dir` there.
