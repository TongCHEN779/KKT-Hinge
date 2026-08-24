# App3 — Forgettability

Forgettability measures how hard a subset `U` is to unlearn, by the drop in test accuracy of a
model trained on `S` versus on `S \ U`:

```
F(U) = acc(S) - acc(S \ U)
```

* **Large F** → `U` is important / memorised → **hard to forget** (removing it hurts).
* **F ≈ 0**  → `U` is redundant → **easy to forget**.
* **F < 0**  → `U` was harmful (e.g. label noise) → removing it *helps*.

## Idea: reuse App2's results (no retraining)

App2's `chunk` experiment already trains **Full** and the **Top / Middle / Bottom 10%** pruned
sets (chunks chosen by DSV score) and saves their accuracy curves. App3 just reads those curves
and takes the gap — so the forgettability of each DSV-defined region falls straight out of the
pruning runs you already did. No models are retrained here, and this script needs **no torch**.

Interpretation by region:

| Removed chunk | DSV score | Expected F |
|---------------|-----------|------------|
| Top 10%    | highest `c` (near-boundary / support vectors, memorised) | large — hard to forget |
| Middle 10% | mid `c` | moderate |
| Bottom 10% | lowest `c` (deep interior, redundant) | ≈ 0 — easy to forget |

## Prerequisite: run App2's chunk ablation

```
cd ../App2_pruning_curriculum
python run_experiments.py chunk --dataset cifar10 --epochs 140
```

This writes the history files to App2's `--output_dir` (default `../checkpoints`, i.e.
`DSV/checkpoints`):
`cifar10_chunk_full_history`, `_chunk_top_history`, `_chunk_mid_history`, `_chunk_bot_history`.

## Run

```
python forgettability.py --dataset cifar10
python forgettability.py --dataset cifar10 --results-dir ../checkpoints --metric best --latex forget.tex
python forgettability.py --datasets cifar10,mnist        # compare several datasets
```

Prints the per-region accuracy and `F`, and saves a bar chart (`forgettability.png`); add
`--csv` / `--latex` for tables.

## Flags
* `--dataset` / `--datasets`: dataset(s) to analyse (default cifar10)
* `--results-dir`: folder with App2's `*_chunk_*_history` files (default `../checkpoints`)
* `--metric`: `final` (last eval) or `best` (max) test accuracy from each curve (default `final`)
* `--ratio`: label for the chunk size (App2's `chunk` uses 10%)
* `--out` / `--csv` / `--latex`: output paths

## Files
| File | Role |
|------|------|
| `forgettability.py` | read App2 chunk histories → forgettability gap per region → table + bar chart |

## Note on 5% vs 10%
App2's `chunk` currently drops a fixed **10%** chunk. To also measure 5%, parameterise App2's
chunk ratio and write its histories to a separate folder, then point `--results-dir` there.
