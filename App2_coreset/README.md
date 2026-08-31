# App2 — Boundary scores & coreset selection

A trained network implicitly defines a max-margin classifier (SVM) in its penultimate feature
space φ(x). Each training point gets a **boundary-proximity score** `c_i`. App2 computes that
score two ways and uses it to select coresets and probe the support-vector structure.

## Two scores

| Script | Score | Distribution | Use for |
|--------|-------|--------------|---------|
| `solve_kkt_qp.py`     | **exact** QP dual `c_i = Σ_k α_i^{(k)}` | sparse — ~most points exactly 0, integer-valued (count of classes a point is a bound SV in) | **pruning / unlearning** (crisp SV structure) |
| `solve_proxy_score.py`| **graded** margin proxy `exp(−max(0,m_min)²/σ²)+1e-3·σ(−m_min/σ)` | continuous in (0,1] | **coreset selection** (quantile/medium can spread) |

The exact dual is ideal for support-vector-based tasks, but its ~99% zeros make spread-based
coreset selection degenerate; the graded proxy (an exact port of the old `proxy_coreset_scores`)
ranks every point continuously. Scores are written per-dataset to
`results/exact/<dataset>/` and `results/proxy/<dataset>/` respectively.

## Files

| File | Purpose |
|------|---------|
| `../dsv_models.py` | **shared** architectures + `build_model()` (used by App1 and App2) |
| `train_hinge.py`   | train a model (hinge / CE / …) on any supported dataset → checkpoint |
| `data_utils.py`    | datasets, normalisation stats, num-classes, input shapes |
| `eval_ckpt.py`     | load a checkpoint, rebuild the right architecture, extract φ |
| `solve_kkt_qp.py`  | exact QP dual `c_i` → `results/exact/<dataset>/result.pt` |
| `solve_proxy_score.py` | graded margin proxy → `results/proxy/<dataset>/result.pt` |
| `eval_coreset.py`  | `result.pt` → region-selected coreset → train → accuracy table |
| `eval_sv_split.py` | support-vector vs non-SV vs size-matched random vs full |

Shared `data/` and `checkpoints/` live one level up and are symlinked in, so default paths work
when you **run from the DSV root**. Datasets: `mnist, fashionmnist, cifar10, cifar100, svhn,
tinyimagenet, imagenet`.

## Pipeline

### 1. Train a model
```
python App2_coreset/train_hinge.py --dataset cifar10 --loss hinge \
    --epochs 40 --feature_dim 128 --save checkpoints/cifar10_hinge.pt
```

### 2. Compute scores
```
# exact (pruning / unlearning) -> results/exact/cifar10/
python App2_coreset/solve_kkt_qp.py --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt --solver OSQP
# graded proxy (coreset selection) -> results/proxy/cifar10/
python App2_coreset/solve_proxy_score.py --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt
```
Each writes `result.pt` (keys `x`/`labels`/`c`, a drop-in for the eval scripts) plus a `.npy` and
a histogram.

### 3. Coreset selection → accuracy table
```
python App2_coreset/eval_coreset.py --result results/proxy/cifar10/result.pt --dataset cifar10 \
    --modes rand,top,medium,bottom,quantile --trials 3
```
For each region (top / medium / bottom / even / quantile / uniform) and budget `--k` (images per
class) it selects a balanced coreset by `c_i`, trains a **fresh net of the full-data architecture**,
sweeps a hyperparameter grid, and reports the **best-mean config's mean ± std** over `--trials`
seeds (the coreset's best attainable accuracy). Selection is the faithful `select_balanced_topk`;
`--optimizers adamw sgd` matches the old `sweep_eval` grid. Outputs go to
`tables/<method>/coreset_eval_<dataset>.csv` and `tables/<method>/coreset_<dataset>.tex` (the
paper Table-1 row block), where `method` (exact / proxy) is auto-detected from the score file.
Use `--trials 1` to reproduce the old single-seed max-over-grid numbers; `--quick` for a single
config.

### 4. Support-vector split (exact score)
```
python App2_coreset/eval_sv_split.py --result results/exact/cifar10/result.pt \
    --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt --tol 1e-6
```
Trains (single config, inherited from the checkpoint; mean ± std over seeds) on: full data,
support-vectors `{c>tol}`, non-support-vectors `{c≤tol}`, and **class-wise size-matched** random
subsets for each. Writes `tables/<method>/sv_split_<dataset>.csv`.

## Architecture matching
The fresh net trained on each coreset uses the same architecture as the full-data model; `eval_*`
resolve `feature_dim` from `--feature-dim` → the `--ckpt` args → the `result.pt` config → `128`.
`eval_ckpt.build_model` picks MNISTNet (mnist/fashionmnist), CIFAR10Net (cifar10/cifar100/svhn),
TinyImageNetResNet, ImageNetResNet, or a timm backbone.
