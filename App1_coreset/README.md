# App1 — Coreset selection by boundary scores

## Overview

A neural network trained on a dataset implicitly defines a max-margin classifier
(an SVM) in the feature space of its penultimate layer φ(x).  Each training point
gets a **dual coefficient** `c_i` — its boundary-proximity score: large near the
decision margin (the support vectors), zero deep in the class interior.

This pipeline (1) trains a model, (2) solves the **exact** SVM dual to get `c_i`
for every training point, and (3) uses those scores to select **coresets** and
measures how well a fresh model trained on each coreset generalises.

---

## Files

| File | Purpose |
|------|---------|
| `../dsv_models.py` | **Shared** model architectures + `build_model()` (at the DSV root; used by App1 **and** App2) |
| `train_hinge.py`  | Train a model (hinge / CE / label-smoothed CE / focal) on any supported dataset → checkpoint |
| `data_utils.py`   | Dataset loading, normalisation stats, num-classes, input shapes |
| `eval_ckpt.py`    | Load a checkpoint and rebuild the right architecture per dataset (`.phi(x)` interface) |
| `solve_kkt_qp.py` | Solve the exact QP dual → per-point scores `c_i`, saved as a `result.pt` |
| `eval_coreset.py` | `result.pt` → select coreset → train fresh model → clean-test-accuracy table |

Shared `data/` and `checkpoints/` live one level up (`../data`, `../checkpoints`)
and are symlinked into this folder, so the default paths resolve when you **run
from the DSV root**.

Supported datasets: `mnist`, `fashionmnist`, `cifar10`, `cifar100`, `svhn`,
`tinyimagenet`, `imagenet`.

---

## Step 1 — Train a model

```bash
# MNIST (fast on CPU)
python App1_coreset/train_hinge.py --dataset mnist --loss ce \
    --epochs 15 --feature_dim 128 --save checkpoints/mnist_ce.pt

# CIFAR-10 (GPU recommended)
python App1_coreset/train_hinge.py --dataset cifar10 --loss hinge \
    --epochs 40 --feature_dim 128 --save checkpoints/cifar10_hinge.pt
```

Loss options: `--loss {hinge, ce, ce_ls, focal}`.  For larger datasets you can
fine-tune a pretrained backbone with `--pretrained --arch resnet18`.  Checkpoints
store `{model_state, args, epoch, best_acc}`.

---

## Step 2 — Solve exact boundary scores `c_i`

Straight from the dataset + checkpoint (no intermediate file needed):

```bash
python App1_coreset/solve_kkt_qp.py --dataset mnist \
    --ckpt checkpoints/mnist_ce.pt --solver OSQP
```

The score is the dual of the network's implicit SVM, solved on the features φ(x)
(not raw pixels), so a trained checkpoint is required.  Outputs land in
`results/<dataset>/` by default:

| File | Content |
|------|---------|
| `result.pt` | keys `x` / `labels` / `c` (= exact `c_i`) / `config` — the scored pool |
| `c_qp.npy`  | raw score vector, aligned to the pool order (`== result.pt["c"]`) |
| `c_qp_hist.png` | histogram of the scores |

Other input modes:

```bash
# your own precomputed features (recommended for imagenet-scale)
python App1_coreset/solve_kkt_qp.py --features phi.npy --labels y.npy --balanced --solver OSQP
# from an existing result.pt
python App1_coreset/solve_kkt_qp.py --result results/mnist/result.pt --solver OSQP
```

Tip: add `--balanced` for many-class one-vs-rest (e.g. cifar100); lower
`--phi-batch` for large inputs.

---

## Step 3 — Select a coreset, train, evaluate

One command goes from `result.pt` to the full (mode × k) accuracy table:

```bash
python App1_coreset/eval_coreset.py --result results/mnist/result.pt --dataset mnist \
    --k 1,10,50 --modes rand,top,medium,bottom,even,quantile
```

For each selection mode and each budget `k` (images per class) it selects a
balanced coreset by `c_i`, trains a **fresh** model, and reports clean test
accuracy.  It writes a CSV, and a LaTeX table with `--latex out.tex`.

**Selection modes** (per class, over points sorted by score):

| Mode | Keeps |
|------|-------|
| `rand`     | random k per class (baseline; averaged over `--trials` seeds) |
| `top`      | highest `c` — closest to the margin (support vectors) |
| `bottom`   | lowest `c` — deep interior |
| `medium`   | middle of the `c` distribution |
| `even`     | ⅓ top + ⅓ middle + ⅓ bottom |
| `quantile` | k points at evenly spaced **ranks** of `c` (uniform in the CDF) |
| `uniform`  | k points at evenly spaced **values** of `c` in `[c_min, c_max]` |

Each cell is the best clean test accuracy over a small hyperparameter grid
(lr × batch × weight-decay × epochs); pass `--quick` for a single fast config.

**Matching the full-dataset architecture.**  The fresh net trained on each coreset
must match the net the full dataset used, or the comparison is confounded by
capacity.  `eval_coreset.py` resolves `feature_dim` as: explicit `--feature-dim`
→ the `--ckpt` checkpoint's saved value → the `result.pt` config → `128`
(`train_hinge.py`'s default).  Pass the full-data checkpoint for an exact match:

```bash
python App1_coreset/eval_coreset.py --result results/cifar10/result.pt \
    --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt
```

---

## Architecture contract

Every model exposes:

- `model.phi(x)`     → feature map `(B, D)`
- `model.classifier` → `nn.Linear(D, K, bias=False)`
- `model.w_L`        → last-layer weight `(K, D)`
- `model(x)`         → logits `(B, K)`

`eval_ckpt.build_model(dataset)` returns the right one per dataset (MNISTNet for
mnist/fashionmnist, CIFAR10Net for cifar10/cifar100/svhn, TinyImageNetResNet,
ImageNetResNet, or a timm backbone for `--pretrained`).

---

## End-to-end example (CIFAR-10, from the DSV root)

```bash
python App1_coreset/train_hinge.py --dataset cifar10 --loss hinge \
    --epochs 40 --feature_dim 128 --save checkpoints/cifar10_hinge.pt
python App1_coreset/solve_kkt_qp.py --dataset cifar10 \
    --ckpt checkpoints/cifar10_hinge.pt --solver OSQP        # -> results/cifar10/result.pt
python App1_coreset/eval_coreset.py --result results/cifar10/result.pt \
    --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt --latex cifar10_table.tex
```
