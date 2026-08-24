# DSV — Boundary scores for data-centric learning

A neural network trained on a dataset implicitly defines a max-margin classifier (an SVM) in the
feature space of its penultimate layer. Each training point gets a **boundary-proximity score**
`c_i` — its SVM dual coefficient: large near the decision margin (support vectors), zero deep in
the class interior. This repo computes that score and uses it for three data-centric
applications, one per app folder.

```
DSV/
├── dsv_models.py          # SHARED network architectures + build_model() (used by App1 & App2)
├── data/                  # SHARED datasets (downloaded once)
├── checkpoints/           # SHARED trained models + experiment outputs
├── results/               # SHARED score files: results/<dataset>/result.pt  (from App1)
├── App1_coreset/          # score computation + coreset selection
├── App2_pruning_curriculum/  # pruned-dataset + curriculum training
├── App3_forget/           # forgettability / unlearning
└── paper/                 # LaTeX write-up (ICLR)
```

## The three applications

**App1 — Coreset selection** (`App1_coreset/`).
Trains a model, solves the **exact QP dual** to get `c_i` for every training point, then selects
coresets by the score and measures how well a fresh model trained on each coreset generalises.
Produces the score file `results/<dataset>/result.pt` that the other apps consume.
`train_hinge.py → solve_kkt_qp.py → eval_coreset.py`.

**App2 — Pruning + curriculum** (`App2_pruning_curriculum/`).
Uses the DSV score to **prune** the training set (drop a coreset/chunk), then trains with a
**curriculum** ordered by Inception transfer-value scores. DSV decides *which* samples, Inception
decides *what order*. `run_experiments.py` (`6way` / `chunk`).

**App3 — Forgettability** (`App3_forget/`).
Measures how hard a subset is to unlearn as the accuracy gap `F(U) = acc(S) − acc(S\U)`, by
**reading App2's `chunk` results** (no retraining). `forgettability.py`.

## Shared resources

* **`dsv_models.py`** — one definition of every architecture (`CIFAR10Net`, `MNISTNet`,
  ResNets, timm) plus `build_model(dataset)`. App1 and App2 build the **same** networks from it,
  so their results are architecture-matched.
* **`data/`, `checkpoints/`, `results/`** — shared folders at this root. App1 and App3 read
  `data/` and `checkpoints/` (symlinked into their folders); App2 reads them via `--data_root` /
  `--scores_dir` / `--output_dir` flags (defaulting here). Datasets download once; score files
  live in `results/<dataset>/`.

## End-to-end (CIFAR-10)

```bash
# 1) App1: train a model, compute exact scores, evaluate coresets
python App1_coreset/train_hinge.py --dataset cifar10 --loss hinge \
    --epochs 40 --feature_dim 128 --save checkpoints/cifar10_hinge.pt
python App1_coreset/solve_kkt_qp.py --dataset cifar10 \
    --ckpt checkpoints/cifar10_hinge.pt --solver OSQP        # -> results/cifar10/result.pt
python App1_coreset/eval_coreset.py --result results/cifar10/result.pt \
    --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt

# 2) App2: pruning × curriculum, driven by the DSV scores
cd App2_pruning_curriculum
python run_experiments.py 6way  --dataset cifar10 --epochs 140 --prune_ratio 0.10
python run_experiments.py chunk --dataset cifar10 --epochs 140
cd ..

# 3) App3: forgettability from App2's chunk results
python App3_forget/forgettability.py --dataset cifar10
```

Each app has its own `README.md` with full details. Supported datasets: `mnist`, `fashionmnist`,
`svhn`, `cifar10`, `cifar100`, `tinyimagenet`, `imagenet`.
