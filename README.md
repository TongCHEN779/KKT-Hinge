# DSV — Boundary scores for data-centric learning

A network trained on a dataset implicitly defines a max-margin classifier (an SVM) in its
penultimate feature space. Each training point gets a **boundary-proximity score** `c_i`. This
repo computes that score two ways and uses it for three data-centric applications, one per folder.

```
DSV/
├── dsv_models.py              # SHARED architectures + build_model() (used by App1 & App2)
├── data/                      # SHARED datasets (downloaded once)
├── checkpoints/               # SHARED trained models
├── results/
│   ├── exact/<dataset>/       # exact QP dual scores  (App1: solve_kkt_qp.py)   -> pruning/unlearning
│   └── proxy/<dataset>/       # graded margin scores  (App1: solve_proxy_score.py) -> coreset selection
├── tables/{exact,proxy}/      # App1 coreset accuracy tables (CSV + LaTeX)
├── curri_history/<score>/<net>/  # App2 per-run history .pkl
├── curri_plots/<score>/<net>/    # App2 comparison plots
├── App1_coreset/              # scoring + coreset selection
├── App2_pruning_curriculum/   # pruned-dataset + curriculum training
├── App3_forget/               # forgettability
└── paper/                     # LaTeX write-up (ICLR)
```

## Two scores

* **exact** (`solve_kkt_qp.py` → `results/exact/`): the exact SVM dual `c_i`. Sparse — ~most
  points are exactly 0 (non-support-vectors), integer-valued. Best for **pruning / unlearning**.
* **proxy** (`solve_proxy_score.py` → `results/proxy/`): a graded margin score, continuous over all
  points. Best for **coreset selection** (spread-based regions like quantile need a graded score).

## The three applications

**App1 — Scoring & coreset selection** (`App1_coreset/`). Train a model, compute the exact and/or
proxy scores, then select coresets by score region and measure how a fresh (architecture-matched)
model trained on each generalises. `train_hinge.py → solve_kkt_qp.py / solve_proxy_score.py →
eval_coreset.py`; `eval_sv_split.py` compares support-vectors vs non-SVs vs random vs full.

**App2 — Pruning + curriculum** (`App2_pruning_curriculum/`). Use the score to **prune** the
training set (a coreset, or a top/mid/bottom chunk), and train with a **curriculum** ordered by
Inception transfer-value scores — DSV decides *which* samples, Inception decides *what order*.
`run_experiments.py` (`6way` / `chunk`), with `--score {exact,proxy}` and `--net {dsv,stvgg}`.

**App3 — Forgettability** (`App3_forget/`). `F(U) = acc(S) − acc(S\U)` read from App2's `chunk`
results (no retraining). `forgettability.py`.

## Shared resources
* **`dsv_models.py`** — one definition of every architecture (`CIFAR10Net`, `MNISTNet`, ResNets,
  timm) + `build_model(dataset)`. App1 and App2 build the **same** nets, so results are
  architecture-matched (App2 can also use the original `stVGG` via `--net stvgg`).
* **`data/`, `checkpoints/`** — shared at the root; App1/App3 symlink them in, App2 reaches them
  via `--data_root`. Datasets download once.

## End-to-end (CIFAR-10)

```bash
# 1) App1: train, score (exact for pruning, proxy for coresets), evaluate coresets
python App1_coreset/train_hinge.py --dataset cifar10 --loss hinge --epochs 40 \
    --feature_dim 128 --save checkpoints/cifar10_hinge.pt
python App1_coreset/solve_kkt_qp.py    --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt --solver OSQP
python App1_coreset/solve_proxy_score.py --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt
python App1_coreset/eval_coreset.py --result results/proxy/cifar10/result.pt --dataset cifar10 \
    --modes rand,top,medium,bottom,quantile --trials 3            # -> tables/proxy/

# 2) App2: pruning × curriculum (exact score, shared net)
cd App2_pruning_curriculum
python run_experiments.py 6way  --dataset cifar10 --score exact --net dsv --epochs 140
python run_experiments.py chunk --dataset cifar10 --score exact --net dsv --epochs 140
cd ..

# 3) App3: forgettability from App2's chunk results
python App3_forget/forgettability.py --dataset cifar10 --results-dir curri_history/exact/dsv_model
```

Each app has its own `README.md` with full details. Supported datasets: `mnist`, `fashionmnist`,
`svhn`, `cifar10`, `cifar100`, `tinyimagenet`, `imagenet`.
