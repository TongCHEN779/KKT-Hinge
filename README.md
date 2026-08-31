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
├── prune_history,thres_history/<score>/<net>/  # App1 trained model + per-epoch stats (.pt)
├── prune_plots,thres_plots/<score>/<net>/      # App1 accuracy-vs-epoch curves (.png)
├── App1_pruning/              # pruned-dataset training (no curriculum)
├── App2_coreset/              # scoring + coreset selection
├── App3_forget/               # forgettability
└── paper/                     # LaTeX write-up (ICLR)
```

## Two scores

* **exact** (`solve_kkt_qp.py` → `results/exact/`): the exact SVM dual `c_i`. Sparse — ~most
  points are exactly 0 (non-support-vectors), integer-valued. Best for **pruning / unlearning**.
* **proxy** (`solve_proxy_score.py` → `results/proxy/`): a graded margin score, continuous over all
  points. Best for **coreset selection** (spread-based regions like quantile need a graded score).

## The three applications

**App2 — Scoring & coreset selection** (`App2_coreset/`). Train a model, compute the exact and/or
proxy scores, then select coresets by score region and measure how a fresh (architecture-matched)
model trained on each generalises. `train_hinge.py → solve_kkt_qp.py / solve_proxy_score.py →
eval_coreset.py`; `eval_sv_split.py` compares support-vectors vs non-SVs vs random vs full.

**App1 — Pruning for downstream training** (`App1_pruning/`). Use the score to **prune**
the training set (a threshold pool, or a top/mid/bottom chunk) and train **normally** on it with
`train_hinge.train_subset` (no curriculum), comparing against the full set. Each run saves
the trained model + per-epoch stats and an accuracy curve. `run_experiments.py` (`3way` / `chunk`),
with `--score {exact,proxy}` and
`--net {dsv,resnet_scratch,resnet_finetune}` (the App1 score source).

**App3 — Forgettability** (`App3_forget/`). `F(U) = acc(S) − acc(S\U)` read from App2's `chunk`
results (no retraining). `forgettability.py`.

## Shared resources
* **`dsv_models.py`** — one definition of every architecture (`CIFAR10Net`, `MNISTNet`, ResNets,
  timm) + `build_model(dataset)`. App1 and App2 build the **same** nets, so results are
  architecture-matched.
* **`data_utils.py`** — one shared data module: App1 uses its tensor/DataLoader loaders, App2 uses
  `UniversalDataset` (the NHWC array adapter) — both from this single file.
* **`data/`, `checkpoints/`** — shared at the root; App1/App3 symlink them in, App2 reaches them
  via `--data_root`. Datasets download once.

## End-to-end (CIFAR-10)

```bash
# 1) App1: train, score (exact for pruning, proxy for coresets), evaluate coresets
python App2_coreset/train_hinge.py --dataset cifar10 --loss hinge --epochs 40 \
    --feature_dim 128 --save checkpoints/cifar10_hinge.pt
python App2_coreset/solve_kkt_qp.py    --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt --solver OSQP
python App2_coreset/solve_proxy_score.py --dataset cifar10 --ckpt checkpoints/cifar10_hinge.pt
python App2_coreset/eval_coreset.py --result results/proxy/cifar10/result.pt --dataset cifar10 \
    --modes rand,top,medium,bottom,quantile --trials 3            # -> tables/proxy/

# 2) App2: prune then train normally (exact score, shared net)
cd App1_pruning
python run_experiments.py chunk --dataset cifar10 --score exact --net dsv --threshold 0.1,0.3,0.5 --epochs 40
python run_experiments.py 3way  --dataset cifar10 --score exact --net dsv --epochs 40
cd ..

# 3) App3: forgettability from App2's chunk results
python App3_forget/forgettability.py --dataset cifar10 --results-dir thres_history/exact/dsv_model
```

Each app has its own `README.md` with full details. Supported datasets: `mnist`, `fashionmnist`,
`svhn`, `cifar10`, `cifar100`, `tinyimagenet`, `imagenet`.
