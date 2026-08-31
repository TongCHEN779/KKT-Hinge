# App1 — Pruning for Downstream Training

Tests how **data pruning** by the DSV boundary scores (from App2) affects normal training. There is
**no curriculum learning** — each pruned pool is trained straight through with App2's `train_hinge`.
Everything runs through one CLI: `run_experiments.py`.

## How it works

1. **DSV score → which samples to keep (pruning).** `run_experiments.py` reads the DSV `c` scores
   and builds an index set: a threshold pool (`keep score<=eps`) or a top/middle/bottom 10% chunk.
2. **Train normally on the pruned pool.** For each config it calls `train_hinge.train_subset`
   (App2) — standard epochs on the **shared DSV net** (`build_model`, `../dsv_models.py`), on the
   native `../data_utils.py` data restricted to the kept indices — and records per-epoch
   train/test accuracy.

Each run saves `{model_state, history, config, indices}` as a `.pt`, and the **test-accuracy vs
epoch** curve is plotted.

## Experiments

**`chunk`** (run first) — the ablation used to choose the threshold. Either a `--threshold` eps
sweep (Full + one `keep score<=eps` pool per eps) or a top/middle/bottom 10% chunk removal. Writes
to `thres_history` / `thres_plots`.

```
python run_experiments.py chunk --dataset cifar10 --score exact --net dsv --threshold 0.1,0.3,0.5 --epochs 40
```

**`3way`** — Full vs Random vs DSV-threshold pruning, with `eps` auto-selected as the
best-performing threshold from the chunk results (peak test accuracy). Writes to
`prune_history` / `prune_plots`.

```
python run_experiments.py 3way --dataset cifar10 --score exact --net dsv --epochs 40
```

## Two independent axes: `--score_net` and `--net`
* **`--score_net`** — which model computed the DSV **scores** you prune by (default `dsv`):
  * `dsv` → `results/<score>/<dataset>/` (from `<ds>_ce.pt`)
  * `resnet_scratch` → `results/<score>/<dataset>_res/` (raw ResNet-18)
  * `resnet_finetune` → `results/<score>/<dataset>_finetune/` (fine-tuned ResNet-18)
* **`--net`** — which model to **train** on the pruned pool (default `dsv`):
  * `dsv` → the from-scratch DSV net (`build_model`, native pipeline)
  * `resnet_scratch` → raw (random-init) timm ResNet-18 (224px/ImageNet pipeline)
  * `resnet_finetune` → ImageNet-pretrained timm ResNet-18

The two are independent, so you can mix any score source with any training model.

## Shared folders (outside App1, at the DSV root)
* `--data_root`  → `../data`  (shared `DSV/data`)
* `--score {exact,proxy}` combined with `--score_net` names the score folder:
  `exact` / `proxy` (dsv), `exact_res` / `proxy_res` (resnet_scratch),
  `exact_finetune` / `proxy_finetune` (resnet_finetune).
* history → `{prune,thres}_history/<score-folder>/<net>/<name>.pt`  (model + per-epoch stats)
* plots   → `{prune,thres}_plots/<score-folder>/<net>/comparison_<dataset>_<exp>.png`  (accuracy curve)

e.g. `--score exact --score_net resnet_scratch --net dsv` → `prune_history/exact_res/dsv_model/`.
The training `<net>` subfolder (`dsv_model` / `resnet_scratch` / `resnet_finetune`) keeps every
(score × score_net × net) combination in its own folder.

## Files

| File | Role |
|------|------|
| `run_experiments.py` | the whole app: build pruned indices, train via `train_hinge`, save model+stats, plot accuracy |
| `../App2_coreset/train_hinge.py` | `train_subset()` — trains the DSV net on a subset (shared with App2) |
| `../dsv_models.py` | **Shared** architectures + `build_model()` |
| `../data_utils.py` | **Shared** data loaders (`load_dataset`, `get_num_classes`) |

## Supported datasets
`mnist`, `fashion_mnist`, `svhn`, `cifar10`, `cifar100`, `tinyimagenet`, `imagenet`
(TinyImageNet/ImageNet need one-time preparation; see App2).

## Configuration flags
* `--dataset`, `--score {exact,proxy}`
* `--score_net {dsv,resnet_scratch,resnet_finetune}` — score source (default dsv)
* `--net {dsv,resnet_scratch,resnet_finetune}` — model to train (default dsv)
* `--epochs` (default 40), `--batch_size` (128), `--lr` (1e-3), `--loss {ce,hinge,ce_ls,focal}`, `--seed`
* `--threshold` — comma list of eps for the `chunk` sweep
* `--scores_file` / `--scores_dir` / `--data_root` / `--history_dir` / `--plots_dir` — path overrides

Keep `--score`, `--score_net`, and `--net` the same between a `chunk` run and its `3way` run — 3way
reads the matching `thres_history/<score-folder>/<net>/` to pick eps.
