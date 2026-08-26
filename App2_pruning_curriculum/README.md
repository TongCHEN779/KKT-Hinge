# App2 — Pruning & Curriculum Learning

Tests how **data pruning** and **curriculum learning** affect training, driven by the DSV
boundary scores from App1. Everything runs through one CLI: `run_experiments.py`.

## How it works (two stages)

1. **DSV score → which samples to keep (pruning).** `run_experiments.py` reads the DSV `c`
   scores and, per class, selects a balanced coreset (`get_balanced_dsv_coreset_indices`) or
   drops a 10% chunk (`get_dsv_chunk_indices`). The chosen indices become the pruned training
   set by patching the data loader (`apply_coreset_patch`).
2. **Inception score → the order to present them (curriculum).** Each run trains with
   `order="inception"`: `main_train_networks.load_order` computes Inception transfer-value SVM
   scores and ranks samples easy→hard, remapped onto the pruned subset. With
   `curriculum="curriculum"` the batches are paced easy→hard along that order; with
   `curriculum="vanilla"` the order is ignored (random batches).

So **DSV decides membership, Inception decides sequence** — the two scores compose cleanly.

## Model architecture (`--net`)
* `--net dsv` (default) — the **shared DSV architectures** in `../dsv_models.py` (same as App1):
  `CIFAR10Net` for cifar10/cifar100/svhn, `MNISTNet` for mnist/fashion_mnist, `feature_dim=128`,
  `in_channels=3`. Makes App2's results **architecture-matched** to App1's coresets.
* `--net stvgg` — the original `Cifar100Net` (small VGG) in `models/cifar100_model.py`; its
  classifier auto-sizes to the input resolution, so it runs on 28×28 and 32×32 datasets.

Curriculum helps the weaker stVGG more than the stronger CIFAR10Net — expect the two nets to tell
different curriculum/pruning stories (a genuine, regime-dependent effect).

## Shared folders (outside App2)
Data, scores, and outputs live at the **DSV root**, resolved relative to the app (work from any cwd):

* `--data_root`  → `../data`  (shared `DSV/data`; datasets download here once)
* `--score {exact,proxy}` → picks the score root `../results/<score>/<dataset>/result.pt`
  (`--scores_dir` overrides explicitly)
* `--history_dir` → `../curri_history/<score>/<net>` (per-run `.pkl` histories)
* `--plots_dir`   → `../curri_plots/<score>/<net>` (comparison `.png`s)

`<net>` is `stVGG` or `dsv_model`, so every (score × net) setting writes to its own folder and
never overwrites another. Score files are auto-resolved for `--dataset` (`.pt` with key `c`, or
`.npy`); override with `--scores_file` or the `DSV_DATA_ROOT` / `DSV_SCORES_DIR` env vars.

## Files

| File | Role |
|------|------|
| `run_experiments.py` | CLI entry: builds coreset/chunk indices from DSV scores, patches the loader, runs, plots |
| `main_train_networks.py` | Training engine (`run_expriment`): model build, curriculum order, train loop |
| `train_pytorch_model.py` | Batch-level train/eval/predict (NHWC→NCHW, CrossEntropy) |
| `../dsv_models.py` | **Shared** architectures + `build_model()` (used by App1 and App2) |
| `ModelLib.py` | model-factory base class |
| `transfer_learning.py` | Inception transfer-value features → SVM scores → easy/hard ranking |
| `models/inception.py`, `cache.py`, `download.py` | Inception backbone + transfer-value cache/download |
| `classic_nets_imagenet.py` | torchvision backbones (vgg/resnet/inception) |
| `datasets/standardized_datasets.py` | `UniversalDataset` wrapper (unifies datasets, 3-channel) |
| `models/cifar100_model.py` | stVGG (`Cifar100Net`), used when `--net stvgg` |

## Supported datasets
`mnist`, `fashion_mnist`, `svhn`, `cifar10`, `cifar100`, `imagenet` (ImageNet needs manual download).

## Running experiments

**6-way comparison** — {Full, Random coreset, DSV coreset} × {Vanilla, Curriculum}:

```
python run_experiments.py 6way --dataset cifar10 --score exact --net dsv --epochs 140 --prune_ratio 0.10
```

**Chunk ablation** — vanilla training, dropping the Top / Middle / Bottom 10% by DSV score:

```
python run_experiments.py chunk --dataset cifar10 --score exact --net stvgg --epochs 140
```

## Configuration flags
* `--dataset`: target dataset (default: cifar10)
* `--score`: `exact` or `proxy` score root under `../results` (default: exact)
* `--net`: `dsv` (shared App1 net) or `stvgg` (default: dsv)
* `--optimizer`: adam or sgd (default: adam)
* `--prune_ratio`: fraction of data to drop for the coresets (default: 0.10)
* `--scores_file` / `--scores_dir` / `--data_root` / `--history_dir` / `--plots_dir`: path overrides
* `--epochs`, `--batch_size`, `--test_each`, `--repeats`: standard training knobs

## Outputs (per score × net)
1. `.pkl` history files under `../curri_history/<score>/<net>/`.
2. `.png` comparison plots under `../curri_plots/<score>/<net>/`. The plot shows a **zoomed**
   view (eval-steps `[300:600]`, set by `ZOOM_LO`/`ZOOM_HI` in `run_experiments.py`).
