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

## Model architecture
Training uses the **shared DSV architectures** in `../dsv_models.py` (the same ones App1 uses):
`CIFAR10Net` for cifar10/cifar100/svhn, `MNISTNet` for mnist/fashion_mnist, `feature_dim=128`.
App2 standardises grayscale to 3 channels (its Inception curriculum needs RGB), so models are
built with `in_channels=3`. This makes App2's pruned-dataset results **architecture-matched** to
App1's coreset results. (The old `Cifar100Net`/stVGG in `models/cifar100_model.py` is unused.)

## Shared folders (outside App2)
Data, DSV scores, and model output are read/written from shared folders at the **DSV root** (one
level above this app), resolved relative to the app so they work from any working directory:

* `--data_root`  → `../data`  (shared `DSV/data`; datasets download here once)
* `--scores_dir` → `../results` (App1's `solve_kkt_qp.py` writes `results/<dataset>/result.pt` here)
* `--output_dir` → `../checkpoints` (shared `DSV/checkpoints`; run models/histories saved here)

DSV score files are auto-resolved for `--dataset`: `<scores_dir>/<dataset>/result.pt`, then
`result_<dataset>.pt`, then `c_qp_<dataset>.npy` (finally the same names inside this app, for
back-compat). Both `.pt` (key `c`) and `.npy` are accepted. Override with the flags above, the
`DSV_DATA_ROOT` / `DSV_SCORES_DIR` env vars, or an explicit `--scores_file`.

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
| `models/cifar100_model.py` | legacy stVGG (no longer used for training) |

## Supported datasets
`mnist`, `fashion_mnist`, `svhn`, `cifar10`, `cifar100`, `imagenet` (ImageNet needs manual download).

## Running experiments

**6-way comparison** — {Full, Random coreset, DSV coreset} × {Vanilla, Curriculum}:

```
python run_experiments.py 6way --dataset cifar10 --optimizer adam --epochs 140 --prune_ratio 0.10
```

**Chunk ablation** — vanilla training, dropping the Top / Middle / Bottom 10% by DSV score:

```
python run_experiments.py chunk --dataset cifar10 --optimizer adam --epochs 140
```

## Configuration flags
* `--dataset`: target dataset (default: cifar10)
* `--optimizer`: adam or sgd (default: adam)
* `--prune_ratio`: fraction of data to drop for the coresets (default: 0.10)
* `--scores_file`: explicit DSV scores file (.pt or .npy); auto-resolved under `--scores_dir` if omitted
* `--data_root`: dataset root (default: `../data`)
* `--scores_dir`: folder holding DSV score files (default: `../results`)
* `--output_dir`: where run models/histories are saved (default: `../checkpoints`)
* `--epochs`, `--batch_size`, `--test_each`, `--repeats`: standard training knobs

## Outputs
1. `.pkl` history files (raw metrics per evaluation step) under `--output_dir`.
2. `.png` comparison plots of test-accuracy curves vs. total training batches.
