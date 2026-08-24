# Pruning & Curriculum Learning Experiments

This repository contains a PyTorch framework for testing how data pruning and curriculum learning affect model training. All experiments are run through a single CLI: `run_experiments.py`.

## Setup
Ensure your required dependencies (torch, torchvision, numpy, matplotlib, scikit-learn) are installed. Pre-computed DSV score files (e.g., `result_cifar10.pt`, `result_mnist.pt`) must be placed in the root directory.

## Supported Datasets
The framework natively supports and automatically scales to: `mnist`, `fashion_mnist`, `svhn`, `cifar10`, `cifar100`, and `imagenet` (ImageNet requires prior manual download).

## Running Experiments

### 1. 6-Way Comparison (6way)
Tests all combinations of data subsets (Full, Random Coreset, DSV Coreset) against training styles (Vanilla, Curriculum).

`python run_experiments.py 6way --dataset cifar10 --optimizer adam --epochs 140 --prune_ratio 0.10`

### 2. DSV Chunk Ablation (chunk)
Uses strictly Vanilla training to study which data matters most by dropping 10% chunks based on DSV scores (Top, Middle, Bottom) compared to the full dataset.

`python run_experiments.py chunk --dataset cifar10 --optimizer adam --epochs 140`

## Configuration Flags
Customize your runs by appending these optional arguments:
* `--dataset`: Target dataset (default: cifar10)
* `--optimizer`: adam or sgd (default: adam)
* `--prune_ratio`: Fraction of data to drop for the coresets (default: 0.10 for 10% pruning)
* `--scores_file`: Path to the DSV scores tensor (default: result_cifar10.pt)
* `--test_each`: Evaluate test accuracy every X batches (default: 50)
* `--repeats`: Number of times to run and average the results (default: 1)

## Outputs
The script automatically saves:
1. `.pkl` history files containing raw metrics for every evaluation step.
2. `.png` comparison plots showing the test accuracy curves aligned by absolute training batches.