# Inverse SVM Search for Neural Networks

## Overview

A fixed neural network trained with hinge loss implicitly defines an SVM in the
feature space of its penultimate layer φ(x; w_{1:L-1}).  This codebase inverts
that SVM to find **support vectors** x_i and their **dual coefficients** c_i,
given only the frozen network weights.

Three operational modes and two loss formulations are provided, all in a single
unified CLI.

---

## Files

| File | Purpose |
|------|---------|
| `train_hinge.py` | Train MNISTNet / CIFAR10Net with Crammer-Singer multiclass hinge loss |
| `losses.py` | All individual loss functions (KKT + alignment + regularisers) |
| `data_utils.py` | Dataset loading, normalisation, init-pool building |
| `searcher.py` | `InverseSVMSearch` class — core optimisation loop for all modes |
| `visualise.py` | Plotting: support vector grids, loss history, dual coefficients |
| `run_search.py` | Unified CLI entry point |

---

## Modes

### Mode 1 — `synthetic`  (joint x + c optimisation)
Jointly optimise **x_i** and **c_i** with network weights frozen.
Produces synthetic images that are support vectors of the fixed network.
Use this to *understand* the geometry of what the network has learned.

### Mode 2 — `coreset`  (fix x, optimise c only)
Fix **x_i** to a supplied real dataset; optimise **only c_i**.
The samples with the largest c_i are the **support vectors** of the fixed
network on that dataset — a principled coreset / data-pruning method.

---

## Methods

### Method A — `kkt`  (your KKT-stationarity formulation)
Minimises four differentiable relaxations of the SVM KKT conditions:

```
L1   = ‖w_L − Σ_i c_i y_i φ(x_i)‖²             primal weight stationarity
L2   = ‖∇_{w_{1:L-1}} Σ_{ij} c_i c_j y_iy_j⟨φ_i,φ_j⟩‖²   feature stationarity
L3   = Σ_i [c_i (y_i (⟨w_L,φ_i⟩ − b) − 1)]²    complementary slackness
Lreg = ‖x‖² + ‖c‖²                               regularisation
```

### Method B — `alignment`  (authors' method from submit_code.zip)
Uses gradient-weight *alignment* as the stationarity condition:

```
L_primal   = Σ_{i: wrong} λ_i · NLL(f(x_i), y_i)   drives x toward boundary
L_stat     = Σ_j ‖ĝ_j + scale · ŵ_j‖²              gradient ∥ weight
L_tv       = total variation (smoothness prior on x)
L_alpha    = Σ_i ‖x_i‖₂  (magnitude penalty)
L_pixel    = ELU penalty keeping pixels in [0,1]
```

The key insight from the authors: rather than requiring ∇_w L = 0 exactly,
they penalise the angle between ∇_w L and w itself (gradient-weight alignment),
which is a softer, more tractable condition.

---

## Initialisation

Both x_i and c_i can be initialised two ways:

| `--init` | x_i starts from | c_i starts from |
|----------|-----------------|-----------------|
| `gaussian` | N(0.5, σ) | C/2 |
| `data` | class-matched real images | C/2 |

Using `--init data` gives the optimiser a warm start on the image manifold,
which typically accelerates convergence and produces more interpretable results.

---

## Step 1 — Train with hinge loss

```bash
# MNIST  (~5 min CPU)
python train_hinge.py \
    --dataset mnist --epochs 15 --feature_dim 128 \
    --save checkpoints/mnist.pt

# CIFAR-10  (GPU recommended; ~30 min)
python train_hinge.py \
    --dataset cifar10 --epochs 40 --feature_dim 256 \
    --save checkpoints/cifar10.pt
```

---

## Step 2 — Run inverse SVM search

### Synthetic, KKT method, Gaussian init
```bash
python run_search.py \
    --ckpt checkpoints/mnist.pt --dataset mnist \
    --mode synthetic --method kkt \
    --num_support 40 --steps 3000 \
    --init gaussian \
    --out results/synth_kkt/
```

### Synthetic, KKT method, real-data init
```bash
python run_search.py \
    --ckpt checkpoints/mnist.pt --dataset mnist \
    --mode synthetic --method kkt \
    --num_support 40 --steps 3000 \
    --init data --init_pool_size 500 \
    --out results/synth_kkt_datainit/
```

### Synthetic, alignment method (authors'), real-data init
```bash
python run_search.py \
    --ckpt checkpoints/mnist.pt --dataset mnist \
    --mode synthetic --method alignment \
    --num_support 40 --steps 3000 \
    --init data --init_pool_size 500 \
    --temperature 5.0 --tv_scale 1.0 --alpha_scale 1e-5 \
    --out results/synth_align/
```

### Coreset, KKT method (identify SVs in real data)
```bash
python run_search.py \
    --ckpt checkpoints/mnist.pt --dataset mnist \
    --mode coreset --method kkt \
    --coreset_size 200 --steps 2000 \
    --out results/coreset_kkt/
```

### Coreset, alignment method
```bash
python run_search.py \
    --ckpt checkpoints/cifar10.pt --dataset cifar10 \
    --mode coreset --method alignment \
    --coreset_size 500 --steps 2000 \
    --temperature 5.0 --tv_scale 0.0 \
    --out results/coreset_align/
```

---

## Outputs (in `--out` directory)

| File | Content |
|------|---------|
| `support_vectors.png` | Grid of found x_i with c_i values and class labels |
| `loss_history.png` | Semilogy plot of each loss component |
| `dual_coefficients.png` | Bar charts of c_i values (plain + class-coloured) |
| `coreset_top.png` | (coreset mode) Top-k samples by c_i |
| `coreset_c_histogram.png` | (coreset mode) Distribution of all c_i |
| `result.pt` | Saved tensors: x, c, labels + KKT stats |

---

## Using as a library

```python
from train_hinge import MNISTNet
from searcher    import InverseSVMSearch, SearchConfig
from data_utils  import build_init_pool
import torch

# Load pretrained model
model = MNISTNet(feature_dim=128)
model.load_state_dict(torch.load("checkpoints/mnist.pt")["model_state"])

# Build a real-data init pool
pool_x, pool_y = build_init_pool("mnist", pool_size=500)

# ── Mode 1: synthetic, KKT, data init ──────────────────────────────────────
cfg = SearchConfig(
    mode="synthetic", method="kkt",
    num_support=40, num_classes=10, C=1.0,
    init_mode="data", init_x_pool=pool_x, init_x_pool_y=pool_y,
    steps=2000, lambda_L1=1.0, lambda_L2=0.1, lambda_L3=1.0,
)
result = InverseSVMSearch(model, (1, 28, 28), cfg).fit()

# ── Mode 2: coreset, alignment method ──────────────────────────────────────
cfg2 = SearchConfig(
    mode="coreset", method="alignment",
    num_classes=10, C=1.0,
    init_x_pool=pool_x, init_x_pool_y=pool_y,
    steps=2000, temperature=5.0, tv_scale=0.0,
)
result2 = InverseSVMSearch(model, (1, 28, 28), cfg2).fit()

# Support vectors are those with the largest c_i
sv_idx = result2.c.argsort(descending=True)[:20]
print("Top-20 support vector indices:", sv_idx.tolist())
```

---

## Architecture contract

Your model must expose:
- `model.phi(x)`           → feature map (B, D)
- `model.feature_extractor` → nn.Module (w_{1:L-1})
- `model.w_L`              → last-layer weight (K, D)
- `model.classifier`       → nn.Linear(D, K, bias=False)
- `model(x)`               → logits (B, K)  — needed by alignment method

---

## Hyperparameter notes

### KKT method
| Parameter | Range | Effect |
|-----------|-------|--------|
| `lambda_L1` | 0.5–2.0 | Primal stationarity weight |
| `lambda_L2` | 0.01–0.2 | Feature stationarity; expensive — keep small |
| `lambda_L3` | 0.5–2.0 | Complementary slackness tightness |
| `lambda_reg` | 1e-4–1e-2 | Prevents x diverging |

**Tip:** Set `--lambda_L2 0` first to verify L1/L3 converge, then re-enable.

### Alignment method
| Parameter | Range | Effect |
|-----------|-------|--------|
| `temperature` | 1–10 | Softmax temperature; higher = softer targets |
| `stationarity_weight` | 1e-4–1e-2 | Relative weight of grad-alignment term |
| `tv_scale` | 0–10 | Image smoothness; set to 0 for coreset mode |
| `alpha_scale` | 1e-6–1e-4 | Pixel magnitude penalty |
| `grad_scale` | 0.5–2.0 | Scale of weight term in alignment condition |
