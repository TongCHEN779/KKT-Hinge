"""
adversarial.py
==============
Shared utilities for adversarial robustness experiments:

  * `pgd_attack`  — std L∞ Projected Gradient Descent (Madry et al.) in
                    pixel space.  Used by both `train_hinge.py --adv_train`
                    (for adversarial training) and `sweep_eval.py --robust_eval`
                    (for robust-accuracy evaluation).
  * `margin_proxy_loss` — differentiable c-style margin regulariser computed
                    from logits + true labels.  Used by `train_hinge.py
                    --margin_reg` to train std networks with an
                    inverse-SVM margin penalty.
  * `DATASET_STATS`  — per-dataset (mean, std) tensors so PGD can operate in
                    pixel space even though our dataloaders return normalised
                    tensors.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation handling
# ─────────────────────────────────────────────────────────────────────────────

DATASET_STATS = {
    "mnist":   {
        "mean":  (0.1307,),
        "std":   (0.3081,),
        "shape": (1, 1, 1),       # (C, 1, 1) for broadcasting
    },
    "cifar10": {
        "mean":  (0.4914, 0.4822, 0.4465),
        "std":   (0.2470, 0.2435, 0.2616),
        "shape": (3, 1, 1),
    },
}


def _stats_tensors(dataset: str, device, dtype=torch.float32):
    s = DATASET_STATS[dataset]
    mean = torch.tensor(s["mean"], device=device, dtype=dtype).view(*s["shape"])
    std  = torch.tensor(s["std"],  device=device, dtype=dtype).view(*s["shape"])
    return mean, std


# ─────────────────────────────────────────────────────────────────────────────
# PGD attack (L∞)
# ─────────────────────────────────────────────────────────────────────────────

def pgd_attack(model: nn.Module,
                x_norm: torch.Tensor,
                y: torch.Tensor,
                dataset: str,
                eps: float       = 8.0 / 255,
                alpha: float     = 2.0 / 255,
                steps: int       = 20,
                random_start: bool = True,
                ) -> torch.Tensor:
    """
    Standard L∞ PGD adversary in PIXEL space.

    The dataloader gives us already-normalised inputs `x_norm`; we
    de-normalise to get pixel-space `x_pix ∈ [0, 1]`, run K steps of
        x_pix ← clip( x_pix + α · sign(∇_{x_pix} L) , x_pix_0 ± ε, [0, 1] )
    and re-normalise before returning so the result drops in to the
    model's expected input distribution.

    Default ε = 8/255 (the CIFAR-10 std); for MNIST one usually
    uses ε = 0.3 in pixel space.

    Returns adversarially-perturbed `x_norm` (same shape, normalised).
    """
    if dataset not in DATASET_STATS:
        raise ValueError(f"Unknown dataset {dataset!r} — add it to DATASET_STATS")
    mean, std = _stats_tensors(dataset, x_norm.device, x_norm.dtype)

    # Denormalise into pixel space [0, 1]
    x_pix    = (x_norm * std + mean).clamp(0.0, 1.0)
    x_pix_0  = x_pix.detach().clone()

    if random_start:
        delta = torch.empty_like(x_pix).uniform_(-eps, eps)
        x_pix = (x_pix + delta).clamp(0.0, 1.0)

    was_training = model.training
    model.eval()

    for _ in range(steps):
        x_pix.requires_grad_(True)
        x_adv_norm = (x_pix - mean) / std
        logits     = model(x_adv_norm)
        loss       = F.cross_entropy(logits, y)
        grad       = torch.autograd.grad(loss, x_pix, retain_graph=False)[0]
        with torch.no_grad():
            x_pix = x_pix.detach() + alpha * grad.sign()
            x_pix = torch.max(torch.min(x_pix, x_pix_0 + eps), x_pix_0 - eps)
            x_pix = x_pix.clamp(0.0, 1.0)

    if was_training:
        model.train()
    return ((x_pix - mean) / std).detach()


@torch.no_grad()
def robust_accuracy(model: nn.Module,
                     loader,
                     dataset: str,
                     device,
                     eps: float   = 8.0 / 255,
                     alpha: float = 2.0 / 255,
                     steps: int   = 20,
                     ) -> tuple[float, float]:
    """
    Run PGD on every batch and report (clean_acc, robust_acc).
    Uses `torch.enable_grad` internally for the attack but switches
    back to no_grad for the actual accuracy computation.
    """
    model.eval()
    n_clean = n_robust = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        with torch.no_grad():
            n_clean += (model(xb).argmax(1) == yb).sum().item()
        with torch.enable_grad():
            xb_adv = pgd_attack(model, xb, yb, dataset,
                                 eps=eps, alpha=alpha, steps=steps)
        n_robust += (model(xb_adv).argmax(1) == yb).sum().item()
        total    += xb.size(0)
    return (n_clean / max(total, 1),
            n_robust / max(total, 1))


# ─────────────────────────────────────────────────────────────────────────────
# AutoAttack (Croce & Hein 2020) — the gold-std adversarial evaluation
# ─────────────────────────────────────────────────────────────────────────────

class _PixelSpaceWrapper(nn.Module):
    """
    Wraps a model that expects normalised inputs so it accepts inputs in
    pixel space [0, 1].  AutoAttack operates in pixel space; we have to
    do the normalisation inside the model for the attack to be applied
    with the correct ε scale.
    """
    def __init__(self, base: nn.Module, dataset: str):
        super().__init__()
        self.base = base
        mean, std = _stats_tensors(
            dataset, next(base.parameters()).device, torch.float32)
        # Register as buffers so they move with .to(device).
        self.register_buffer("_mean", mean)
        self.register_buffer("_std",  std)

    def forward(self, x_pix: torch.Tensor) -> torch.Tensor:
        return self.base((x_pix - self._mean) / self._std)


def autoattack_accuracy(model: nn.Module,
                         loader,
                         dataset: str,
                         device,
                         eps: float       = 8.0 / 255,
                         version: str     = "std",
                         batch_size: int  = 256,
                         verbose: bool    = False,
                         ) -> float:
    """
    Evaluate `model` under AutoAttack (Croce & Hein 2020) at L∞ budget
    `eps` (in PIXEL space; the std is 8/255 for CIFAR-10, 0.3 for
    MNIST).  AutoAttack ensembles four diverse attacks (APGD-CE, APGD-DLR,
    FAB, Square) and is the de-facto gold std because it is
    hard to fool with gradient masking — a common failure mode of
    plain-PGD-evaluated defences.

    AutoAttack operates in pixel space, so this function:
      1. Wraps `model` to internally renormalise pixel-space inputs.
      2. De-normalises the test loader's batches.
      3. Calls AutoAttack on the wrapped model.
      4. Returns the post-attack accuracy.

    `version` can be:
      "std" — the full APGD-CE + APGD-DLR + FAB + Square ensemble.
                   Slowest but most authoritative.
      "rand"     — random-restart APGD versions; faster, slightly weaker.
      "plus"     — extended ensemble; even more thorough.

    Requires the `autoattack` PyPI package.  Install with:
        pip install autoattack
    """
    try:
        from autoattack import AutoAttack
    except ImportError as e:
        raise RuntimeError(
            "AutoAttack is not installed.  Install it with\n"
            "    pip install autoattack\n"
            "or see https://github.com/fra31/auto-attack"
        ) from e

    if dataset not in DATASET_STATS:
        raise ValueError(f"Unknown dataset {dataset!r} — add it to DATASET_STATS")

    model.eval()
    px_model = _PixelSpaceWrapper(model, dataset).to(device).eval()
    mean, std = _stats_tensors(dataset, device, torch.float32)

    # Materialise the whole test set in pixel space (AutoAttack wants
    # one big tensor, not a loader).  Manageable for MNIST / CIFAR-10
    # at evaluation time (~50 MB and ~600 MB respectively).
    xs_pix, ys = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        xs_pix.append((xb * std + mean).clamp(0.0, 1.0))
        ys.append(yb.to(device))
    x_pix = torch.cat(xs_pix)
    y     = torch.cat(ys)

    adversary = AutoAttack(px_model, norm="Linf", eps=eps,
                            version=version, verbose=verbose)
    x_adv_raw = adversary.run_standard_evaluation(x_pix, y, bs=batch_size)

    # Different AutoAttack builds return different shapes:
    #   • fra31/auto-attack (canonical): a Tensor of shape (N, C, H, W).
    #   • some forks: (x_adv, robust_acc) or (x_adv, y_pred) — adv. first.
    #   • some forks: (x_orig, x_adv)                       — clean first.
    # Picking the wrong element silently returns the CLEAN inputs as if
    # they were adversarial, producing a robust-acc reading that equals
    # clean-acc exactly.  Pick the shape-matching tensor that DIFFERS
    # from x_pix (the actual perturbation); fall back to the first match.
    def _pick_x_adv(raw, x_clean: torch.Tensor) -> torch.Tensor:
        if isinstance(raw, torch.Tensor):
            return raw
        if isinstance(raw, (tuple, list)):
            cands = [e for e in raw
                     if isinstance(e, torch.Tensor)
                     and e.shape == x_clean.shape]
            if not cands:
                raise RuntimeError(
                    f"AutoAttack returned {type(raw).__name__} containing "
                    f"no tensor matching x_pix.shape={tuple(x_clean.shape)}. "
                    f"Element types: {[type(e).__name__ for e in raw]}.  "
                    f"Install the canonical version with\n"
                    f"    pip install git+https://github.com/fra31/auto-attack")
            for c in cands:
                if not torch.allclose(c, x_clean, atol=1e-7):
                    return c
            # All candidates equal the clean inputs — return one anyway;
            # caller emits a warning below.
            return cands[0]
        raise RuntimeError(
            f"Unexpected AutoAttack return type: {type(raw).__name__}")

    x_adv = _pick_x_adv(x_adv_raw, x_pix)

    # Sanity check: if x_adv ≈ x_pix, no perturbation was actually applied.
    # This catches the silent failure mode where robust-acc == clean-acc.
    if torch.allclose(x_adv, x_pix, atol=1e-7):
        print("  WARNING: AutoAttack returned unperturbed inputs "
              "(x_adv ≈ x_pix).  Reported robust accuracy will match "
              "clean accuracy.  This is usually an autoattack-version "
              "incompatibility — install the canonical build with\n"
              "      pip install git+https://github.com/fra31/auto-attack")

    with torch.no_grad():
        correct = (px_model(x_adv).argmax(1) == y).sum().item()
    return correct / max(y.size(0), 1)


# ─────────────────────────────────────────────────────────────────────────────
# c-style margin regulariser (Direction 1)
# ─────────────────────────────────────────────────────────────────────────────

def lipschitz_margin_loss(model: nn.Module,
                            x: torch.Tensor,
                            y: torch.Tensor,
                            target_margin: float = 8.0 / 255,
                            mode: str = "hinge_l1",
                            ) -> torch.Tensor:
    """
    Input-space-Lipschitz-normalised margin regulariser.  Designed to
    avoid the gradient-masking failure of the raw margin regulariser by
    constraining the INPUT-space margin (which determines adversarial
    robustness) rather than the OUTPUT-space (logit) margin.

    For each sample compute the local Lipschitz constant of the
    pair-margin function:
        L_i = ‖ ∇_x ( f_{y_i}(x) − f_{k*_i}(x) ) ‖_2,
    where k*_i = argmax_{k≠y_i} f_k(x_i).  The input-space margin is
    approximately
        m_in(x_i) ≈ ( f_{y_i}(x_i) − f_{k*_i}(x_i) ) / L_i,
    which we drive above the target via the chosen ReLU penalty.

    With this normalisation, the network CANNOT cheat by inflating
    logits — scaling f by a constant scales both the numerator and L_i
    by the same constant, leaving the ratio (= the actual input margin)
    unchanged.  This is what makes the loss robust against gradient-
    masking attacks.

    `target_margin` here is the desired INPUT-SPACE margin (typically
    set to the attack budget ε, e.g. 8/255 for CIFAR-10 L∞).

    Cost: one extra forward + backward pass per call (the autograd.grad
    that computes the Lipschitz estimate), with `create_graph=True` so
    the loss remains differentiable wrt model parameters.
    """
    if mode not in ("hinge", "hinge_l1", "hinge_sq", "hinge_normalized"):
        raise ValueError(f"mode must be hinge_l1 / hinge_sq / "
                          f"hinge_normalized / hinge, got {mode!r}")

    x_in = x.detach().requires_grad_(True)
    logits = model(x_in)
    f_y    = logits.gather(1, y.unsqueeze(1)).squeeze(1)
    masked = logits.scatter(1, y.unsqueeze(1), float("-inf"))
    f_runner = masked.max(dim=1).values
    m_out  = f_y - f_runner                                     # (B,)

    # Local Lipschitz: ‖∇_x m_out(x)‖_2 per sample.
    grad = torch.autograd.grad(m_out.sum(), x_in,
                                 create_graph=True,
                                 retain_graph=True)[0]
    L = grad.flatten(1).norm(dim=1) + 1e-6                      # (B,)

    m_in = m_out / L                                            # (B,)
    violation = torch.relu(target_margin - m_in)                # (B,)

    if mode in ("hinge", "hinge_sq"):
        return violation.pow(2).mean()
    if mode == "hinge_l1":
        return violation.mean()
    # hinge_normalized
    T_safe = max(float(target_margin), 1e-8)
    return (violation / T_safe).pow(2).mean()


def adversarial_margin_loss(model: nn.Module,
                              x: torch.Tensor,
                              y: torch.Tensor,
                              dataset: str,
                              target_margin: float = 1.0,
                              mode: str            = "hinge_l1",
                              eps:   float         = 8.0 / 255,
                              alpha: float         = 2.0 / 255,
                              steps: int           = 5,
                              ) -> torch.Tensor:
    """
    Adversarial-margin regulariser: compute the margin on x_adv (a
    PGD-perturbed copy of x) rather than on x itself.

        m_adv(x) = f_y(x_adv) − max_{k≠y} f_k(x_adv) − target_margin

    Equivalent to "TRADES with margin objective instead of KL".  The
    inner PGD attack prevents gradient-masking: the training signal
    already involves the gradient through real input-space adversarial
    examples, so the network cannot avoid them by saturating logits.

    Per-sample violation v_i = ReLU(target_margin − m_adv_i); see the
    `mode` argument for the choice of ReLU power (hinge / hinge_l1 /
    hinge_normalized).
    """
    if mode not in ("hinge", "hinge_l1", "hinge_normalized"):
        raise ValueError(f"mode must be hinge_l1 / hinge_normalized / "
                          f"hinge, got {mode!r}")
    x_adv = pgd_attack(model, x, y, dataset,
                        eps=eps, alpha=alpha, steps=steps,
                        random_start=True)
    logits = model(x_adv)
    f_y    = logits.gather(1, y.unsqueeze(1)).squeeze(1)
    masked = logits.scatter(1, y.unsqueeze(1), float("-inf"))
    f_runner = masked.max(dim=1).values
    m       = f_y - f_runner - target_margin
    violation = torch.relu(-m)
    if mode == "hinge":
        return violation.pow(2).mean()
    if mode == "hinge_l1":
        return violation.mean()
    T_safe = max(float(target_margin), 1e-8)
    return (violation / T_safe).pow(2).mean()


def margin_proxy_loss(logits: torch.Tensor,
                       y: torch.Tensor,
                       sigma: float           = 1.0,
                       target_margin: float   = 1.0,
                       mode: str              = "hinge",
                       ) -> torch.Tensor:
    """
    Differentiable inverse-SVM c-based margin regulariser.

    Computes the Weston-Watkins pair margin
        m[i]  =  f_{y_i}(x_i)  −  max_{k ≠ y_i} f_k(x_i)  −  target_margin
    and returns a per-batch mean of one of several penalties:

      mode = "exp"    :  L = mean_i  exp(−max(0, m)² / σ²)
                        Gentle, vanishes for samples already past the
                        target.  Loss bounded in [0, 1].

      mode = "hinge"  :  L = mean_i  max(0, −m)²
                        Squared hinge.  Sharp gradient near the boundary,
                        BUT gradient grows linearly with target_margin:
                        for `target_margin = T`, the per-sample gradient
                        at init is `~2T`, which destabilises training
                        when T is large (e.g. T=3 + λ=1.0 → stalled).
                        Good for small T (≤ 2).

      mode = "hinge_l1" :  L = mean_i  max(0, −m)
                        L1 hinge.  Gradient magnitude is 1 wherever the
                        constraint is violated, independent of T.  Most
                        numerically stable; recommended for T ≥ 3 or
                        large λ.

      mode = "hinge_normalized" :  L = mean_i  (max(0, −m) / T)²
                        Squared hinge SCALED by 1/T² so the loss at init
                        is O(1) and gradient is O(1/T) — bounded for any
                        T.  Combines the smooth-gradient benefit of
                        squared hinge with the stability of hinge_l1.

    Practical rule of thumb:
      - CE-trained networks, mild robustness: `hinge`, T = 1-2, λ ∈ [0.5, 5].
      - Aggressive robustness:                `hinge_l1` or
                                              `hinge_normalized`,
                                              T = 3-10, λ ∈ [0.1, 1].
      - Diagnostic / softer effect:           `exp`, σ = 1, λ ∈ [0.1, 1].
    """
    if mode not in ("exp", "hinge", "hinge_l1", "hinge_normalized"):
        raise ValueError(
            f"mode must be exp / hinge / hinge_l1 / hinge_normalized, "
            f"got {mode!r}")

    f_y      = logits.gather(1, y.unsqueeze(1)).squeeze(1)             # (B,)
    masked   = logits.scatter(1, y.unsqueeze(1), float("-inf"))
    f_runner = masked.max(dim=1).values                                # (B,)
    m        = f_y - f_runner - target_margin                           # (B,)
    violation = torch.relu(-m)                                          # (B,) ≥ 0

    if mode == "exp":
        return torch.exp(-m.clamp(min=0).pow(2) / (sigma ** 2 + 1e-8)).mean()
    if mode == "hinge":
        return violation.pow(2).mean()
    if mode == "hinge_l1":
        return violation.mean()
    # hinge_normalized: scale by target_margin so loss & gradient are
    # both O(1) at init regardless of how aggressive the target is.
    T = max(float(target_margin), 1e-8)
    return (violation / T).pow(2).mean()
