"""
defenses.py
===========
Adversarial-training defense losses used as baselines for the robustness
comparison.  Each function takes a model, a clean batch (x, y), and the
PGD/L∞ attack parameters; returns a scalar loss to be backpropped.

Currently implemented:
  * `trades_loss`  — TRADES (Zhang et al., ICML 2019).
  * `mart_loss`    — MART  (Wang et al., ICLR 2020).
  * `fast_at_loss` — Fast adversarial training (Wong et al., ICLR 2020).

All three operate in PIXEL space and rely on the project's
`pgd_attack` / `DATASET_STATS` utilities from `adversarial.py`.

Notation (matches the relevant papers):
  * x_nat : clean inputs, normalised   (B, C, H, W)
  * y     : integer class labels        (B,)
  * x_adv : adversarial inputs, normalised
  * ε, α, K = L∞ budget, PGD step size, PGD iterations
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from adversarial import pgd_attack


# ─────────────────────────────────────────────────────────────────────────────
# TRADES   (Zhang et al., 2019)
# ─────────────────────────────────────────────────────────────────────────────

def _trades_inner_adv(model: nn.Module,
                       x_nat: torch.Tensor,
                       dataset: str,
                       eps: float,
                       alpha: float,
                       steps: int,
                       ) -> torch.Tensor:
    """
    TRADES inner maximisation: find x_adv that MAXIMISES
        KL( softmax(f(x_nat)) || softmax(f(x_adv)) )
    subject to ‖x_adv − x_nat‖_∞ ≤ ε  (in pixel space).

    Note: TRADES's inner objective is the KL divergence between the
    network's output on the clean point and on the perturbed point — NOT
    the CE loss against y (which is what PGD-AT uses).  This is the
    defining structural difference between TRADES and Madry-AT.
    """
    from adversarial import _stats_tensors, DATASET_STATS
    if dataset not in DATASET_STATS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    mean, std = _stats_tensors(dataset, x_nat.device, x_nat.dtype)

    # De-normalise to pixel space, then random-start.
    x_pix0   = (x_nat * std + mean).clamp(0.0, 1.0).detach()
    delta    = torch.empty_like(x_pix0).uniform_(-0.001, 0.001)
    x_pix    = (x_pix0 + delta).clamp(0.0, 1.0)

    was_training = model.training
    model.eval()

    # Cache clean-side log-prob (no gradient needed wrt model params here,
    # only wrt the perturbation).
    with torch.no_grad():
        logits_nat = model(x_nat)
        p_nat_log  = F.log_softmax(logits_nat, dim=1)
        p_nat      = p_nat_log.exp()

    for _ in range(steps):
        x_pix.requires_grad_(True)
        x_adv_norm = (x_pix - mean) / std
        logits_adv = model(x_adv_norm)
        p_adv_log  = F.log_softmax(logits_adv, dim=1)
        # KL(p_nat || p_adv) = Σ p_nat (log p_nat − log p_adv)
        loss_inner = F.kl_div(p_adv_log, p_nat, reduction="batchmean")
        grad = torch.autograd.grad(loss_inner, x_pix,
                                     retain_graph=False)[0]
        with torch.no_grad():
            x_pix = x_pix.detach() + alpha * grad.sign()
            x_pix = torch.max(torch.min(x_pix, x_pix0 + eps), x_pix0 - eps)
            x_pix = x_pix.clamp(0.0, 1.0)

    if was_training:
        model.train()
    return ((x_pix - mean) / std).detach()


def trades_loss(model: nn.Module,
                 x_nat: torch.Tensor,
                 y: torch.Tensor,
                 dataset: str,
                 beta:  float = 6.0,
                 eps:   float = 8.0 / 255,
                 alpha: float = 2.0 / 255,
                 steps: int   = 10,
                 ) -> torch.Tensor:
    """
    TRADES training loss:
        L = CE( f(x_nat), y )
            +  β · KL( softmax(f(x_nat)) ‖ softmax(f(x_adv)) )

    The CE term keeps clean accuracy high; the KL term penalises any
    divergence between the network's output on the clean point and on
    its worst-case ε-neighbour, enforcing local Lipschitzness.

    `β` controls the clean/robust trade-off.  Recommended values:
        β = 1.0  — close to standard training; mild robustness gain.
        β = 6.0  — TRADES default for CIFAR-10; canonical setting.
        β = 10+  — emphasises robustness, sacrifices clean accuracy.
    """
    x_adv = _trades_inner_adv(model, x_nat, dataset, eps, alpha, steps)

    logits_nat = model(x_nat)
    logits_adv = model(x_adv)

    loss_natural = F.cross_entropy(logits_nat, y)
    loss_robust  = F.kl_div(
        F.log_softmax(logits_adv, dim=1),
        F.softmax(logits_nat, dim=1),
        reduction="batchmean",
    )
    return loss_natural + beta * loss_robust


# ─────────────────────────────────────────────────────────────────────────────
# MART     (Wang et al., 2020)
# ─────────────────────────────────────────────────────────────────────────────

def mart_loss(model: nn.Module,
               x_nat: torch.Tensor,
               y: torch.Tensor,
               dataset: str,
               beta:  float = 5.0,
               eps:   float = 8.0 / 255,
               alpha: float = 2.0 / 255,
               steps: int   = 10,
               ) -> torch.Tensor:
    """
    MART training loss (Wang et al., 2020):

        L_nat    = BCE( f(x_nat),  y )
        L_robust = KL( softmax(f(x_adv)) ‖ softmax(f(x_nat)) ) · (1 − p_y(x_nat))
        L        = L_nat + β · L_robust

    The first term is a "boosted" CE (Bose-Chaudhuri-like BCE)
        BCE = −log p_y  −  log(1 − max_{k≠y} p_k)
    that explicitly penalises BOTH high entropy on the wrong classes
    AND low confidence on the correct class.

    The KL term is weighted by (1 − p_y), so misclassified samples get
    more robust-regularisation pressure — the defining MART idea.

    `β` plays the same trade-off role as in TRADES; the MART paper uses
    β = 5.0 for CIFAR-10.
    """
    x_adv = pgd_attack(model, x_nat, y, dataset,
                        eps=eps, alpha=alpha, steps=steps,
                        random_start=True)

    logits_nat = model(x_nat)
    logits_adv = model(x_adv)
    p_nat      = F.softmax(logits_nat, dim=1)
    p_adv      = F.softmax(logits_adv, dim=1)

    # Boosted natural CE: −log p_y  −  log(1 − max_{k≠y} p_k)
    B = x_nat.size(0)
    p_y = p_nat[torch.arange(B), y]
    # Mask out the true-class column to find the worst competitor probability
    masked = p_nat.clone()
    masked[torch.arange(B), y] = 0.0
    p_wrong_max = masked.max(dim=1).values
    loss_natural = (
        -torch.log(p_y + 1e-12)
        - torch.log((1.0 - p_wrong_max) + 1e-12)
    ).mean()

    # Per-sample KL weighted by (1 − p_y(x_nat))
    kl_per_sample = (
        F.kl_div(F.log_softmax(logits_adv, dim=1),
                  F.softmax(logits_nat, dim=1),
                  reduction="none").sum(dim=1)
    )
    loss_robust = (kl_per_sample * (1.0 - p_y)).mean()

    return loss_natural + beta * loss_robust


# ─────────────────────────────────────────────────────────────────────────────
# Fast AT   (Wong et al., 2020)
# ─────────────────────────────────────────────────────────────────────────────

def fast_at_loss(model: nn.Module,
                  x_nat: torch.Tensor,
                  y: torch.Tensor,
                  dataset: str,
                  eps:   float = 8.0 / 255,
                  alpha: float = 10.0 / 255,    # single-step → larger step
                  ) -> torch.Tensor:
    """
    Fast adversarial training (Wong et al., 2020) — single-step FGSM
    with uniform random initialisation:

        δ ∼ Uniform(−ε, ε)
        δ ← clip( δ + α · sign(∇_δ CE(f(x_nat + δ), y) ), [−ε, ε] )
        x_adv = clip(x_nat + δ, [0, 1])
        L     = CE( f(x_adv), y )

    ~K× faster than PGD-AT (only 1 inner step instead of K), and Wong et
    al. show that with the right α (typically 1.25×ε ≈ 10/255 for
    CIFAR-10) it matches PGD-AT's robust accuracy.  Catastrophic
    overfitting is a known failure mode for vanilla single-step FGSM
    training; the random-init + α=1.25ε recipe is what fixes it.
    """
    from adversarial import _stats_tensors, DATASET_STATS
    if dataset not in DATASET_STATS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    mean, std = _stats_tensors(dataset, x_nat.device, x_nat.dtype)

    x_pix0   = (x_nat * std + mean).clamp(0.0, 1.0).detach()
    # Uniform random initialisation within the L∞ ball.
    delta = torch.empty_like(x_pix0).uniform_(-eps, eps)
    delta = (x_pix0 + delta).clamp(0.0, 1.0) - x_pix0
    delta.requires_grad_(True)

    was_training = model.training
    model.eval()

    x_adv_norm = ((x_pix0 + delta) - mean) / std
    logits = model(x_adv_norm)
    loss   = F.cross_entropy(logits, y)
    grad   = torch.autograd.grad(loss, delta, retain_graph=False)[0]

    with torch.no_grad():
        delta = delta + alpha * grad.sign()
        delta = torch.clamp(delta, -eps, eps)
        delta = (x_pix0 + delta).clamp(0.0, 1.0) - x_pix0

    if was_training:
        model.train()

    x_adv_norm = ((x_pix0 + delta) - mean) / std
    return F.cross_entropy(model(x_adv_norm.detach()), y)
