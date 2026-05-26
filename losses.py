"""
losses.py
=========
All individual loss functions used by both methods.

SVM-hinge KKT losses
--------------------
  loss_L1  : primal weight stationarity      ‖w_L − Σ c_i y_i φ_i‖²
  loss_L2  : feature-extractor stationarity  ‖∇_{w_{1:L-1}} Q‖²    (expensive)
  loss_L3  : complementary slackness         Σ [c_i (y_i(⟨w_L,φ_i⟩−b)−1)]²
  loss_L4  : primal feasibility              Σ [max(0, 1 − y(⟨w,φ⟩−b))]²

Cross-entropy KKT analogs
-------------------------
  loss_L1_ce         : weighted gradient stationarity at the last layer
                        ‖Σ_i λ_i (p_i − e_{y_i}) φ_i^T‖²  (with optional
                        gradient_match=True for the (λ−1)-form used in
                        coreset mode)
  loss_L4_ce         : primal-feasibility CE anchor  Σ_i [−log p_i^{(y_i)}]²
  ce_grad_norm_proxy : EL2N / GraNd per-sample importance score
                        ‖p_i − e_{y_i}‖² · ‖φ_i‖²

Shared regularisers
--------------------
  loss_Lreg    : ‖x‖² + ‖c‖²
  loss_tv      : total-variation on images
  loss_alpha   : per-sample L2 norm of images
  loss_pixel   : ELU penalty keeping pixels in [0,1]
"""

from __future__ import annotations
import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# Helper
# ──────────────────────────────────────────────────────────────────────────────

def ys_pm1(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Integer labels → ±1 matrix  (N, K).  y[i,k] = +1 iff labels[i]==k."""
    y = labels.new_full((labels.size(0), num_classes), -1, dtype=torch.float32)
    y[torch.arange(labels.size(0)), labels] = 1.0
    return y


# ──────────────────────────────────────────────────────────────────────────────
# KKT losses  (your method)
# ──────────────────────────────────────────────────────────────────────────────

def loss_L1(w_L: torch.Tensor,
            c: torch.Tensor,
            y: torch.Tensor,
            phi: torch.Tensor) -> torch.Tensor:
    """
    L1 = ‖w_L − Σ_i c_i y_i φ(x_i)‖²

    w_L : (K, D)
    c   : (N,)
    y   : (N, K)   ±1 one-vs-rest labels
    phi : (N, D)
    """
    cy = c.unsqueeze(1) * y                          # (N, K)
    w_hat = torch.einsum("nk,nd->kd", cy, phi)       # (K, D)
    return (w_L - w_hat).pow(2).sum()


def loss_L2(c: torch.Tensor,
            y: torch.Tensor,
            feature_extractor: nn.Module,
            x: torch.Tensor) -> torch.Tensor:
    """
    L2 = ‖∇_{w_{1:L-1}} Q‖²
    where  Q = Σ_{ij} c_i c_j y_i·y_j ⟨φ(x_i), φ(x_j)⟩

    Re-runs the feature extractor with param grads enabled so the
    autograd graph connects; create_graph=True keeps L2 differentiable
    w.r.t. x and c.
    """
    # Temporarily enable feature-extractor param grads
    for p in feature_extractor.parameters():
        p.requires_grad_(True)

    phi_w = feature_extractor(x)                      # (N, D)
    cy = c.unsqueeze(1) * y                           # (N, K)
    cy_phi = torch.einsum("nk,nd->kd", cy, phi_w)    # (K, D)
    Q = (cy_phi * cy_phi).sum()

    params = list(feature_extractor.parameters())
    grads = torch.autograd.grad(Q, params, create_graph=True, allow_unused=True)
    grad_norm_sq = sum(g.pow(2).sum() for g in grads if g is not None)

    for p in feature_extractor.parameters():
        p.requires_grad_(False)

    return grad_norm_sq


def loss_L2_ww(alpha: torch.Tensor,
                labels: torch.Tensor,
                feature_extractor: nn.Module,
                x: torch.Tensor) -> torch.Tensor:
    """
    Weston-Watkins multi-class generalisation of L2  (feature-extractor
    stationarity of the WW primal):

        L2_ww  =  ‖∇_θ Q_ww‖²
        Q_ww   =  Σ_k ‖ Σ_i β_{i,k} φ_θ(x_i) ‖²
        β_{i,k}  =  δ_{y_i = k} · Σ_ℓ α_{i,ℓ}  −  (1 − δ_{y_i = k}) α_{i,k}

    Derivation
    ----------
    Primal stationarity wrt θ of the WW hinge loss gives
        Σ_i J_θ(x_i)^T r_i = 0,
        r_i = Σ_{k ≠ y_i} α_{i,k} (w_{y_i} − w_k).
    The reconstruction identity w_k = Σ_i β_{i,k} φ_θ(x_i) lets us rewrite
    this residual as ∇_θ Σ_k ‖Σ_i β_{i,k} φ_i‖² , giving the same kernel-
    style form as the binary L2 but with the WW signed mass β instead of
    c · (±1).  Reduces exactly to `loss_L2` when K = 2 and α is the
    binary one-hot construction.

    Arguments
    ---------
    alpha  : (N, K)   dual coefficients with α[i, y_i] = 0
    labels : (N,)     integer class labels
    feature_extractor : nn.Module with parameters θ
    x      : (N, *input_shape)
    """
    for p in feature_extractor.parameters():
        p.requires_grad_(True)

    N, K = alpha.size(0), alpha.size(1)

    # Build β:  +Σ_ℓ α_{i,ℓ} on the true-class column,  −α_{i,k} elsewhere.
    sum_alpha   = alpha.sum(dim=1, keepdim=True)                # (N, 1)
    one_hot_yi  = torch.zeros_like(alpha)
    one_hot_yi[torch.arange(N, device=alpha.device), labels] = 1.0
    beta = one_hot_yi * sum_alpha - alpha                       # (N, K)

    # Q_ww = Σ_k ‖ Σ_i β_{i,k} φ_θ(x_i) ‖²
    phi_w   = feature_extractor(x)                              # (N, D)
    w_recon = torch.einsum("nk,nd->kd", beta, phi_w)            # (K, D)
    Q       = (w_recon * w_recon).sum()

    params = list(feature_extractor.parameters())
    grads  = torch.autograd.grad(Q, params,
                                   create_graph=True, allow_unused=True)
    grad_norm_sq = sum(g.pow(2).sum() for g in grads if g is not None)

    for p in feature_extractor.parameters():
        p.requires_grad_(False)

    return grad_norm_sq


def loss_L3(w_L: torch.Tensor,
            b: torch.Tensor,
            c: torch.Tensor,
            y: torch.Tensor,
            phi: torch.Tensor) -> torch.Tensor:
    """
    L3 = Σ_{i,k} [c_i (y_ik (⟨w_L[k], φ_i⟩ − b_k) − 1)]²

    Complementary slackness per class.
    """
    logits = phi @ w_L.T                                  # (N, K)
    margin = y * (logits - b.unsqueeze(0)) - 1.0          # (N, K)
    return (c.unsqueeze(1) * margin).pow(2).sum()


# ──────────────────────────────────────────────────────────────────────────────
# Weston-Watkins multi-class KKT losses
# ──────────────────────────────────────────────────────────────────────────────
#
# For K > 2 the OvR-style formulation above (`y_pm1 · (logit - b) - 1`) does
# not match how `multiclass_hinge_loss` trains the network — that loss uses
# the pair margin (f_{y_i}(x) - f_k(x)).  These WW variants use the same
# pair margin so the inverse-SVM analysis is consistent with the model's
# training objective.
#
# Parameterisation: instead of a scalar c per sample, we use an (N, K)
# matrix `alpha` with `alpha[i, y_i] = 0` (a convention; the y_i column is
# masked).  The per-class contribution to w_l is
#     c_full[i, l] = α[i, k=y_i, summed]    if l = y_i
#                   = -α[i, l]              if l ≠ y_i
# which automatically satisfies the WW sum-to-zero constraint per row.

def _ww_pair_margin(w_L: torch.Tensor,
                     b: torch.Tensor,
                     y: torch.Tensor,
                     phi: torch.Tensor) -> torch.Tensor:
    """
    Weston-Watkins pair margin:
        m[i, k] = (w_{y_i} - w_k)^T φ_i  −  (b_{y_i} − b_k)  −  1
    Returns shape (N, K).  The k = y_i column equals -1 (not used).
    """
    logits  = phi @ w_L.T - b.unsqueeze(0)            # (N, K)  (φ·w_l - b_l)
    f_y     = logits.gather(1, y.unsqueeze(1))        # (N, 1)
    return f_y - logits - 1.0                         # (N, K)


def _ww_c_full(alpha: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Convert an (N, K) α (with α[i, y_i] = 0) into the WW per-class
    contribution c_full of shape (N, K):
        c_full[i, y_i] = Σ_{k ≠ y_i} α[i, k]
        c_full[i, k]   = −α[i, k]               for k ≠ y_i
    Each row sums to zero (WW dual constraint Σ_l c_{i,l} = 0).
    """
    sum_alpha = alpha.sum(dim=1)                       # (N,)
    c_full    = -alpha.clone()                         # (N, K), zero at y_i
    c_full.scatter_(1, y.unsqueeze(1), sum_alpha.unsqueeze(1))
    return c_full


def loss_L1_ww(w_L: torch.Tensor,
                alpha: torch.Tensor,
                y: torch.Tensor,
                phi: torch.Tensor) -> torch.Tensor:
    """
    WW primal stationarity: ‖w_l − Σ_i c_{i,l} φ_i‖² summed over classes.
        L1_ww = Σ_l ‖w_l − Σ_i c_full[i, l] φ_i‖²
    α has shape (N, K) with α[i, y_i] = 0 by convention.
    """
    c_full = _ww_c_full(alpha, y)                      # (N, K)
    w_hat  = c_full.T @ phi                            # (K, D)
    return (w_L - w_hat).pow(2).sum()


def loss_L3_ww(w_L: torch.Tensor,
                b: torch.Tensor,
                alpha: torch.Tensor,
                y: torch.Tensor,
                phi: torch.Tensor) -> torch.Tensor:
    """
    WW complementary slackness:
        L3_ww = Σ_{i, k ≠ y_i} [ α_{i,k} · m_{i,k} ]²
    where m_{i,k} = (w_{y_i} − w_k)^T φ_i − (b_{y_i} − b_k) − 1.
    The k = y_i column is excluded via α[i, y_i] = 0.
    """
    m = _ww_pair_margin(w_L, b, y, phi)                # (N, K)
    return (alpha * m).pow(2).sum()


def loss_L4_ww(w_L: torch.Tensor,
                b: torch.Tensor,
                y: torch.Tensor,
                phi: torch.Tensor) -> torch.Tensor:
    """
    WW primal feasibility (squared hinge over PAIR margins):
        L4_ww = Σ_{i, k ≠ y_i} [ max(0, 1 − pair_margin_{i,k}) ]²
              = Σ_{i, k ≠ y_i} [ max(0, −m_{i,k}) ]²
    Excludes the k = y_i diagonal column.
    """
    m  = _ww_pair_margin(w_L, b, y, phi)               # (N, K)
    # Mask the y_i column so it does NOT contribute (m there is identically -1)
    K     = w_L.size(0)
    keep  = torch.ones_like(m)
    keep.scatter_(1, y.unsqueeze(1), 0.0)
    return (torch.relu(-m) * keep).pow(2).sum()


# ──────────────────────────────────────────────────────────────────────────────
# Cross-entropy KKT analogs (last-layer gradient at w_L)
# ──────────────────────────────────────────────────────────────────────────────
#
# CE training minimises  Σ_i L_CE(x_i, θ)  unconstrained, so the only KKT-style
# stationarity at θ* is just the gradient condition
#     ∇_θ Σ_i L_CE(x_i, θ*) = 0.
# Inducing a non-negative Lagrangian λ_i ≥ 0 (analogous to the SVM dual c_i)
# gives the WEIGHTED stationarity
#     Σ_i λ_i · ∇_θ L_CE(x_i, θ*) = 0.
# Restricting to the last linear layer w_L admits a clean closed form
#     ∇_{w_L} L_CE(x_i)  =  (p_i − e_{y_i}) ⊗ φ_i,
# so all the relevant losses reduce to two matrix multiplies — no autograd
# round-trip through the feature extractor needed.
#
# The CE proxy (GraNd / EL2N-style importance score) reuses the same
# factorisation:  ‖∇_{w_L} L_CE(x_i)‖_F = ‖p_i − e_{y_i}‖₂ · ‖φ_i‖₂.

def _ce_residual(logits: torch.Tensor,
                  labels: torch.Tensor) -> torch.Tensor:
    """Return E_i = softmax(logits_i) − e_{y_i}.   Shape (N, K)."""
    p   = torch.softmax(logits, dim=1)
    e_y = torch.zeros_like(p)
    e_y.scatter_(1, labels.unsqueeze(1), 1.0)
    return p - e_y


def loss_L1_ce(logits: torch.Tensor,
                phi: torch.Tensor,
                lam: torch.Tensor,
                labels: torch.Tensor,
                gradient_match: bool = False) -> torch.Tensor:
    """
    CE-KKT stationarity at the last layer:

        L1_ce(λ)            = ‖ Σ_i λ_i (p_i − e_{y_i}) φ_i^T ‖_F²
        L1_ce(λ, match=True) = ‖ Σ_i (λ_i − 1) (p_i − e_{y_i}) φ_i^T ‖_F²

    The first form (default) penalises any non-zero weighted-gradient
    sum — used in **synthetic** mode where we want the weighted sum to
    vanish, with λ = 0 ruled out by other terms (classification anchor,
    sum constraint, etc.).

    The second form (`gradient_match=True`) measures deviation from the
    full-batch gradient — used in **coreset** mode where λ = 1 globally
    is the trivial "no selection" baseline (`L1_ce = 0`) and sparser λ
    that still match the full gradient give the gradient-matching
    coreset interpretation (Mirzasoleiman et al. / GraNd / EL2N family).

    Inputs
    ------
    logits : (N, K)    model output logits
    phi    : (N, D)    penultimate-layer features
    lam    : (N,)      non-negative importance scores
    labels : (N,)      integer class labels
    """
    E        = _ce_residual(logits, labels)            # (N, K)
    weights  = (lam - 1.0) if gradient_match else lam
    weighted = weights.unsqueeze(1) * E                # (N, K)
    G        = weighted.T @ phi                        # (K, D)
    return G.pow(2).sum()


def per_sample_ce(logits: torch.Tensor,
                   labels: torch.Tensor) -> torch.Tensor:
    """Per-sample negative-log-likelihood ℓ_CE,i.   Shape (N,)."""
    log_p = torch.log_softmax(logits, dim=1)
    return -log_p.gather(1, labels.unsqueeze(1)).squeeze(1)


def loss_L1_threshold(W_star: torch.Tensor,
                       alpha:  torch.Tensor,
                       logits: torch.Tensor,
                       phi:    torch.Tensor,
                       labels: torch.Tensor,
                       eps:    float
                       ) -> tuple:
    """
    KKT residuals of the **threshold-feasibility** problem

        min_W   (1/2)‖W‖²_F
        s.t.    ℓ_CE,i(W) ≤ ε       for all i.

    Lagrangian L = (1/2)‖W‖² + Σ_i α_i (ℓ_CE,i − ε),   α_i ≥ 0.
    KKT optimality conditions:

      (S)   stationarity:   W + Σ_i α_i g_i = 0,   g_i = (p_i − e_{y_i}) φ_i^T
      (D)   dual feasibility:    α_i ≥ 0                  (enforced by sigmoid clamp on c_raw)
      (P)   primal feasibility:  ℓ_CE,i ≤ ε                (not enforced — see note)
      (CS)  complementary slackness:  α_i (ℓ_CE,i − ε) = 0

    The TRAINED network typically violates (P) for some samples
    (because it was trained unconstrained on CE).  We treat (3) here as
    an **inverse-KKT** problem on the trained W:  given W^* and the
    per-sample (ℓ_CE,i, g_i, φ_i), find α_i that simultaneously
    minimise the stationarity residual (S) AND respect complementary
    slackness (CS).  This produces a SPARSE α_i supported on the
    "active" set {i : ℓ_CE,i ≥ ε}, with magnitudes determined by how
    much each active sample contributes to reconstructing −W^*.

    Returns
    -------
    (stationarity_loss, comp_slack_loss):
        stationarity_loss = ‖ W^* + Σ_i α_i (p_i − e_{y_i}) φ_i^T ‖_F²
        comp_slack_loss   = Σ_i [ α_i · max(0, ε − ℓ_CE,i) ]²

    The caller weights these as
        L = λ_L1 · stationarity_loss  +  λ_slack · comp_slack_loss
    so the user can tune the trade-off between exact stationarity
    reconstruction and exact sparsity.

    Inputs
    ------
    W_star : (K, D)   trained classifier weights (the reconstruction target)
    alpha  : (N,)     non-negative dual coefficients (already sigmoid-clamped)
    logits : (N, K)
    phi    : (N, D)
    labels : (N,)
    eps    : float    CE-loss threshold (in nats)
    """
    # (S)  Σ_i α_i g_i   where g_i = (p_i − e_{y_i}) ⊗ φ_i
    E = _ce_residual(logits, labels)                          # (N, K)
    G = torch.einsum("n,nk,nd->kd", alpha, E, phi)            # (K, D)
    stationarity = (W_star + G).pow(2).sum()

    # (CS)  α_i · max(0, ε − ℓ_CE,i)  squared
    nll  = per_sample_ce(logits, labels)                      # (N,)
    slack_residual = alpha * torch.relu(eps - nll)            # (N,)
    comp_slack     = slack_residual.pow(2).sum()

    return stationarity, comp_slack


def hinge_proxy_values(logits: torch.Tensor,
                        labels: torch.Tensor,
                        target_margin: float = 1.0,
                        smooth_temp: float = 0.0) -> torch.Tensor:
    """
    Weston-Watkins pair-margin hinge proxy:
        h(x_i) = f_{y_i}(x_i) − max_{k ≠ y_i} f_k(x_i) − target_margin.

    When `smooth_temp > 0`, the hard `max` over competitors is replaced
    by the LogSumExp smooth-max
        s_τ(x) = τ · log Σ_{k≠y} exp(f_k(x) / τ).
    As τ → 0⁺ this recovers the hard max; at τ = 1 it's a smooth
    approximation that gives gradient to ALL competitors (weighted by
    softmax probability), removing the discontinuity that arises when
    the argmax switches between two competitors of similar magnitude.
    As τ → ∞ it approaches the MEAN of the competitor logits.

    Same primitive used by the project's hinge-proxy coreset score
    (`proxy_coreset_scores`, multiclass="ww") and by the margin-reg
    training loss (`margin_proxy_loss`).  Centered so that:
      h(x_i) > 0  → x_i is strictly safe (true-class wins by ≥ target).
      h(x_i) = 0  → x_i is exactly on the margin.
      h(x_i) < 0  → x_i violates the margin (inside / misclassified).

    Returns
    -------
    h : (N,)   scalar margin value per sample, differentiable wrt logits.
    """
    f_y    = logits.gather(1, labels.unsqueeze(1)).squeeze(1)              # (N,)
    masked = logits.scatter(1, labels.unsqueeze(1), float("-inf"))
    if smooth_temp > 0:
        # LogSumExp smooth-max with temperature τ.
        f_runner = smooth_temp * torch.logsumexp(masked / smooth_temp, dim=1)
    else:
        f_runner = masked.max(dim=1).values                                # (N,)
    return f_y - f_runner - target_margin


def hinge_reg_values(logits: torch.Tensor,
                      labels: torch.Tensor,
                      target_margin: float = 1.0,
                      smooth_temp: float = 0.0,
                      mode: str = "hinge_sq",
                      sigma: float = 1.0) -> torch.Tensor:
    """
    Per-sample bounded transformations of the hinge proxy.  All variants
    are derived from the (possibly smooth-max) proxy
        h_i = hinge_proxy_values(logits, labels, T, smooth_temp)
    and yield a per-sample loss-like value that is bounded below, making
    the per-class MEAN of these values a smoother matching target than
    the raw proxy (which can be unbounded above and below).

    Modes:
      "exp"       : v_i = exp(−max(0, h_i)² / σ²)
                    Bounded in [0, 1].  Saturates to 1 on/inside the
                    margin, decays smoothly for interior samples.
      "hinge_sq"  : v_i = max(0, target − h_i)² = ReLU(−h_i)²
                    Squared hinge: 0 when safe, grows quadratically when
                    violated.  Smooth C¹ at the kink (gradient is 0 there).
      "hinge_l1"  : v_i = max(0, target − h_i) = ReLU(−h_i)
                    L1 hinge: 0 when safe, grows linearly when violated.
                    C⁰ only at the kink.
      "hinge_norm": v_i = (max(0, target − h_i) / target)²
                    Squared hinge scaled by 1/T² so the value at init
                    is O(1) regardless of target margin.

    The squared form (hinge_sq) is the smoothest in the matching
    loss-landscape sense — its gradient flows smoothly without rank-2
    competitor discontinuities (when paired with smooth_temp > 0).
    """
    h = hinge_proxy_values(logits, labels,
                            target_margin=target_margin,
                            smooth_temp=smooth_temp)
    if mode == "exp":
        return torch.exp(-h.clamp(min=0).pow(2) / (sigma ** 2 + 1e-8))
    elif mode == "hinge_sq":
        return torch.relu(-h).pow(2)
    elif mode == "hinge_l1":
        return torch.relu(-h)
    elif mode == "hinge_norm":
        T_safe = max(float(target_margin), 1e-8)
        return (torch.relu(-h) / T_safe).pow(2)
    else:
        raise ValueError(
            f"mode must be exp / hinge_sq / hinge_l1 / hinge_norm, "
            f"got {mode!r}")


def _w1_1d(a: torch.Tensor, b: torch.Tensor, n_q: int = 256) -> torch.Tensor:
    """
    1-D 1-Wasserstein distance between two empirical distributions.

        W_1(A, B) = ∫_0^1 |F_A^{-1}(t) − F_B^{-1}(t)| dt

    Approximated by evaluating both inverse-CDFs (= `torch.quantile`)
    on a common quantile grid of size n_q and averaging the absolute
    differences.  `torch.quantile` does linear interpolation between
    adjacent order statistics, which is differentiable wrt the input
    tensors — gradients flow back to a (and b) via the sort and
    interpolation operations.

    O((m + n) log(m + n)) for the sort, plus O(n_q).
    """
    device = a.device
    qs = (torch.arange(n_q, dtype=a.dtype, device=device) + 0.5) / n_q
    a_q = torch.quantile(a, qs)
    b_q = torch.quantile(b, qs)
    return (a_q - b_q).abs().mean()


def loss_margin_distribution_matching(
        logits_synth: torch.Tensor,
        labels_synth: torch.Tensor,
        h_real_per_class: dict,
        num_classes: int,
        target_margin: float = 1.0,
        distance: str = "mean",
        n_quantiles: int = 256,
        real_batch: int = 0,
        ) -> torch.Tensor:
    """
    Margin Distribution Matching (MDM) loss for synthetic mode.

    Compares the per-class statistics of the hinge proxy
        h(x) = f_{y_i}(x) − max_{k ≠ y_i} f_k(x) − target_margin
    between synthetic and real data, and returns the average across
    classes.  Three distance choices, in increasing order of
    distributional fidelity:

      distance = "mean"         →  (μ_s − μ_r)²
                                    DM (Zhao & Bilen 2023) specialised
                                    to the hinge-proxy projection: match
                                    only the FIRST MOMENT of h per class.
                                    Cheapest, smoothest gradient, default.

      distance = "moments"      →  (μ_s − μ_r)² + (σ_s − σ_r)²
                                    Match first two moments; intermediate
                                    fidelity at modest extra cost.

      distance = "wasserstein"  →  1-D 1-Wasserstein
                                    Full empirical distribution match;
                                    most expressive, requires sort.

    The DM intuition specialised to hinge proxies: matching `h` matches
    the *task-relevant* 1-D projection of the feature distribution
    rather than the full feature mean — the projection along which the
    trained classifier's decision boundary actually sits.  Inheriting
    from DC, this is performance-relevant (the trained classifier's
    behaviour on a population is determined by the population's margin
    distribution); inheriting from KKT, this is geometry-relevant (h is
    the same primitive that defines support vectors and the boundary-
    proximity proxy).

    Arguments
    ---------
    logits_synth      : (N_synth, K) — synthetic batch logits
    labels_synth      : (N_synth,)    — synthetic batch labels
    h_real_per_class  : {k: Tensor of h-values for class k, REAL data}
                        Precomputed once at the start of the search.
    num_classes       : K
    target_margin     : the offset in h(x) (default 1.0, matching the
                        SVM convention).
    distance          : "mean", "moments", or "wasserstein"
    n_quantiles       : number of quantile points for the W_1 estimate
                        (ignored when distance != "wasserstein").
    """
    h_synth = hinge_proxy_values(logits_synth, labels_synth,
                                  target_margin=target_margin)
    total       = h_synth.new_zeros(())
    n_used      = 0
    for k in range(num_classes):
        mask_s = (labels_synth == k)
        if mask_s.sum() < 1:
            continue
        h_r = h_real_per_class.get(k, None)
        if h_r is None or h_r.numel() < 1:
            continue
        h_s = h_synth[mask_s]
        h_r = h_r.to(h_s.device)
        # Per-iteration mini-batch sampling from the cached real-data
        # h-distribution.  Since the trained network is fixed, the cached
        # h-values are exactly what fresh forward passes through real-data
        # batches would produce — so sub-sampling indices is mathematically
        # equivalent to per-iter mini-batching (and much cheaper).  When
        # real_batch > 0 and < len(h_r), draw a fresh random subset each
        # call; the stochastic target then injects gradient noise that
        # helps escape local minima (DM-style).
        if real_batch > 0 and real_batch < h_r.numel():
            idx = torch.randint(0, h_r.numel(), (real_batch,),
                                  device=h_r.device)
            h_r = h_r[idx]
        if distance == "mean":
            # DM-style: match the first moment of the per-class hinge-
            # proxy distribution.  Single forward pass, smooth gradient.
            d = (h_s.mean() - h_r.mean()).pow(2)
        elif distance == "moments":
            # Need ≥2 samples per class for unbiased variance estimates;
            # fall back to mean-only if too few.
            if h_s.numel() < 2 or h_r.numel() < 2:
                d = (h_s.mean() - h_r.mean()).pow(2)
            else:
                d = (h_s.mean() - h_r.mean()).pow(2) \
                    + (h_s.std(unbiased=False)
                       - h_r.std(unbiased=False)).pow(2)
        elif distance == "wasserstein":
            if h_s.numel() < 2 or h_r.numel() < 2:
                d = (h_s.mean() - h_r.mean()).pow(2)
            else:
                d = _w1_1d(h_s, h_r,
                            n_q=min(n_quantiles,
                                     int(min(h_s.numel(), h_r.numel()))))
        else:
            raise ValueError(
                f"distance must be mean / moments / wasserstein, "
                f"got {distance!r}")
        total = total + d
        n_used += 1
    return total / max(n_used, 1)


def loss_margin_distribution_matching_weighted(
        logits_pool: torch.Tensor,
        labels_pool: torch.Tensor,
        weights:     torch.Tensor,         # (N,) ∈ [0, C]
        h_real_per_class: dict,
        num_classes: int,
        target_margin: float = 1.0,
        n_grid: int = 256,
        distance: str = "mean",
        real_batch: int = 0,
        ) -> torch.Tensor:
    """
    Coreset-mode MDM loss.  Same target as the synthetic MDM (match the
    per-class hinge-proxy distribution of REAL data), but the synthetic
    distribution is replaced by the **weighted** empirical distribution
    of the FIXED pool.

    Three distance modes, matching loss_margin_distribution_matching:

      distance = "mean"        →  (μ_pool^c − μ_real)²
                                  Match the c-weighted per-class MEAN of
                                  h to the real per-class mean.  Default;
                                  DM-style; simplest gradient.

      distance = "moments"     →  (μ_pool^c − μ_real)² + (σ_pool^c − σ_real)²
                                  Adds the weighted standard deviation.

      distance = "wasserstein" →  ∫ |F_pool^c(t) − F_real(t)| dt
                                  Full c-weighted CDF match (CDF-difference
                                  integral form, differentiable wrt c).

    For "mean":
        μ_pool^c = Σ_i c_i · h_i  /  Σ_i c_i        (class-conditional)
    For "wasserstein":
        F_pool^c(t) = Σ_i c_i · 𝟙[h_i ≤ t]  /  Σ_i c_i
    Both expressions are differentiable wrt c with `h` fixed in coreset
    mode.
    """
    h_pool = hinge_proxy_values(logits_pool, labels_pool,
                                 target_margin=target_margin)
    total  = h_pool.new_zeros(())
    n_used = 0

    for k in range(num_classes):
        mask = (labels_pool == k)
        if mask.sum() < 1:
            continue
        h_r = h_real_per_class.get(k, None)
        if h_r is None or h_r.numel() < 1:
            continue
        h_r = h_r.to(h_pool.device)
        # Per-iter mini-batch from the cached real h-distribution; see
        # the comment in loss_margin_distribution_matching.
        if real_batch > 0 and real_batch < h_r.numel():
            idx = torch.randint(0, h_r.numel(), (real_batch,),
                                  device=h_r.device)
            h_r = h_r[idx]

        h_k = h_pool[mask]
        w_k = weights[mask]
        w_sum = w_k.sum() + 1e-8

        if distance == "mean":
            mu_pool = (w_k * h_k).sum() / w_sum
            mu_real = h_r.mean()
            d = (mu_pool - mu_real).pow(2)
        elif distance == "moments":
            # Weighted mean / variance: μ_c = Σ c_i h_i / Σ c_i;
            #                          σ²_c = Σ c_i (h_i − μ_c)² / Σ c_i.
            mu_pool  = (w_k * h_k).sum() / w_sum
            var_pool = (w_k * (h_k - mu_pool).pow(2)).sum() / w_sum
            mu_real  = h_r.mean()
            std_real = h_r.std(unbiased=False)
            d = (mu_pool - mu_real).pow(2) \
                + (var_pool.clamp(min=1e-12).sqrt() - std_real).pow(2)
        elif distance == "wasserstein":
            h_k_d = h_k.detach()
            t_min = float(torch.minimum(h_k_d.min(), h_r.min()))
            t_max = float(torch.maximum(h_k_d.max(), h_r.max()))
            if t_max - t_min < 1e-12:
                continue
            t_grid = torch.linspace(t_min, t_max, n_grid,
                                      device=h_k.device, dtype=h_k.dtype)
            M_pool = (h_k_d.unsqueeze(1) <= t_grid.unsqueeze(0)).to(h_k.dtype)
            M_real = (h_r.unsqueeze(1)   <= t_grid.unsqueeze(0)).to(h_k.dtype)
            cdf_pool = (w_k @ M_pool) / w_sum
            cdf_real = M_real.mean(dim=0)
            diffs = (cdf_pool - cdf_real).abs()
            dt    = t_grid[1:] - t_grid[:-1]
            d     = (0.5 * (diffs[1:] + diffs[:-1]) * dt).sum()
        else:
            raise ValueError(
                f"distance must be mean / moments / wasserstein, "
                f"got {distance!r}")

        total = total + d
        n_used += 1
    return total / max(n_used, 1)


def loss_feature_distribution_matching(
        phi_synth: torch.Tensor,           # (N_synth, D)
        labels_synth: torch.Tensor,        # (N_synth,)
        phi_real_per_class: dict,          # {k: Tensor (N_k, D)}
        num_classes: int,
        real_batch: int = 0,
        ) -> torch.Tensor:
    """
    Original DM (Zhao & Bilen 2023) feature-matching loss specialised
    to mean-only matching:

        L_DM(S) = (1/K) Σ_k  ‖ mean_{i ∈ real_k} φ(x_i)
                              − mean_{j ∈ synth_k} φ(x_j) ‖²₂

    Match the per-class MEAN penultimate feature between synthetic and
    real data.  φ here is the network's `.phi(x)` output (last-layer
    features), so the matching is in the trained network's feature
    space.  No supporting hinge-proxy term.

    `real_batch > 0` activates per-iter sub-sampling from the cached
    real feature tensor (same mechanism as the hinge variant): a fresh
    set of `real_batch` indices per class is drawn each call, so the
    matching target becomes a stochastic estimate of the population
    mean rather than a deterministic full-data mean.  Helps escape
    local minima at the cost of higher gradient variance.
    """
    total       = phi_synth.new_zeros(())
    n_used      = 0
    for k in range(num_classes):
        mask_s = (labels_synth == k)
        if mask_s.sum() < 1:
            continue
        phi_r = phi_real_per_class.get(k, None)
        if phi_r is None or phi_r.size(0) < 1:
            continue
        phi_s = phi_synth[mask_s]                  # (n_s, D)
        phi_r = phi_r.to(phi_s.device)
        if real_batch > 0 and real_batch < phi_r.size(0):
            idx = torch.randint(0, phi_r.size(0), (real_batch,),
                                  device=phi_r.device)
            phi_r = phi_r[idx]
        mu_s = phi_s.mean(dim=0)                   # (D,)
        mu_r = phi_r.mean(dim=0)                   # (D,)
        d    = (mu_s - mu_r).pow(2).sum()          # squared L2 in feature space
        total  = total + d
        n_used += 1
    return total / max(n_used, 1)


def loss_feature_distribution_matching_weighted(
        phi_pool: torch.Tensor,                    # (N, D)
        labels_pool: torch.Tensor,                 # (N,)
        weights: torch.Tensor,                     # (N,) ∈ [0, C]
        phi_real_per_class: dict,
        num_classes: int,
        real_batch: int = 0,
        ) -> torch.Tensor:
    """
    Coreset-mode feature distribution matching with a soft mask c ∈ [0, C]
    on the existing pool.  Matches the c-weighted per-class feature mean
    to the real per-class feature mean.

        L_DM,c = (1/K) Σ_k ‖ (Σ_{i ∈ pool_k} c_i φ_i) / Σ_{i ∈ pool_k} c_i
                              − mean_{j ∈ real_k} φ_j ‖²₂

    With h fixed in coreset mode the weighted mean is differentiable wrt c.
    """
    total  = phi_pool.new_zeros(())
    n_used = 0
    for k in range(num_classes):
        mask = (labels_pool == k)
        if mask.sum() < 1:
            continue
        phi_r = phi_real_per_class.get(k, None)
        if phi_r is None or phi_r.size(0) < 1:
            continue
        phi_r = phi_r.to(phi_pool.device)
        if real_batch > 0 and real_batch < phi_r.size(0):
            idx = torch.randint(0, phi_r.size(0), (real_batch,),
                                  device=phi_r.device)
            phi_r = phi_r[idx]
        phi_k = phi_pool[mask]                     # (N_k, D)
        w_k   = weights[mask]                      # (N_k,)
        w_sum = w_k.sum() + 1e-8
        mu_pool = (w_k.unsqueeze(1) * phi_k).sum(dim=0) / w_sum    # (D,)
        mu_real = phi_r.mean(dim=0)                                # (D,)
        d       = (mu_pool - mu_real).pow(2).sum()
        total  = total + d
        n_used += 1
    return total / max(n_used, 1)


def loss_L4_ce(logits: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
    """
    CE primal-feasibility analog: keep synthetic x_i correctly classified
    by minimising squared per-sample cross-entropy:

        L4_ce  =  Σ_i [ −log p_i^{(y_i)} ]²

    Independent of λ.  In synthetic mode this anchors each x_i to its
    assigned class — without it, the searcher can drift x_i across the
    decision boundary while L1_ce stays satisfied (analogous to the
    primal-feasibility issue in SVM mode).
    """
    log_p = torch.log_softmax(logits, dim=1)
    nll   = -log_p.gather(1, labels.unsqueeze(1)).squeeze(1)
    return nll.pow(2).sum()


def ce_grad_norm_proxy(logits: torch.Tensor,
                        phi:    torch.Tensor,
                        labels: torch.Tensor) -> torch.Tensor:
    """
    EL2N / per-sample gradient-norm proxy for the CE method:

        c_i  =  ‖∇_{w_L} L_CE,i‖_F²
              =  ‖p_i − e_{y_i}‖² · ‖φ_i‖²

    High score = hard sample (misclassified or low-confidence).
    Low  score = easy interior sample.  Used as the one-pass coreset
    score under `--coreset_method proxy --method ce`.
    """
    E = _ce_residual(logits, labels)                  # (N, K)
    return E.pow(2).sum(dim=1) * phi.pow(2).sum(dim=1)


def loss_L4(w_L: torch.Tensor,
            b: torch.Tensor,
            y: torch.Tensor,
            phi: torch.Tensor) -> torch.Tensor:
    """
    L4 — KKT primal feasibility:   y_i (⟨w, φ(x_i)⟩ − b) − 1  ≥  0

    Penalises configurations where any synthetic x_i has crossed to
    the wrong side of the SVM margin, using a squared hinge:

        L4 = Σ_{i, k} [ max(0, 1 − y_ik (⟨w_L[k], φ_i⟩ − b_k)) ]²

    Conceptually this IS the SVM primal training loss, but here it
    pulls the *data* (synthetic x_i) toward feasibility while the
    weights stay frozen.  Without it, L1 / L3 / classification-CE
    can be satisfied in pathological ways (e.g. x_i drifting deep
    into another class while still landing on a low CE because the
    network is uncertain there).
    """
    logits   = phi @ w_L.T                                # (N, K)
    margin   = y * (logits - b.unsqueeze(0)) - 1.0        # (N, K)
    return torch.relu(-margin).pow(2).sum()


# ──────────────────────────────────────────────────────────────────────────────
# Coreset-specific c regularisers
# ──────────────────────────────────────────────────────────────────────────────

def loss_c_l1(c: torch.Tensor) -> torch.Tensor:
    """
    L1 norm on dual coefficients: Σ_i |c_i|.

    Unlike L2 (which shrinks all c_i uniformly), L1 induces *sparsity*:
    the optimiser prefers solutions where a small number of c_i are large
    and the rest are driven to zero.  This is the natural regulariser for
    coreset selection — it embodies the SVM dual constraint Σ c_i = const
    and identifies the true support vectors as the non-zero entries.
    """
    return c.abs().sum()


def loss_c_entropy(c: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Negative entropy of the normalised c distribution: Σ p_i log p_i.

    p_i = c_i / Σ_j c_j  (treat c as an un-normalised distribution).

    *Minimising* this loss maximises entropy, spreading weight across all
    pool candidates early in training before L1 sparsity or resampling
    concentrate it on the best ones.  Used as a warm-up regulariser:
    high weight early → zero weight once sparsity takes over.
    """
    p = c / (c.sum() + eps)
    return (p * (p + eps).log()).sum()   # negative entropy (minimise = maximise H)


def loss_boundary_proximity(c: torch.Tensor,
                             phi: torch.Tensor,
                             w_L: torch.Tensor,
                             b: torch.Tensor,
                             y: torch.Tensor,
                             sigma: float = 1.0) -> torch.Tensor:
    """
    Coreset selection loss: reward large c_i for samples near the
    decision boundary (margin ≈ 0) and small c_i for interior samples.

        w_i     = exp(−margin_i² / σ²)    # proximity weight, peaks at boundary
        L       = −Σ_i c_i · w_i          # maximise weighted sum

    Minimising this loss (with gradient descent) pushes c_i up for
    boundary samples and lets the entropy regulariser push others down.

    The gradient ∂L/∂c_i = −w_i is different per sample and has the
    correct sign: boundary samples (w_i ≈ 1) get pushed up,
    interior samples (w_i ≈ 0) get no push and are suppressed by lreg.

    sigma controls the bandwidth — how close to the boundary a sample
    must be to get a large weight.  Smaller σ = stricter selection.
    """
    logits = phi @ w_L.T                           # (N, K)  — constant
    margin = y * (logits - b.unsqueeze(0)) - 1.0  # (N, K)
    # Use the worst-case (min) margin across classes per sample
    margin_per_sample = margin.min(dim=1).values   # (N,)
    proximity = torch.exp(-margin_per_sample.pow(2) / (sigma ** 2 + 1e-8))
    return -(c * proximity).sum()

# ──────────────────────────────────────────────────────────────────────────────
# Shared regularisers
# ──────────────────────────────────────────────────────────────────────────────

def loss_classification(model: nn.Module,
                        x: torch.Tensor,
                        labels: torch.Tensor,
                        temperature: float = 1.0) -> torch.Tensor:
    """
    Cross-entropy loss ensuring each x_i is confidently classified as y_i
    by the frozen reference network.

    This is the most important loss for downstream training quality:
    it guarantees the synthetic images are genuine class representatives,
    not just SVM-condition satisfiers that the frozen net happens to place
    near a decision boundary.

        L_cls = − (1/N) Σ_i log p(y_i | x_i)

    where p is the frozen network's softmax output.
    Temperature < 1 sharpens the target; temperature > 1 softens it.
    """
    logits    = model(x)                                        # (N, K)
    log_probs = F.log_softmax(logits / temperature, dim=-1)     # (N, K)
    return F.nll_loss(log_probs, labels)


def loss_inter_class_diversity(phi: torch.Tensor,
                                labels: torch.Tensor,
                                num_classes: int,
                                margin: float = 1.0) -> torch.Tensor:
    """
    Pushes the mean feature vector of different classes apart.

    For each pair of classes (a, b), penalise when their centroid distance
    in feature space is less than `margin`:

        L_div = Σ_{a≠b} max(0, margin − ‖μ_a − μ_b‖)

    This prevents all synthetic images from collapsing to the same point
    in feature space regardless of their assigned label.
    """
    # Compute per-class centroids
    centroids = []
    for k in range(num_classes):
        mask = (labels == k)
        if mask.sum() == 0:
            # No sample for this class — use zero centroid
            centroids.append(torch.zeros(phi.size(1), device=phi.device))
        else:
            centroids.append(phi[mask].mean(dim=0))
    centroids = torch.stack(centroids)   # (K, D)

    loss = torch.tensor(0.0, device=phi.device)
    for a in range(num_classes):
        for b in range(a + 1, num_classes):
            dist = (centroids[a] - centroids[b]).norm()
            loss = loss + F.relu(margin - dist)
    return loss


def loss_intra_class_diversity(phi: torch.Tensor,
                                labels: torch.Tensor,
                                num_classes: int,
                                margin: float = 1.0) -> torch.Tensor:
    """
    Penalises within-class COLLAPSE.  For each class k with at least
    two samples, evaluate the mean pairwise feature distance and apply
    a hinge penalty when it falls below `margin`:

        L_intra = Σ_k  max(0,  margin − mean_pair_dist_k)

    Bounded below by 0 — symmetric in spirit with
    `loss_inter_class_diversity` (which also uses a hinge).  Earlier
    versions of this function returned `−mean_pair_dist` directly,
    which was unbounded below: as the synthetic SVs spread further
    apart in feature space, the loss could go arbitrarily negative
    and eventually dominate the KKT residuals (visible as a TOTAL
    loss that decreases below 0 during synthetic-mode optimisation).
    The hinge form prevents that pathology while still preventing
    collapse — the loss is 0 once the within-class mean distance
    exceeds `margin`, and only fires when samples bunch closer than
    that threshold.
    """
    loss = torch.tensor(0.0, device=phi.device)
    for k in range(num_classes):
        mask = (labels == k).nonzero(as_tuple=False).squeeze(1)
        if len(mask) < 2:
            continue
        feats = phi[mask]                          # (M, D)
        sq = (feats.unsqueeze(0) - feats.unsqueeze(1)).pow(2).sum(-1)  # (M, M)
        M = len(mask)
        off_diag    = sq.sum() - sq.diagonal().sum()
        mean_sq     = off_diag / (M * (M - 1))
        mean_dist   = mean_sq.clamp(min=1e-12).sqrt()
        loss        = loss + F.relu(margin - mean_dist)
    return loss


def loss_Lreg(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Lreg = ‖x‖² + ‖c‖²"""
    return x.pow(2).sum() + c.pow(2).sum()


def loss_tv(img: torch.Tensor) -> torch.Tensor:
    """L1 total variation per pixel."""
    tv_h = F.l1_loss(img[:, :, 1:, :], img[:, :, :-1, :])
    tv_w = F.l1_loss(img[:, :, :, 1:], img[:, :, :, :-1])
    H, W = img.shape[2], img.shape[3]
    return (tv_h + tv_w) / (H * W)


def loss_alpha_norm(img: torch.Tensor) -> torch.Tensor:
    """Sum of per-sample L2 norms (penalises large-magnitude images)."""
    flat = img.view(img.size(0), -1)
    return torch.norm(flat, dim=1, p=2).sum()


def loss_pixel_range(img: torch.Tensor) -> torch.Tensor:
    """Soft penalty keeping pixel values in [0, 1] via ELU."""
    above = (F.elu(-10.0 * (1.0 - img)) + 1.0).mean()
    below = (F.elu(-100.0 * img) + 1.0).mean()
    return above + below