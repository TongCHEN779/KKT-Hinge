"""
searcher.py
===========
Inverse-SVM searcher (classwise hard labels only).

Two operational modes
─────────────────────
  synthetic   Jointly optimise x_i AND c_i with hard labels y_i fixed.
  coreset     Fix x_i to a real dataset; optimise ONLY c_i.

Two loss methods (synthetic mode)
──────────────────────────────────
  kkt         L1 + L2 + L3 + Lreg (KKT stationarity conditions).
  ce          KKT analog for cross-entropy: induced Lagrangian on the
              last-layer gradient ‖Σ λ_i (p_i − e_{y_i}) φ_i^T‖² (L1_ce)
              with optional primal-feasibility CE anchor (L4_ce).
              Coreset proxy: per-sample ‖∇_{w_L} L_CE‖² (GraNd / EL2N).

Labels are always classwise: each x_i is anchored to a fixed integer
target y_i and the classification CE loss enforces it.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.optim as optim

from losses import (
    ys_pm1,
    loss_L1, loss_L2, loss_L3, loss_L4, loss_Lreg,
    loss_L1_ww, loss_L2_ww, loss_L3_ww, loss_L4_ww, _ww_pair_margin,
    loss_L1_ce, loss_L4_ce, ce_grad_norm_proxy,
    loss_L1_threshold, per_sample_ce,
    hinge_proxy_values,
    loss_margin_distribution_matching,
    loss_margin_distribution_matching_weighted,
    loss_feature_distribution_matching,
    loss_feature_distribution_matching_weighted,
    loss_tv, loss_alpha_norm, loss_pixel_range,
    loss_classification, loss_inter_class_diversity, loss_intra_class_diversity,
    loss_boundary_proximity,
)
from data_utils import sample_init_x


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SearchConfig:
    # ── mode & method ─────────────────────────────────────────────────────
    mode:       Literal["synthetic", "coreset"]               = "synthetic"
    # method:
    #   "kkt" : SVM-style KKT residuals on hinge loss
    #           (L1 stationarity + L3 complementary slackness +
    #            L4 primal feasibility, with c ∈ [0, C] dual feasibility
    #            via sigmoid clamp).
    #   "ce"  : CE-loss analog with weighted gradient stationarity
    #           ‖Σ_i c_i ∇_{w_L} L_CE(x_i, θ)‖²_F  +  GraNd-style proxy
    #           as auxiliary signal.  CE training is unconstrained, so
    #           there's no L3 / L4 analog — the only KKT condition is
    #           weighted gradient stationarity.
    #   "threshold" : KKT of the threshold-feasibility problem
    #           min ‖W‖²  s.t.  ℓ_CE,i ≤ ε  ∀ i.
    #           Stationarity:   W + Σ_i α_i (p_i − e_{y_i}) φ_i^T = 0
    #           Comp. slack:    α_i · (ℓ_CE,i − ε) = 0  →  sparse α
    #           Produces α_i ≥ 0 supported on samples with ℓ_CE,i ≥ ε,
    #           giving a natural "active set" coreset structure for CE.
    #   "match" : Margin Distribution Matching (MDM).  Matches the
    #           per-class distribution of the hinge proxy
    #               h(x) = f_{y_i}(x) − max_{k≠y_i} f_k(x) − target_margin
    #           between synthetic (or weighted real) data and real data,
    #           via 1-D 1-Wasserstein distance.  DC-style objective —
    #           matches the *task-relevant* projection of the feature
    #           distribution rather than the full features.  Synthetic
    #           mode: optimise x to match per-class h-distribution;
    #           c is post-processed as the boundary proxy on final x.
    #           Coreset mode: optimise c (soft mask) on existing data so
    #           the weighted h-distribution matches; sparsity from L1.
    method:     Literal["kkt", "ce", "threshold", "match"] = "kkt"
    # multiclass formulation:
    #   "ovr" : one-vs-rest hinge, one constraint per (sample, class) with
    #           the requirement  y_pm1 · (logit − b) > 1.  Original code.
    #           Equivalent to WW for K = 2.
    #   "ww"  : Weston-Watkins / Crammer-Singer pair hinge, one constraint
    #           per (sample, k ≠ y_i) requiring  f_{y_i}(x) − f_k(x) > 1.
    #           Matches what `multiclass_hinge_loss` trains the network on
    #           and is the principled multi-class SVM formulation.
    multiclass: Literal["ovr", "ww"] = "ovr"

    # ── problem size ──────────────────────────────────────────────────────
    num_support: int  = 20
    num_classes: int  = 10
    C:     float      = 1.0
    c_min: float      = 0.0

    # ── label strategy ────────────────────────────────────────────────────
    label_strategy: Literal["balanced", "random", "fixed"] = "balanced"
    fixed_labels:   Optional[torch.Tensor]                  = None

    # ── initialisation ────────────────────────────────────────────────────
    init_mode:     Literal["gaussian", "data"] = "gaussian"
    x_sigma:       float = 0.1
    init_x_pool:   Optional[torch.Tensor] = None
    init_x_pool_y: Optional[torch.Tensor] = None

    # ── optimisation ──────────────────────────────────────────────────────
    steps:          int   = 3000
    lr_x:           float = 1e-2
    lr_c:           float = 1e-2
    log_every:      int   = 200
    seed:           int   = 42
    # save (step, x, c) every N steps for animation; 0 = off
    snapshot_every: int   = 0

    # ── KKT weights ───────────────────────────────────────────────────────
    # L1 : primal weight stationarity      ‖w_L − Σ c_i y_i φ_i‖²
    # L2 : feature stationarity            ‖∇_{w_{1:L-1}} Q‖²   (expensive)
    # L3 : complementary slackness         Σ [c_i (y(⟨w,φ⟩−b)−1)]²
    # L4 : primal feasibility              Σ [max(0, 1 − y(⟨w,φ⟩−b))]²
    #      keeps synthetic x_i on the correct side of the SVM margin
    lambda_L1:  float = 1.0
    lambda_L2:  float = 0.0   # expensive; disabled by default
    lambda_L3:  float = 1.0
    lambda_L4:  float = 1.0   # NEW: primal feasibility (margin barrier)
    # Auxiliary boundary-proximity signal for the coreset optimiser.
    # Default 0 → pure KKT (L1 + L3 + entropy).  Set > 0 to add the
    # proxy-style "−Σ c_i exp(−margin²/σ²)" term as a curriculum signal.
    lambda_boundary: float = 0.0
    lambda_reg: float = 1e-3

    # ── threshold method (method="threshold") ─────────────────────────────
    # Threshold ε on the per-sample CE loss ℓ_CE,i = −log p_{y_i}(x_i).
    #
    # threshold_quantile : pick ε so that the top (1 − q) fraction of
    #     samples are "active" (constraint tight, α_i ≥ 0 allowed).  e.g.
    #     q = 0.7 puts the top 30 % by CE loss into the active set.
    #     Adapts to the network's loss distribution automatically.
    # threshold_eps      : explicit absolute threshold ε in nats.  Set > 0
    #     to override threshold_quantile.  Useful when comparing models
    #     trained to different CE optima.
    # threshold_lambda_slack : weight on the complementary-slackness
    #     penalty Σ_i [α_i · max(0, ε − ℓ_CE,i)]².  Higher → stricter
    #     sparsity (α_i must vanish on samples below threshold).
    threshold_quantile:     float = 0.7
    threshold_eps:          float = 0.0
    threshold_lambda_slack: float = 1.0

    # ── match method (method="match") ─────────────────────────────────────
    # Margin Distribution Matching (MDM).  Synthetic / coreset variant
    # of DM that matches the per-class hinge-proxy distribution.
    #
    # match_distance     : "wasserstein" (default) or "moments".
    # match_target_margin: target_margin in h(x) = f_y − max_{k≠y} f_k − T.
    # match_n_quantiles  : grid resolution for 1-D W_1 estimate.
    # match_real_pool    : tensor of real data used as the reference
    #     distribution.  Required.  In synthetic mode this is typically
    #     `cfg.init_x_pool` (also used to initialise x); in coreset mode
    #     it IS the pool we're selecting from.
    # match_real_labels  : (N_real,) labels for match_real_pool.
    # match_lambda_l1    : (coreset) L1 sparsity weight on c.
    match_distance:      Literal["mean", "moments", "wasserstein"] = "mean"
    match_target_margin: float = 1.0
    match_n_quantiles:   int   = 256
    match_real_pool:     Optional[torch.Tensor] = None
    match_real_labels:   Optional[torch.Tensor] = None
    match_lambda_l1:     float = 0.01
    # Per-class real-data batch size for matching.  0 (default) means
    # "use the full cached real-data distribution as the matching target"
    # (deterministic full-data target — converges to a point and stops).
    # Positive value means "sample N indices per class fresh every
    # iteration" (mini-batched DM-style — stochastic target injects
    # gradient noise that helps escape local optima).  Typical: 256.
    match_real_batch:    int   = 0
    # What to match: hinge proxies, mean features (original DM), or both.
    #   hinge   : (μ_h^real − μ_h^synth)²  per class                (default)
    #   feature : ‖μ_φ^real − μ_φ^synth‖²₂  per class               (DM)
    #   both    : hinge + match_lambda_feature · feature
    # The "both" mode adds a relative weight on the feature term so
    # users can tune the trade-off; hinge term keeps weight 1.
    match_target:         Literal["hinge", "feature", "both"] = "hinge"
    match_lambda_feature: float = 1.0

    # ── Coreset selection / projection ──────────────────────────────────────
    # Controls how the active coreset membership evolves during optimisation.
    #
    # "none"      No projection.  All pool samples keep a non-zero c_i and
    #             the coreset is read out at the end by ranking c_i.
    #             (original behaviour)
    #
    # "topk"      After every opt_c.step(), zero out all c_raw values
    #             except the top coreset_size by current c magnitude.
    #             The active set shrinks to exactly coreset_size entries
    #             within the first few steps and then updates every step.
    #
    # "threshold" Zero out any c_raw whose sigmoid value is below
    #             coreset_threshold * C.  The active set size is adaptive.
    #
    # projection_start_frac : delay projection until this fraction of
    #     steps has passed.  Useful to let c_i values differentiate
    #     before hard sparsification kicks in (e.g. 0.1 = first 10%).
    # bandwidth for boundary proximity loss (smaller = stricter boundary selection)
    coreset_sigma:           float = 1.0
    coreset_projection:      Literal["none", "topk", "threshold"] = "none"
    coreset_size:            int   = 0      # used by "topk"; 0 = use all
    coreset_threshold:       float = 0.05   # used by "threshold"; fraction of C
    projection_start_frac:   float = 0.05   # wait this long before projecting

    # ── Warmup schedule (KKT synthetic mode only) ─────────────────────────
    # warmup_mode : "none"   – constant weights throughout (default)
    #               "linear" – each weight ramps linearly from 0 to its
    #                          full value over [start_frac, end_frac]
    #               "cosine" – smooth cosine ramp over the same window,
    #                          avoids gradient shocks at ramp boundaries
    #
    # Per-term start fractions (fraction of total steps at which the term
    # begins ramping in).  Encodes the ordering:
    #   cls / L3 first  → anchor x to the correct side of the boundary
    #   L1 delayed      → collective feature reconstruction, safe once x anchored
    #   L2 most delayed → curvature / Hessian signal, meaningful only late
    #
    # end_frac: fraction of total steps at which all terms reach full weight.
    warmup_mode:        Literal["none", "linear", "cosine"] = "none"
    warmup_end_frac:    float = 0.5    # all terms at full weight by this fraction
    warmup_start_cls:   float = 0.0    # classification loss: on from step 1
    warmup_start_L3:    float = 0.0    # complementary slackness: on from step 1
    warmup_start_L4:    float = 0.0    # primal feasibility: on from step 1
    warmup_start_L1:    float = 0.25   # primal stationarity: delayed
    warmup_start_L2:    float = 0.5    # feature stationarity: most delayed
    warmup_start_reg:   float = 0.0    # regularisation: on from step 1
    warmup_start_div:   float = 0.0    # diversity losses: on from step 1

    # ── Image-only priors (active when scales > 0) ───────────────────────
    tv_scale:            float = 1.0
    alpha_scale:         float = 1e-5
    pixel_scale:         float = 1.0

    # ── Quality / diversity losses ────────────────────────────────────────
    lambda_cls:        float = 1.0    # CE(f(x_i), y_i); dominant quality signal
    lambda_div_inter:  float = 0.1    # inter-class centroid repulsion
    lambda_div_intra:  float = 0.01   # intra-class feature spread
    cls_temperature:   float = 1.0    # temperature for classification CE

    # ── Synthetic-mode label re-sync (rescue stray SVs) ───────────────────
    # Re-label any synthetic x_i whose current network prediction strongly
    # disagrees with its assigned y_i.  This is a CORRECTION, not a free
    # label: the classification anchor still functions for the (large)
    # majority of points whose labels stay put.
    #   condition: argmax(f(x_i)) != y_i  AND  max softmax > relabel_threshold
    #
    # relabel_every : int N  → check every N steps
    #                 "end"  → check once at the final optimisation step
    #                 0      → disabled (default)
    relabel_every:     Union[int, str] = 0
    relabel_threshold: float = 0.9


# ─────────────────────────────────────────────────────────────────────────────
# Result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    x:        torch.Tensor                   # (N, *input_shape)
    c:        torch.Tensor                   # (N,) dual coefficients
    labels:   torch.Tensor                   # (N,) hard integer labels (final)
    losses:   dict = field(default_factory=dict)
    history:  list = field(default_factory=list)
    # snapshots: list of dicts {step, x, c, labels} captured during
    # optimisation when SearchConfig.snapshot_every > 0.  Used for GIF.
    snapshots: list = field(default_factory=list)
    # relabel_log: list of (step, n_changed) tuples emitted whenever
    # the synthetic-mode label re-sync corrected at least one stray SV.
    relabel_log: list = field(default_factory=list)
    # initial_labels: the labels at the START of optimisation, BEFORE
    # any re-sync.  Compare to `labels` to identify which points got
    # corrected.  None for results that don't have a notion of initial
    # labels (e.g. proxy-only coreset).
    initial_labels: Optional[torch.Tensor] = None


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _zero(ref: torch.Tensor) -> torch.Tensor:
    """Differentiable zero on the same device as ref."""
    return ref.sum() * 0.0


def _log(step: int, total: float, parts: dict) -> None:
    s = "  ".join(f"{k}={v:.4f}" for k, v in parts.items())
    print(f"step {step:5d} | total={total:.5f}  {s}")


# ─────────────────────────────────────────────────────────────────────────────
# Searcher
# ─────────────────────────────────────────────────────────────────────────────

class InverseSVMSearch:
    """
    Unified inverse-SVM searcher.

    model must expose: .phi(x), .feature_extractor, .w_L, forward(x).
    See train_hinge.py for the reference architecture.
    """

    def __init__(self,
                 model: nn.Module,
                 input_shape: Tuple[int, ...],
                 config: Optional[SearchConfig] = None):
        self.model       = model
        self.input_shape = input_shape
        self.cfg         = config or SearchConfig()
        for p in model.parameters():
            p.requires_grad_(False)

    # ─────────────────────────────────────────────────────────────────────
    # Public entry
    # ─────────────────────────────────────────────────────────────────────

    def fit(self, device: Optional[torch.device] = None) -> SearchResult:
        if device is None:
            device = next(self.model.parameters()).device
        self.model.to(device).eval()
        torch.manual_seed(self.cfg.seed)
        print(f"[search] mode={self.cfg.mode}  method={self.cfg.method}")
        if self.cfg.mode == "coreset":
            return self._fit_coreset(device)
        return self._fit_synthetic(device)

    # ─────────────────────────────────────────────────────────────────────
    # Synthetic
    # ─────────────────────────────────────────────────────────────────────

    def _fit_synthetic(self, device: torch.device) -> SearchResult:
        cfg   = self.cfg
        model = self.model
        N     = cfg.num_support

        # Clone so we can mutate in-place during periodic re-labelling.
        hard_labels      = self._make_hard_labels(N, device).clone()
        hard_labels_init = hard_labels.cpu().clone()   # for relabel diff
        init_labels      = hard_labels.cpu()

        x     = self._init_x(N, init_labels, device)
        c_raw = torch.full((N,), cfg.C / 2, device=device, requires_grad=True)
        b     = torch.zeros(cfg.num_classes, device=device, requires_grad=True)

        opt_x = optim.Adam([x, b], lr=cfg.lr_x)
        opt_c = optim.Adam([c_raw], lr=cfg.lr_c)

        w_L         = model.w_L.detach()
        history     = []
        relabel_log = []

        for step in range(1, cfg.steps + 1):
            opt_x.zero_grad()
            opt_c.zero_grad()

            c     = self._clamp_c(c_raw)
            y_pm1 = ys_pm1(hard_labels, cfg.num_classes)

            if cfg.method == "kkt":
                loss, parts = self._kkt_synthetic(
                    model, x, c, y_pm1, w_L, b, hard_labels, step)
            elif cfg.method == "threshold":
                loss, parts = self._threshold_synthetic(
                    model, x, c, w_L, hard_labels, step)
            elif cfg.method == "match":
                loss, parts = self._match_synthetic(
                    model, x, c, hard_labels, step)
            else:
                loss, parts = self._ce_synthetic(
                    model, x, c, hard_labels, step)

            loss.backward()
            opt_x.step()
            opt_c.step()
            with torch.no_grad():
                c_raw.clamp_(-10.0, 10.0)

            # ── Periodic / end-of-run label re-sync ──────────────────────
            # Rescue stray SVs whose anchor failed: only re-label points
            # the network now confidently disagrees with.  Most points
            # keep their original y_i so the classification anchor still
            # works as a per-point gradient signal.
            should_relabel = (
                (isinstance(cfg.relabel_every, int)
                    and cfg.relabel_every > 0
                    and step % cfg.relabel_every == 0)
                or (cfg.relabel_every == "end" and step == cfg.steps)
            )
            if should_relabel:
                with torch.no_grad():
                    probs       = torch.softmax(model(x.detach()), dim=-1)
                    conf, pred  = probs.max(dim=1)
                    wrong       = (pred != hard_labels) & (conf > cfg.relabel_threshold)
                    n_changed   = int(wrong.sum())
                    if n_changed > 0:
                        hard_labels[wrong] = pred[wrong]
                        relabel_log.append((step, n_changed))
                        print(f"  [relabel @ step {step}] corrected "
                              f"{n_changed} stray SV(s)")

            if step % cfg.log_every == 0 or step == 1:
                entry = {"step": step, "total": loss.item(), **parts}
                history.append(entry)
                _log(step, loss.item(), parts)

            # Snapshot at every snapshot_every step, plus step 1 (initial
            # state) and the FINAL step (so any end-of-run re-labelling is
            # visible in the GIF / final plot even when steps isn't an
            # exact multiple of snapshot_every).
            if cfg.snapshot_every > 0 and (
                step % cfg.snapshot_every == 0
                or step == 1
                or step == cfg.steps
            ):
                _snap = {
                    "step":   step,
                    "x":      x.detach().cpu().clone(),
                    "c":      self._clamp_c(c_raw).detach().cpu().clone(),
                    "labels": hard_labels.detach().cpu().clone(),
                }
                if not hasattr(self, "_snapshots"):
                    self._snapshots = []
                self._snapshots.append(_snap)

        return self._make_result(x, c_raw, hard_labels, history,
                                 relabel_log=relabel_log,
                                 initial_labels=hard_labels_init)

    def _project_coreset(self, c_raw: torch.Tensor,
                          step: int, N: int) -> None:
        """
        Apply sparse projection to c_raw in-place so only a subset of
        pool samples remain active (c_i > 0) after each gradient step.

        Called after opt_c.step() inside the coreset loop.
        No-op when coreset_projection="none" or before projection_start_frac.

        topk:
          Keep the top-coreset_size entries by |c_raw|; set the rest to
          a large negative value so sigmoid(c_raw) ≈ 0.  Using -10 is
          safe because c_raw is already clamped to [-10, 10] afterwards.

        threshold:
          Zero out (set to -10) any entry whose effective c value,
          sigmoid(c_raw) * C, is below coreset_threshold * C.
          Equivalently: keep entries where sigmoid(c_raw) > coreset_threshold.
          The threshold in c_raw space is logit(coreset_threshold).
        """
        cfg = self.cfg
        if cfg.coreset_projection == "none":
            return
        if step / max(cfg.steps, 1) < cfg.projection_start_frac:
            return   # too early — let c_i differentiate first

        with torch.no_grad():
            if cfg.coreset_projection == "topk":
                k = cfg.coreset_size if cfg.coreset_size > 0 else N
                k = min(k, N)
                # Find the k-th largest value as threshold
                topk_vals = torch.topk(c_raw, k, largest=True).values
                cutoff    = topk_vals[-1]
                # Zero out everything below the cutoff
                mask = c_raw < cutoff
                c_raw[mask] = -10.0

            elif cfg.coreset_projection == "threshold":
                import math
                thr = cfg.coreset_threshold
                # sigmoid(c_raw) < thr  ⟺  c_raw < logit(thr)
                logit_thr = math.log(thr / (1.0 - thr + 1e-12))
                mask = c_raw < logit_thr
                c_raw[mask] = -10.0


    # ─────────────────────────────────────────────────────────────────────
    # Coreset
    # ─────────────────────────────────────────────────────────────────────

    def _fit_coreset(self, device: torch.device) -> SearchResult:
        cfg   = self.cfg
        model = self.model

        assert cfg.init_x_pool is not None, \
            "coreset mode requires init_x_pool in SearchConfig"

        x = cfg.init_x_pool.to(device).float().detach()
        x.requires_grad_(False)
        N = x.size(0)

        # Precompute phi once (x never changes)
        with torch.no_grad():
            phi_fixed = model.phi(x).detach()   # (N, D)

        # Resolve hard labels (classwise: use real labels, fall back to argmax)
        if cfg.init_x_pool_y is not None:
            hard_labels = cfg.init_x_pool_y.to(device).long()
        else:
            with torch.no_grad():
                hard_labels = model(x).argmax(dim=1)

        # Initialise c_raw so sigmoid(c_raw)*C ≈ C/2 for all i.
        # logit(0.5) = 0.0 gives c_i = C/2 exactly.
        # Use a moderate noise scale (not 0.01) so the per-sample
        # symmetry is broken at init.  With std=0.01 every c_i starts
        # within 0.0025 of 0.5, and the entropy regulariser can re-
        # equalise them faster than the boundary loss differentiates
        # them.  std=0.5 spreads c_i over roughly [0.38, 0.62] at init
        # while keeping every entry well inside the non-saturated
        # region of sigmoid (gradients still flow strongly).
        torch.manual_seed(cfg.seed)
        c_raw = torch.randn(N, device=device) * 0.5    # N(0, 0.5)
        c_raw = c_raw.detach().requires_grad_(True)
        b     = torch.zeros(cfg.num_classes, device=device, requires_grad=True)
        opt_x = optim.Adam([b], lr=cfg.lr_x)
        opt_c = optim.Adam([c_raw], lr=cfg.lr_c)

        w_L     = model.w_L.detach()
        history = []

        for step in range(1, cfg.steps + 1):
            opt_x.zero_grad()
            opt_c.zero_grad()

            c     = self._clamp_c(c_raw)
            if cfg.method == "ce":
                # Cache logits once (phi is already cached in phi_fixed)
                logits_fixed = phi_fixed @ w_L.T
                loss, parts = self._ce_coreset(
                    c, phi_fixed, logits_fixed, hard_labels)
            elif cfg.method == "threshold":
                logits_fixed = phi_fixed @ w_L.T
                loss, parts = self._threshold_coreset(
                    c, phi_fixed, logits_fixed, w_L, hard_labels)
            elif cfg.method == "match":
                logits_fixed = phi_fixed @ w_L.T
                loss, parts = self._match_coreset(
                    c, logits_fixed, phi_fixed, hard_labels)
            else:
                y_pm1 = ys_pm1(hard_labels, cfg.num_classes).to(device)
                loss, parts = self._kkt_coreset(
                    c, phi_fixed, y_pm1, w_L, b, hard_labels=hard_labels)

            loss.backward()
            opt_x.step()
            opt_c.step()
            with torch.no_grad():
                c_raw.clamp_(-10.0, 10.0)
            # Sparse projection: zero out non-selected samples so the
            # active coreset membership changes across iterations.
            self._project_coreset(c_raw, step, N)

            if step % cfg.log_every == 0 or step == 1:
                # Log active set size when projection is on
                if cfg.coreset_projection != "none":
                    with torch.no_grad():
                        n_active = int((self._clamp_c(c_raw) > cfg.C * 0.01).sum())
                    parts["active"] = n_active
                entry = {"step": step, "total": loss.item(), **parts}
                history.append(entry)
                _log(step, loss.item(), parts)

            if cfg.snapshot_every > 0 and (step % cfg.snapshot_every == 0 or step == 1):
                _snap = {
                    "step":   step,
                    "x":      x.detach().cpu().clone(),
                    "c":      self._clamp_c(c_raw).detach().cpu().clone(),
                    "labels": hard_labels.detach().cpu().clone(),
                }
                if not hasattr(self, "_snapshots"):
                    self._snapshots = []
                self._snapshots.append(_snap)

        return self._make_result(x, c_raw, hard_labels, history)

    # ─────────────────────────────────────────────────────────────────────
    # KKT — synthetic
    # ─────────────────────────────────────────────────────────────────────


    def _warmup(self, step: int) -> dict:
        """
        Return effective lambda weights for the current step.

        warmup_mode="none"   — constant weights throughout (default).
        warmup_mode="linear" — each term ramps from 0 to full lambda over
                               [start_frac * T, end_frac * T].
        warmup_mode="cosine" — same window but with a smooth cosine ramp,
                               avoiding gradient shocks at ramp boundaries.

        Default start fractions encode the safe ordering:
          cls=0, L3=0, reg=0, div=0  → anchor x to correct class from step 1
          L1=0.25                    → delayed; label-agnostic for x alone
          L2=0.50                    → most delayed; curvature signal
        """
        cfg = self.cfg
        if cfg.warmup_mode == "none":
            return {
                "lambda_cls":       cfg.lambda_cls,
                "lambda_L1":        cfg.lambda_L1,
                "lambda_L2":        cfg.lambda_L2,
                "lambda_L3":        cfg.lambda_L3,
                "lambda_L4":        cfg.lambda_L4,
                "lambda_reg":       cfg.lambda_reg,
                "lambda_div_inter": cfg.lambda_div_inter,
                "lambda_div_intra": cfg.lambda_div_intra,
            }

        import math as _math
        f = step / max(cfg.steps, 1)
        e = cfg.warmup_end_frac

        def _scale(s: float) -> float:
            """Interpolation scalar for a term with start fraction s."""
            if e <= s:
                return 1.0 if f >= s else 0.0
            t = max(0.0, min(1.0, (f - s) / (e - s)))
            if cfg.warmup_mode == "cosine":
                return 0.5 * (1.0 - _math.cos(_math.pi * t))
            return t  # linear

        return {
            "lambda_cls":       cfg.lambda_cls       * _scale(cfg.warmup_start_cls),
            "lambda_L1":        cfg.lambda_L1        * _scale(cfg.warmup_start_L1),
            "lambda_L2":        cfg.lambda_L2        * _scale(cfg.warmup_start_L2),
            "lambda_L3":        cfg.lambda_L3        * _scale(cfg.warmup_start_L3),
            "lambda_L4":        cfg.lambda_L4        * _scale(cfg.warmup_start_L4),
            "lambda_reg":       cfg.lambda_reg       * _scale(cfg.warmup_start_reg),
            "lambda_div_inter": cfg.lambda_div_inter * _scale(cfg.warmup_start_div),
            "lambda_div_intra": cfg.lambda_div_intra * _scale(cfg.warmup_start_div),
        }

    def _kkt_synthetic(self, model, x, c, y_pm1, w_L, b, cur_labels, step: int = 1):
        cfg = self.cfg
        phi = model.phi(x)
        w   = self._warmup(step)

        if cfg.multiclass == "ww":
            # Build the WW α matrix from the scalar c using the natural
            # split:  α_{i,k} = c_i / (K − 1)  for k ≠ y_i  (uniform mass
            # over wrong classes).  This keeps c scalar (good for ranking)
            # while routing the gradient through PAIR margins, which is
            # what Crammer-Singer-trained networks were optimised for.
            K = cfg.num_classes
            keep = torch.ones((c.size(0), K), device=c.device,
                              dtype=c.dtype)
            keep.scatter_(1, cur_labels.unsqueeze(1), 0.0)
            alpha = c.unsqueeze(1) * keep / max(K - 1, 1)   # (N, K)
            l1 = loss_L1_ww(w_L, alpha, cur_labels, phi)
            l3 = loss_L3_ww(w_L, b, alpha, cur_labels, phi)
            l4 = (loss_L4_ww(w_L, b, cur_labels, phi)
                  if cfg.lambda_L4 > 0 else _zero(c))
            # WW L2  (feature-extractor stationarity)
            #   Σ_k ‖ Σ_i β_{i,k} φ(x_i) ‖²    with
            #   β_{i,k} = δ_{y_i=k} · Σ_ℓ α_{i,ℓ}  −  (1−δ_{y_i=k}) α_{i,k}
            # Derived from primal stationarity of the WW hinge loss wrt θ;
            # reduces exactly to OvR loss_L2 when K = 2.
            l2 = (loss_L2_ww(alpha, cur_labels, model.feature_extractor, x)
                  if cfg.lambda_L2 > 0 else _zero(c))
        else:
            l1   = loss_L1(w_L, c, y_pm1, phi)
            l2   = (loss_L2(c, y_pm1, model.feature_extractor, x)
                    if cfg.lambda_L2 > 0 else _zero(c))
            l3   = loss_L3(w_L, b, c, y_pm1, phi)
            l4   = (loss_L4(w_L, b, y_pm1, phi)
                    if cfg.lambda_L4 > 0 else _zero(c))
        lreg = loss_Lreg(x, c)
        l_cls       = loss_classification(model, x, cur_labels, cfg.cls_temperature)
        l_div_inter = loss_inter_class_diversity(phi, cur_labels, cfg.num_classes)
        l_div_intra = loss_intra_class_diversity(phi, cur_labels, cfg.num_classes)

        loss = (w["lambda_L1"]        * l1
              + w["lambda_L2"]        * l2
              + w["lambda_L3"]        * l3
              + w["lambda_L4"]        * l4
              + w["lambda_reg"]       * lreg
              + w["lambda_cls"]       * l_cls
              + w["lambda_div_inter"] * l_div_inter
              + w["lambda_div_intra"] * l_div_intra)

        parts = {
            "L1": l1.item(), "L2": l2.item(), "L3": l3.item(), "L4": l4.item(),
            "lreg": lreg.item(), "cls": l_cls.item(),
            "div_inter": l_div_inter.item(), "div_intra": l_div_intra.item(),
            "w_cls": w["lambda_cls"] / max(cfg.lambda_cls, 1e-12),
            "w_L1":  w["lambda_L1"]  / max(cfg.lambda_L1,  1e-12),
            "w_L3":  w["lambda_L3"]  / max(cfg.lambda_L3,  1e-12),
            "w_L4":  w["lambda_L4"]  / max(cfg.lambda_L4,  1e-12),
        }
        return loss, parts

    # ─────────────────────────────────────────────────────────────────────
    # Alignment — synthetic
    # ─────────────────────────────────────────────────────────────────────

    def _ce_synthetic(self, model, x, c, cur_labels, step: int = 1):
        """
        CE-method synthetic search.

        For CE-trained networks the KKT condition is just stationarity
            ∇_θ Σ_i L_CE(x_i, θ*) = 0,
        with the induced Lagrangian
            Σ_i λ_i ∇_θ L_CE(x_i, θ*) = 0,    λ_i ≥ 0.

        Restricted to the last layer w_L (where the gradient has the
        clean closed form (p_i − e_{y_i}) ⊗ φ_i):

            L1_ce(λ) = ‖ Σ_i λ_i (p_i − e_{y_i}) φ_i^T ‖_F²

        This is the analog of the SVM L1 stationarity term.  We also
        include an L4_ce **primal-feasibility analog** that keeps the
        synthetic x_i correctly classified — the squared per-sample
        CE loss.  Without it the searcher can drift x_i across the
        decision boundary while L1_ce stays satisfied (analogous to
        the primal-feasibility issue in the hinge KKT version).

        Total synthetic loss:
            λ_L1 · L1_ce  +  λ_L4 · L4_ce
                          +  λ_cls · classification CE
                          +  diversity (inter / intra class)
                          +  image priors (TV / α-norm / pixel range)
                          +  λ_reg · L_reg on x and c
        """
        cfg     = self.cfg
        phi     = model.phi(x)
        logits  = model(x)
        w       = self._warmup(step)

        l1_ce       = loss_L1_ce(logits, phi, c, cur_labels,
                                  gradient_match=False)
        l4_ce       = (loss_L4_ce(logits, cur_labels)
                       if cfg.lambda_L4 > 0 else _zero(c))
        lreg        = loss_Lreg(x, c)
        l_cls       = loss_classification(model, x, cur_labels, cfg.cls_temperature)
        l_div_inter = loss_inter_class_diversity(phi, cur_labels, cfg.num_classes)
        l_div_intra = loss_intra_class_diversity(phi, cur_labels, cfg.num_classes)

        # Image-only priors — skip on non-image inputs.
        l_tv    = loss_tv(x)         if cfg.tv_scale    > 0 else _zero(x)
        l_alpha = loss_alpha_norm(x) if cfg.alpha_scale > 0 else _zero(x)
        l_pixel = loss_pixel_range(x) if cfg.pixel_scale > 0 else _zero(x)

        loss = (w["lambda_L1"]        * l1_ce
              + w["lambda_L4"]        * l4_ce
              + w["lambda_reg"]       * lreg
              + w["lambda_cls"]       * l_cls
              + w["lambda_div_inter"] * l_div_inter
              + w["lambda_div_intra"] * l_div_intra
              + cfg.tv_scale          * l_tv
              + cfg.alpha_scale       * l_alpha
              + cfg.pixel_scale       * l_pixel)

        parts = {
            "L1_ce":     l1_ce.item(),
            "L4_ce":     float(l4_ce.item()) if cfg.lambda_L4 > 0 else 0.0,
            "lreg":      lreg.item(),
            "cls":       l_cls.item(),
            "div_inter": l_div_inter.item(),
            "div_intra": l_div_intra.item(),
            "tv":        l_tv.item(),
            "alpha":     l_alpha.item(),
            "pixel":     l_pixel.item(),
            "w_cls":     w["lambda_cls"] / max(cfg.lambda_cls, 1e-12),
            "w_L1":      w["lambda_L1"]  / max(cfg.lambda_L1,  1e-12),
        }
        return loss, parts

    # ─────────────────────────────────────────────────────────────────────
    # CE — coreset (phi & logits fixed, only λ optimised)
    # ─────────────────────────────────────────────────────────────────────

    def _ce_coreset(self, c, phi, logits, hard_labels):
        """
        Coreset CE-method loss for FIXED data + FIXED weights.

        Optimises λ (= the c parameter; same name kept for consistency)
        to satisfy the WEIGHTED gradient-stationarity condition

            ‖ Σ_i (λ_i − 1) (p_i − e_{y_i}) φ_i^T ‖_F²   →   0

        i.e. find sparse λ whose weighted last-layer gradient sum
        matches the full-batch gradient.  λ = 1 globally trivially
        achieves zero — sparse solutions that still match the full
        gradient ARE the "important" subset (gradient-matching
        coreset / GraNd / EL2N family).

        Optional auxiliary "boundary" curriculum signal: λ-weighted
        EL2N score  −Σ_i λ_i · ‖g_i‖_F²  pushes λ_i up for samples
        with large per-sample gradient norm (= hard / informative).
        Default 0 (pure gradient-matching).

        Sparsifying entropy regulariser concentrates mass on a small
        active set.

        Sign note
        ---------
        With the default `lambda_boundary = 0` every term is ≥ 0, so
        the total loss is non-negative throughout optimisation.  The
        boundary term is INTENTIONALLY signed:  −Σ λ_i · ‖g_i‖² is a
        REWARD for putting λ on hard samples, so when enabled it can
        drive the total loss negative — that's expected behaviour, not
        a bug.  If you see a negative total loss only when
        lambda_boundary > 0, that is the cause.
        """
        cfg = self.cfg
        N   = c.size(0)

        l1_ce = loss_L1_ce(logits, phi, c, hard_labels,
                            gradient_match=True) / max(N * N, 1)

        if cfg.lambda_boundary > 0:
            # GraNd-style per-sample importance as auxiliary signal.
            grad_norm = ce_grad_norm_proxy(logits, phi, hard_labels)
            l_boundary = -(c * grad_norm).sum()
        else:
            l_boundary = _zero(c)

        # Sparsifying entropy on c_norm = c / Σc.
        c_norm = c / (c.sum() + 1e-8)
        H      = -(c_norm * (c_norm + 1e-8).log()).sum()
        lreg   = H

        loss = (cfg.lambda_L1       * l1_ce
              + cfg.lambda_boundary * l_boundary
              + cfg.lambda_reg      * lreg)
        return loss, {
            "L1_ce":    l1_ce.item(),
            "boundary": float(l_boundary.item())
                        if cfg.lambda_boundary > 0 else 0.0,
            "lreg":     lreg.item(),
        }

    # ─────────────────────────────────────────────────────────────────────
    # Threshold — KKT of (3):  min ‖W‖²  s.t.  ℓ_CE,i ≤ ε
    # ─────────────────────────────────────────────────────────────────────

    def _resolve_eps(self, nll: torch.Tensor) -> float:
        """
        Choose the CE-loss threshold ε for the threshold method.

          * If cfg.threshold_eps > 0, use it directly.
          * Else, use the cfg.threshold_quantile-th quantile of the
            per-sample NLL.  threshold_quantile=0.7 → ε = 70-th percentile
            of CE loss, so the top 30 % of samples (by loss) are "active"
            (constraint tight) and the rest are forced to α_i = 0.
        """
        cfg = self.cfg
        if cfg.threshold_eps > 0:
            return float(cfg.threshold_eps)
        q = float(min(max(cfg.threshold_quantile, 0.0), 1.0))
        return float(torch.quantile(nll.detach(), q).item())

    def _threshold_coreset(self, c, phi, logits, W_star, hard_labels):
        """
        Coreset variant of the threshold method.

        Given a fixed pool (phi, logits, labels) and the trained
        classifier W^*, optimise α (= c) ≥ 0 to satisfy the (3) KKT:

          stationarity:   ‖ W^* + Σ_i α_i (p_i − e_{y_i}) φ_i^T ‖_F²
          comp. slack:    Σ_i [ α_i · max(0, ε − ℓ_CE,i) ]²
          + sparsity entropy on c / Σc.

        ε is chosen per-step from the current NLL distribution (constant
        here because logits and labels are fixed).  Note ε is recomputed
        once at the start since logits are cached.
        """
        cfg = self.cfg
        N   = c.size(0)

        nll = per_sample_ce(logits, hard_labels)               # (N,)
        eps = self._resolve_eps(nll)

        stationarity, comp_slack = loss_L1_threshold(
            W_star, c, logits, phi, hard_labels, eps)

        # Normalise the stationarity term: it scales as N² so divide.
        stationarity = stationarity / max(N * N, 1)
        comp_slack   = comp_slack   / max(N, 1)

        # Sparsifying entropy on c / Σc.
        c_norm = c / (c.sum() + 1e-8)
        H      = -(c_norm * (c_norm + 1e-8).log()).sum()
        lreg   = H

        loss = (cfg.lambda_L1              * stationarity
              + cfg.threshold_lambda_slack * comp_slack
              + cfg.lambda_reg             * lreg)

        n_active = int((nll >= eps).sum())
        return loss, {
            "stationarity": stationarity.item(),
            "comp_slack":   comp_slack.item(),
            "lreg":         lreg.item(),
            "eps":          eps,
            "active":       n_active,
        }

    def _threshold_synthetic(self, model, x, c, W_star, cur_labels, step: int = 1):
        """
        Synthetic variant of the threshold method.

        Jointly optimises x_i and α_i (= c) to satisfy (3) KKT, plus
        image / classification priors (same supporting losses as
        _ce_synthetic).  The active-set membership is dynamic — as
        x_i drifts toward "harder" regions (larger ℓ_CE,i), the
        complementary-slackness penalty stops pushing α_i to zero,
        allowing the sample to take on non-zero dual mass.
        """
        cfg     = self.cfg
        phi     = model.phi(x)
        logits  = model(x)
        w       = self._warmup(step)

        nll = per_sample_ce(logits, cur_labels)
        eps = self._resolve_eps(nll)

        stationarity, comp_slack = loss_L1_threshold(
            W_star, c, logits, phi, cur_labels, eps)

        # Primal-feasibility analog: keep synthetic x_i correctly classified
        # (same role as L4 in CE-synthetic — prevents x_i drifting across
        # the boundary while satisfying stationarity in pathological ways).
        l4_ce       = (loss_L4_ce(logits, cur_labels)
                       if cfg.lambda_L4 > 0 else _zero(c))
        lreg        = loss_Lreg(x, c)
        l_cls       = loss_classification(model, x, cur_labels, cfg.cls_temperature)
        l_div_inter = loss_inter_class_diversity(phi, cur_labels, cfg.num_classes)
        l_div_intra = loss_intra_class_diversity(phi, cur_labels, cfg.num_classes)

        # Image-only priors — skip on non-image inputs.
        l_tv    = loss_tv(x)         if cfg.tv_scale    > 0 else _zero(x)
        l_alpha = loss_alpha_norm(x) if cfg.alpha_scale > 0 else _zero(x)
        l_pixel = loss_pixel_range(x) if cfg.pixel_scale > 0 else _zero(x)

        loss = (w["lambda_L1"]              * stationarity
              + cfg.threshold_lambda_slack  * comp_slack
              + w["lambda_L4"]              * l4_ce
              + w["lambda_reg"]             * lreg
              + w["lambda_cls"]             * l_cls
              + w["lambda_div_inter"]       * l_div_inter
              + w["lambda_div_intra"]       * l_div_intra
              + cfg.tv_scale                * l_tv
              + cfg.alpha_scale             * l_alpha
              + cfg.pixel_scale             * l_pixel)

        n_active = int((nll >= eps).sum())
        parts = {
            "stationarity": stationarity.item(),
            "comp_slack":   comp_slack.item(),
            "L4_ce":        float(l4_ce.item()) if cfg.lambda_L4 > 0 else 0.0,
            "lreg":         lreg.item(),
            "cls":          l_cls.item(),
            "div_inter":    l_div_inter.item(),
            "div_intra":    l_div_intra.item(),
            "tv":           l_tv.item(),
            "alpha":        l_alpha.item(),
            "pixel":        l_pixel.item(),
            "eps":          eps,
            "active":       n_active,
            "w_cls":        w["lambda_cls"] / max(cfg.lambda_cls, 1e-12),
            "w_L1":         w["lambda_L1"]  / max(cfg.lambda_L1,  1e-12),
        }
        return loss, parts

    # ─────────────────────────────────────────────────────────────────────
    # Match — Margin Distribution Matching (MDM)
    # ─────────────────────────────────────────────────────────────────────

    def _ensure_match_real_caches(self, model: nn.Module):
        """
        Compute the per-class real-data statistics needed by `--method match`
        in one pass.  Caches:
          * `_match_h_cache`   : {class -> 1-D tensor of hinge proxy values}
          * `_match_phi_cache` : {class -> 2-D tensor (N_k, D) of features}

        The phi cache is only populated when `match_target ∈ {feature, both}`
        to save memory.

        Returns: (h_cache, phi_cache_or_None)
        """
        need_phi = self.cfg.match_target in ("feature", "both")
        h_ready  = getattr(self, "_match_h_cache",   None) is not None
        phi_ready = (not need_phi) or (getattr(self, "_match_phi_cache", None) is not None)
        if h_ready and phi_ready:
            return self._match_h_cache, getattr(self, "_match_phi_cache", None)

        cfg = self.cfg
        # Fall back to init_x_pool when match_real_pool wasn't explicitly
        # set.  In synthetic mode with --init data, init_x_pool IS the
        # real-data sample we want as the reference distribution; in
        # coreset mode, init_x_pool IS the pool we're selecting from
        # and using it as its own reference is the standard "match the
        # full distribution" coreset construction.
        real_pool   = cfg.match_real_pool   if cfg.match_real_pool   is not None else cfg.init_x_pool
        real_labels = cfg.match_real_labels if cfg.match_real_labels is not None else cfg.init_x_pool_y
        if real_pool is None or real_labels is None:
            raise RuntimeError(
                "method='match' requires real data as a reference "
                "distribution.  Provide cfg.match_real_pool + "
                "match_real_labels, or use --init data so init_x_pool "
                "(synthetic mode) / the coreset pool (coreset mode) "
                "can serve as the reference.")
        device = next(model.parameters()).device
        h_cache:   dict = {}
        phi_cache: dict = {} if need_phi else None
        model.eval()
        with torch.no_grad():
            xb = real_pool.to(device).float()
            yb = real_labels.to(device).long()
            bs = 4096
            h_all   = []
            phi_all = [] if need_phi else None
            for i in range(0, xb.size(0), bs):
                logits = model(xb[i:i + bs])
                h_i = hinge_proxy_values(
                    logits, yb[i:i + bs],
                    target_margin=cfg.match_target_margin)
                h_all.append(h_i.detach().cpu())
                if need_phi:
                    phi_i = model.phi(xb[i:i + bs])
                    phi_all.append(phi_i.detach().cpu())
            h_all = torch.cat(h_all)
            phi_all = torch.cat(phi_all) if need_phi else None
            for k in range(cfg.num_classes):
                mask = (yb.cpu() == k)
                if mask.sum() > 0:
                    h_cache[k] = h_all[mask]
                    if need_phi:
                        phi_cache[k] = phi_all[mask]
        self._match_h_cache   = h_cache
        if need_phi:
            self._match_phi_cache = phi_cache
        print(f"  [match] cached per-class real-data "
              f"{'(h, φ)' if need_phi else 'h'} over {xb.size(0)} samples"
              + (f", φ_dim={phi_all.size(1)}" if need_phi else ""))
        for k in sorted(h_cache.keys()):
            v = h_cache[k]
            phi_info = ""
            if need_phi:
                phi_k = phi_cache[k]
                phi_info = (f", ‖μ_φ‖={phi_k.mean(dim=0).norm():.3f}")
            print(f"          class {k}: n={v.numel()}, "
                  f"h ∈ [{v.min():.3f}, {v.max():.3f}], "
                  f"μ_h={v.mean():.3f} σ_h={v.std():.3f}{phi_info}")
        return h_cache, phi_cache

    # Backward-compat shim — older callers expect a single h-only cache.
    def _ensure_match_real_hcache(self, model: nn.Module) -> dict:
        h, _ = self._ensure_match_real_caches(model)
        return h

    def _match_synthetic(self, model, x, c, cur_labels, step: int = 1):
        """
        Margin Distribution Matching — synthetic mode.

        Optimises synthetic x_i so that the empirical per-class
        distribution of the hinge proxy h(x_i) matches the per-class
        distribution of REAL data (cfg.match_real_pool).  c is also
        optimised but is regularised only weakly — its main purpose in
        match mode is to provide post-hoc rankings of the synthetic
        set; selection top-k by c picks the synthetic points sitting
        closest to the boundary among the matched-distribution set.

        Total loss:
            λ_match · W_1(P_h^synth, P_h^real)   per-class average
          + λ_L4   · loss_L4_ce                  classification anchor
          + λ_cls  · classification CE           keep x_i confidently
                                                  classified
          + image priors (TV / α-norm / pixel range)
          + λ_reg  · L_reg on x

        We piggyback λ_L1 as the matching weight λ_match so the
        warmup schedule and the user-facing knob stay the same.  c does
        not participate in any loss term other than the existing
        diversity / regulariser terms; its post-hoc value is the hinge
        proxy on the final x_i, computed in the search loop's
        finalisation step.
        """
        cfg     = self.cfg
        phi     = model.phi(x)
        logits  = model(x)
        w       = self._warmup(step)

        h_real_per_class, phi_real_per_class = self._ensure_match_real_caches(model)

        # Dispatch on match_target:
        #   hinge   -> per-class hinge-proxy mean (or moments / W_1) matching
        #   feature -> per-class feature mean matching (original DM)
        #   both    -> hinge + λ_feat · feature
        l_match_h = logits.new_zeros(())
        l_match_phi = phi.new_zeros(())
        if cfg.match_target in ("hinge", "both"):
            l_match_h = loss_margin_distribution_matching(
                logits, cur_labels, h_real_per_class,
                num_classes   = cfg.num_classes,
                target_margin = cfg.match_target_margin,
                distance      = cfg.match_distance,
                n_quantiles   = cfg.match_n_quantiles,
                real_batch    = cfg.match_real_batch,
            )
        if cfg.match_target in ("feature", "both"):
            l_match_phi = loss_feature_distribution_matching(
                phi, cur_labels, phi_real_per_class,
                num_classes = cfg.num_classes,
                real_batch  = cfg.match_real_batch,
            )
        if cfg.match_target == "hinge":
            l_match = l_match_h
        elif cfg.match_target == "feature":
            l_match = l_match_phi
        else:  # both
            l_match = l_match_h + cfg.match_lambda_feature * l_match_phi

        # Supporting losses: same shape as _ce_synthetic.  These keep
        # synthetic images interpretable and on the correct side of
        # the boundary while the matching term shapes their margin
        # distribution.
        l4_ce       = (loss_L4_ce(logits, cur_labels)
                       if cfg.lambda_L4 > 0 else _zero(c))
        lreg        = loss_Lreg(x, c)
        l_cls       = loss_classification(model, x, cur_labels, cfg.cls_temperature)
        l_div_inter = loss_inter_class_diversity(phi, cur_labels, cfg.num_classes)
        l_div_intra = loss_intra_class_diversity(phi, cur_labels, cfg.num_classes)

        l_tv    = loss_tv(x)         if cfg.tv_scale    > 0 else _zero(x)
        l_alpha = loss_alpha_norm(x) if cfg.alpha_scale > 0 else _zero(x)
        l_pixel = loss_pixel_range(x) if cfg.pixel_scale > 0 else _zero(x)

        loss = (w["lambda_L1"]        * l_match
              + w["lambda_L4"]        * l4_ce
              + w["lambda_reg"]       * lreg
              + w["lambda_cls"]       * l_cls
              + w["lambda_div_inter"] * l_div_inter
              + w["lambda_div_intra"] * l_div_intra
              + cfg.tv_scale          * l_tv
              + cfg.alpha_scale       * l_alpha
              + cfg.pixel_scale       * l_pixel)

        parts = {
            "match":     l_match.item(),
            "match_h":   float(l_match_h.item())   if cfg.match_target in ("hinge", "both")   else 0.0,
            "match_phi": float(l_match_phi.item()) if cfg.match_target in ("feature", "both") else 0.0,
            "L4_ce":     float(l4_ce.item()) if cfg.lambda_L4 > 0 else 0.0,
            "lreg":      lreg.item(),
            "cls":       l_cls.item(),
            "div_inter": l_div_inter.item(),
            "div_intra": l_div_intra.item(),
            "tv":        l_tv.item(),
            "alpha":     l_alpha.item(),
            "pixel":     l_pixel.item(),
            "w_cls":     w["lambda_cls"] / max(cfg.lambda_cls, 1e-12),
            "w_L1":      w["lambda_L1"]  / max(cfg.lambda_L1,  1e-12),
        }
        return loss, parts

    def _match_coreset(self, c, logits, phi, hard_labels):
        """
        Distribution Matching — coreset mode.

        Optimises a soft mask c ∈ [0, C] on the existing pool so the
        c-weighted per-class distribution matches the real (unweighted)
        distribution, with an L1 sparsity regulariser `match_lambda_l1`
        on c to encourage a sparse subset.

        What's matched depends on `match_target`:
          * "hinge"   — c-weighted hinge-proxy distribution (mean /
                        moments / W_1).
          * "feature" — c-weighted feature mean ‖μ_φ^pool,c − μ_φ^real‖².
          * "both"    — sum, with feature term weighted by
                        match_lambda_feature.

        The "real" reference is the FULL pool itself (the same data IS
        the reference in coreset mode), populated at fit time.
        """
        cfg = self.cfg

        h_real_per_class, phi_real_per_class = self._ensure_match_real_caches(self.model)

        l_match_h   = c.new_zeros(())
        l_match_phi = c.new_zeros(())
        if cfg.match_target in ("hinge", "both"):
            l_match_h = loss_margin_distribution_matching_weighted(
                logits, hard_labels, c, h_real_per_class,
                num_classes   = cfg.num_classes,
                target_margin = cfg.match_target_margin,
                n_grid        = cfg.match_n_quantiles,
                distance      = cfg.match_distance,
                real_batch    = cfg.match_real_batch,
            )
        if cfg.match_target in ("feature", "both"):
            l_match_phi = loss_feature_distribution_matching_weighted(
                phi, hard_labels, c, phi_real_per_class,
                num_classes = cfg.num_classes,
                real_batch  = cfg.match_real_batch,
            )
        if cfg.match_target == "hinge":
            l_match = l_match_h
        elif cfg.match_target == "feature":
            l_match = l_match_phi
        else:  # both
            l_match = l_match_h + cfg.match_lambda_feature * l_match_phi

        N = c.size(0)
        l_l1 = c.sum() / N    # normalised L1 → encourages sparsity

        loss = l_match + cfg.match_lambda_l1 * l_l1
        return loss, {
            "match":     l_match.item(),
            "match_h":   float(l_match_h.item())   if cfg.match_target in ("hinge", "both")   else 0.0,
            "match_phi": float(l_match_phi.item()) if cfg.match_target in ("feature", "both") else 0.0,
            "c_l1":      l_l1.item(),
        }

    # ─────────────────────────────────────────────────────────────────────
    # KKT — coreset (phi fixed, only c and b optimised)
    # ─────────────────────────────────────────────────────────────────────

    def _kkt_coreset(self, c, phi, y_pm1, w_L, b, hard_labels=None):
        """
        Coreset KKT-residual loss for FIXED data + FIXED weights.

        Minimises the SVM dual KKT residuals on c (and a small bias b):

            L1 (stationarity)        :  ‖w_l − Σ_i c_{i,l} φ_i‖²
            L3 (complementary slack) :  Σ_{i,k} [c_{i,k} · m_{i,k}]²
            sparsity                 :  H(c / Σc)   (concentrate mass)

            (dual feasibility 0 ≤ c ≤ C is enforced by the sigmoid clamp
             in _clamp_c; primal feasibility is fixed by the data + model
             since x and w are frozen.)

        Optionally, an auxiliary `lambda_boundary` term reuses the
        proxy-style boundary-proximity heuristic as a per-sample
        differentiating signal — useful when L1+L3 alone optimise too
        slowly on flat regions.  Default is 0 (pure KKT).

        WW vs OvR: in WW mode the (N, K) α matrix is recovered from
        the scalar c via uniform split over k ≠ y_i and L1 / L3 use
        the WW formulations.  In OvR mode they use y_pm1 directly.

        Sign note
        ---------
        With `lambda_boundary = 0` every term is ≥ 0, so the total
        loss is non-negative.  The boundary term  −Σ c_i · proximity_i
        is INTENTIONALLY signed as a reward (minimising = maximising
        proximity) and so can drive the total loss negative when
        `lambda_boundary > 0`.  That's expected behaviour for that
        configuration, not a bug.
        """
        cfg = self.cfg
        N   = c.size(0)

        if cfg.multiclass == "ww" and hard_labels is not None:
            K     = cfg.num_classes
            keep  = torch.ones((N, K), device=c.device, dtype=c.dtype)
            keep.scatter_(1, hard_labels.unsqueeze(1), 0.0)
            alpha = c.unsqueeze(1) * keep / max(K - 1, 1)        # (N, K)
            l1 = loss_L1_ww(w_L, alpha, hard_labels, phi) / max(N * N, 1)
            l3 = loss_L3_ww(w_L, b, alpha, hard_labels, phi) / max(N, 1)
        else:
            l1 = loss_L1(w_L, c, y_pm1, phi) / max(N * N, 1)
            l3 = loss_L3(w_L, b, c, y_pm1, phi) / max(N, 1)

        # Optional boundary heuristic — same expression as the proxy,
        # used here as an auxiliary "where to put mass" signal when
        # lambda_boundary > 0.  Skip when 0 to keep things pure-KKT.
        if cfg.lambda_boundary > 0:
            if cfg.multiclass == "ww" and hard_labels is not None:
                m_pair = _ww_pair_margin(w_L, b, hard_labels, phi)
                keep_b = torch.ones_like(m_pair)
                keep_b.scatter_(1, hard_labels.unsqueeze(1), 0.0)
                big = torch.full_like(m_pair, float("inf"))
                m_min = torch.where(keep_b > 0, m_pair, big).min(dim=1).values
                proximity = torch.exp(-m_min.pow(2)
                                       / (cfg.coreset_sigma ** 2 + 1e-8))
                l_boundary = -(c * proximity).sum()
            else:
                l_boundary = loss_boundary_proximity(
                    c, phi, w_L, b, y_pm1, sigma=cfg.coreset_sigma)
        else:
            l_boundary = _zero(c)

        # Sparsifying entropy regulariser: minimise H(c_norm) to
        # concentrate dual mass on a small subset (= the SVs).
        c_norm = c / (c.sum() + 1e-8)
        H      = -(c_norm * (c_norm + 1e-8).log()).sum()
        lreg   = H

        loss = (cfg.lambda_L1       * l1
              + cfg.lambda_L3       * l3
              + cfg.lambda_boundary * l_boundary
              + cfg.lambda_reg      * lreg)
        return loss, {
            "L1":       l1.item(),
            "L3":       l3.item(),
            "boundary": float(l_boundary.item())
                        if cfg.lambda_boundary > 0 else 0.0,
            "lreg":     lreg.item(),
        }

    # ─────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────

    def _clamp_c(self, c_raw: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        return cfg.c_min + (cfg.C - cfg.c_min) * torch.sigmoid(c_raw)

    def _make_hard_labels(self, N: int, device: torch.device) -> torch.Tensor:
        cfg = self.cfg
        if cfg.label_strategy == "fixed" and cfg.fixed_labels is not None:
            return cfg.fixed_labels[:N].to(device)
        if cfg.label_strategy == "balanced":
            return torch.tensor([i % cfg.num_classes for i in range(N)],
                                 device=device)
        return torch.randint(0, cfg.num_classes, (N,), device=device)

    def _init_x(self, N: int,
                labels: Optional[torch.Tensor],
                device: torch.device) -> torch.Tensor:
        cfg = self.cfg
        if cfg.init_mode == "data" and cfg.init_x_pool is not None:
            x_init = sample_init_x(cfg.init_x_pool, cfg.init_x_pool_y,
                                   labels, seed=cfg.seed)
            print(f"[init] x ← {N} real samples "
                  f"(pool={cfg.init_x_pool.shape[0]})")
        else:
            x_init = 0.5 + torch.randn(N, *self.input_shape) * cfg.x_sigma
            print(f"[init] x ← N(0.5, {cfg.x_sigma})")
        x = x_init.clone().detach().float().to(device)
        x.requires_grad_(True)
        return x

    def _make_result(self, x, c_raw, hard_labels, history,
                     relabel_log: Optional[list] = None,
                     initial_labels: Optional[torch.Tensor] = None,
                     ) -> SearchResult:
        last = history[-1] if history else {}
        with torch.no_grad():
            c_final = self._clamp_c(c_raw).detach().cpu()

        # ── match-method post-processing (SYNTHETIC mode only) ───────────
        # In synthetic-match mode, c didn't participate in the matching
        # loss — its value is essentially noise.  Replace it with a
        # meaningful post-hoc ranking: the hinge-proxy boundary score on
        # the final x, identical to what `proxy_coreset_scores` would
        # assign.  Top-k by c then picks the synthetic points closest to
        # the SVM margin among the matched-distribution set.
        #
        # In coreset-match mode the OPTIMISED c IS the soft mask we want
        # (the result of the matching + L1-sparsity optimisation), so we
        # leave it as-is.
        if (getattr(self.cfg, "method", None) == "match"
                and getattr(self.cfg, "mode",   None) == "synthetic"):
            with torch.no_grad():
                model = self.model
                device = next(model.parameters()).device
                xb = x.detach().to(device)
                yb = hard_labels.to(device)
                model.eval()
                # Batch the forward pass to avoid OOM on large synthetic pools
                bs = 4096
                h_chunks = []
                for i in range(0, xb.size(0), bs):
                    logits = model(xb[i:i + bs])
                    h_chunks.append(hinge_proxy_values(
                        logits, yb[i:i + bs],
                        target_margin=self.cfg.match_target_margin))
                h_final = torch.cat(h_chunks)
                # Same one-sided Gaussian score as proxy_coreset_scores,
                # so downstream selection semantics are identical to the
                # standard hinge proxy: interior (h >> 0) → score ≈ 0,
                # on-margin (h ≤ 0) → score ≈ 1.
                interior = h_final.clamp(min=0)
                sigma    = max(getattr(self.cfg, "coreset_sigma", 1.0), 1e-6)
                score    = torch.exp(-interior.pow(2) / (sigma ** 2 + 1e-8))
                bonus    = torch.sigmoid(-h_final / (sigma + 1e-8)) * 1e-3
                c_final  = (score + bonus).detach().cpu()

        snapshots = getattr(self, "_snapshots", [])
        self._snapshots = []   # reset for potential re-use

        return SearchResult(
            x=x.detach().cpu(),
            c=c_final,
            labels=hard_labels.cpu(),
            losses={k: v for k, v in last.items() if k != "step"},
            history=history,
            snapshots=snapshots,
            relabel_log=(relabel_log or []),
            initial_labels=initial_labels,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Shared coreset utilities (used by both run_toy.py and run_search.py)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def proxy_coreset_scores(model: nn.Module,
                          X: torch.Tensor,
                          y: torch.Tensor,
                          sigma: float = 1.0,
                          num_classes: Optional[int] = None,
                          device: Optional[torch.device] = None,
                          batch_size: int = 512,
                          multiclass: str = "ovr") -> torch.Tensor:
    """
    Optimisation-free proxy for SVM dual coefficients c_i.

    One batched forward pass through `model` returns

        score_i = exp(−max(0, m_min[i])² / σ²)   +   1e-3 · sigmoid(−m_min/σ)

    Two margin definitions are supported:

      multiclass="ovr"  (one-vs-rest, default for K=2)
          m[i, k]  = y_pm1[i, k] · logit[i, k] − 1
          m_min[i] = min over all K classes
        "true class logit > 1 AND each wrong-class logit < −1".

      multiclass="ww"   (Weston-Watkins, recommended for K>2)
          m[i, k]  = (logit[y_i] − logit[k]) − 1     for k ≠ y_i
          m_min[i] = min over k ≠ y_i
        "true-class logit beats EACH competitor by at least 1" — exactly
        the condition `multiclass_hinge_loss` enforces during training.

    Interpretation (same in both modes):

        m_min  >  0 →  c_i = 0   (interior, well-classified)
        m_min  =  0 →  on the SVM margin  (true SV)
        m_min  <  0 →  inside margin / misclassified  (high-c SV)

    The score is one-sided plus a tie-break bonus.  For K=2 the two
    modes give the same ranking; they diverge for K>2.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    if num_classes is None:
        num_classes = getattr(model, "num_classes", None)
        if num_classes is None:
            with torch.no_grad():
                num_classes = model(X[:1].to(device)).size(1)
    if multiclass not in ("ovr", "ww"):
        raise ValueError(f"multiclass must be 'ovr' or 'ww', got {multiclass!r}")

    scores: list[torch.Tensor] = []
    for i in range(0, X.size(0), batch_size):
        xb = X[i:i + batch_size].to(device)
        yb = y[i:i + batch_size].to(device).long()
        logits = model(xb)                                  # (B, K)

        if multiclass == "ww":
            # Pair margin against the strongest competitor: f_y − max_{k≠y} f_k − 1.
            f_y = logits.gather(1, yb.unsqueeze(1)).squeeze(1)         # (B,)
            masked = logits.scatter(1, yb.unsqueeze(1), float("-inf"))
            f_runner = masked.max(dim=1).values                       # (B,)
            m_min = f_y - f_runner - 1.0
        else:
            y_pm1  = ys_pm1(yb, num_classes)
            margin = y_pm1 * logits - 1.0
            m_min  = margin.min(dim=1).values

        interior = m_min.clamp(min=0)
        score = torch.exp(-interior.pow(2) / (sigma ** 2 + 1e-8))
        bonus = torch.sigmoid(-m_min / (sigma + 1e-8)) * 1e-3
        scores.append((score + bonus).cpu())
    return torch.cat(scores)


@torch.no_grad()
def proxy_threshold_scores(model: nn.Module,
                            X: torch.Tensor,
                            y: torch.Tensor,
                            threshold_quantile: float = 0.7,
                            threshold_eps:      float = 0.0,
                            device: Optional[torch.device] = None,
                            batch_size: int = 512,
                            weight_by_grad_norm: bool = True
                            ) -> torch.Tensor:
    """
    Optimisation-free proxy for the threshold-KKT dual coefficients α_i
    (the duals of the threshold-feasibility problem  min ‖W‖²  s.t.
    ℓ_CE,i ≤ ε).  KKT predicts α_i = 0 on the inactive set and α_i ≥ 0
    on the active set; this proxy gives a cheap one-pass approximation:

        α_i^proxy = max(0, ℓ_CE,i − ε) · ( ‖g_i‖_F  if weight_by_grad_norm
                                             else 1 )

    Interpretation:
      * (ℓ_CE,i − ε)_+ ≥ 0 is the per-sample CONSTRAINT VIOLATION at the
        trained network — zero on the inactive set, positive on the
        active set.  This is the proxy's analog of "α_i > 0 ⟺ ℓ_CE,i ≥ ε".
      * Multiplying by ‖g_i‖_F = ‖(p_i − e_{y_i}) φ_i‖_F reflects how
        much α_i WOULD contribute to the stationarity reconstruction
        Σ_j α_j g_j = −W^*: more gradient mass → bigger α magnitude
        required to balance the residual, same way GraNd / EL2N use
        gradient norm as importance.

    Set weight_by_grad_norm=False to recover the pure "loss above
    threshold" score (closer to a naive hard-mining heuristic).

    Used by `--mode coreset --method threshold --coreset_method proxy`.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    # First pass: collect all NLLs to compute the (data-wide) ε.
    nlls: list[torch.Tensor] = []
    for i in range(0, X.size(0), batch_size):
        xb = X[i:i + batch_size].to(device)
        yb = y[i:i + batch_size].to(device).long()
        logits = model(xb)
        nlls.append(per_sample_ce(logits, yb).cpu())
    nll_all = torch.cat(nlls)

    if threshold_eps > 0:
        eps = float(threshold_eps)
    else:
        q = float(min(max(threshold_quantile, 0.0), 1.0))
        eps = float(torch.quantile(nll_all, q).item())

    # Second pass: compute proxy scores.
    scores: list[torch.Tensor] = []
    for i in range(0, X.size(0), batch_size):
        xb = X[i:i + batch_size].to(device)
        yb = y[i:i + batch_size].to(device).long()
        logits = model(xb)
        phi    = model.phi(xb)
        nll    = per_sample_ce(logits, yb)
        violation = torch.relu(nll - eps)                    # (B,)
        if weight_by_grad_norm:
            grad_norm = ce_grad_norm_proxy(logits, phi, yb).sqrt()  # (B,)
            score = violation * grad_norm
        else:
            score = violation
        scores.append(score.cpu())
    return torch.cat(scores)


@torch.no_grad()
def proxy_ce_grad_norm(model: nn.Module,
                        X: torch.Tensor,
                        y: torch.Tensor,
                        device: Optional[torch.device] = None,
                        batch_size: int = 512) -> torch.Tensor:
    """
    Optimisation-free proxy for the CE-method dual coefficients λ_i:

        score_i  =  ‖∇_{w_L} L_CE(x_i, y_i)‖_F²
                 =  ‖p_i − e_{y_i}‖²  ·  ‖φ_i‖²

    This is the GraNd / EL2N importance score (Paul et al. 2021).
    High score = sample with large loss-gradient = hard or
    misclassified example (= analog of the SVM "support vector").
    Low score  = confident easy interior sample.

    Used by `--mode coreset --method ce --coreset_method proxy`.
    Single batched forward pass; no autograd through θ.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    scores: list[torch.Tensor] = []
    for i in range(0, X.size(0), batch_size):
        xb = X[i:i + batch_size].to(device)
        yb = y[i:i + batch_size].to(device).long()
        logits = model(xb)                                # (B, K)
        phi    = model.phi(xb)                            # (B, D)
        scores.append(
            ce_grad_norm_proxy(logits, phi, yb).cpu())
    return torch.cat(scores)


def select_balanced_topk(c: torch.Tensor,
                          labels: torch.Tensor,
                          top_k: Optional[int],
                          num_classes: int,
                          mode: str = "top"):
    """
    Per-class balanced selection of `top_k` samples from a c-ranked list.

    Selection modes (all per-class):
      "top"      highest c — closest to the SVM margin / boundary
      "medium"   middle of the c distribution — moderate distance
      "bottom"   lowest c — deep interior, well-classified
      "even"     one third top, one third middle, one third bottom
      "quantile" n_k samples at the i/n_k-quantiles of the c VALUE
                 distribution, i = 0..n_k−1.  Equal NUMBER of samples
                 per bin (uniform in CDF space).  For clumped
                 distributions, most picks land in the dense region.
      "uniform"  n_k samples uniformly spaced in the c VALUE RANGE
                 [c_min, c_max] — equal RANGE of c per bin.  Targets
                 are np.linspace(c_min, c_max, n_k); for each target
                 the closest unpicked sample is chosen.  Distinct from
                 "quantile" when the c distribution is non-uniform:
                 "quantile" oversamples dense regions, "uniform"
                 spreads picks evenly across the value range
                 regardless of where the mass is concentrated.

    Within each class, samples are ranked by `c` descending; the mode
    decides which slice of that ranked list is taken.  Each class
    gets ⌈top_k / K⌉ slots for the first (top_k mod K) classes and
    ⌊top_k / K⌋ for the rest.  Shortfall (a class smaller than its
    quota) is reassigned to the next-best samples globally so the
    final selection still has size top_k.

    Returns
    -------
    sel_mask : np.ndarray of bool, length len(c).  True for selected.
    """
    import numpy as np
    c_np = c.cpu().numpy() if isinstance(c, torch.Tensor) else c
    y_np = labels.cpu().numpy() if isinstance(labels, torch.Tensor) else labels
    N    = len(c_np)

    if top_k is None or top_k >= N or top_k <= 0:
        return np.ones(N, dtype=bool)

    if mode not in ("top", "medium", "bottom", "even", "quantile", "uniform"):
        raise ValueError(
            f"mode must be top/medium/bottom/even/quantile/uniform, "
            f"got {mode!r}")

    def _slice(ranked: "np.ndarray", n_k: int) -> "np.ndarray":
        """Pick n_k indices from a class's ranked-by-c list per `mode`."""
        size = ranked.size
        n_k  = min(n_k, size)
        if n_k <= 0:
            return ranked[:0]

        if mode == "top":
            return ranked[:n_k]
        if mode == "bottom":
            return ranked[-n_k:]
        if mode == "medium":
            mid    = size // 2
            half   = n_k // 2
            start  = max(0, mid - half)
            end    = min(size, start + n_k)
            start  = max(0, end - n_k)
            return ranked[start:end]
        if mode == "quantile":
            # Pick samples at value-quantiles i/n_k for i = 0..n_k−1.
            # `ranked` is sorted DESCENDING by c, so the i/n_k-quantile
            # of the c VALUE distribution lives at descending-position
            # (size − 1 − ⌊i · size / n_k⌋).  Equivalently: walk the
            # *ascending* sort and pick positions ⌊i · size / n_k⌋, then
            # mirror the indices back into the descending list.
            asc_positions  = (np.arange(n_k) * size // n_k).astype(np.int64)
            desc_positions = (size - 1) - asc_positions
            return ranked[desc_positions]
        if mode == "uniform":
            # Targets uniformly spaced in [c_min, c_max] (the VALUE
            # range) — each target picks the unpicked sample whose c
            # is closest.  When the c distribution is non-uniform this
            # selection differs from "quantile": dense regions of the
            # distribution contribute fewer samples, sparse / extreme
            # regions contribute proportionally more.
            c_class = c_np[ranked]                               # descending
            cmin    = float(c_class.min())
            cmax    = float(c_class.max())
            if cmax - cmin < 1e-12:
                # Degenerate: all c values identical — fall back to top n_k.
                return ranked[:n_k]
            targets = np.linspace(cmin, cmax, n_k)
            mask = np.ones(size, dtype=bool)
            picks: list[int] = []
            for t in targets:
                # Distances to every position; mask out already-picked
                # ones with +inf so argmin skips them.
                d = np.where(mask, np.abs(c_class - t), np.inf)
                p = int(np.argmin(d))
                picks.append(p)
                mask[p] = False
            return ranked[np.array(picks, dtype=np.int64)]
        # even: 1/3 top, 1/3 middle, 1/3 bottom (with remainder favouring top)
        n_top = n_k // 3 + (1 if n_k % 3 >= 1 else 0)
        n_mid = n_k // 3 + (1 if n_k % 3 >= 2 else 0)
        n_bot = n_k - n_top - n_mid
        top   = ranked[:n_top]
        bot   = ranked[-n_bot:] if n_bot > 0 else ranked[:0]
        if n_mid > 0:
            mid_center = size // 2
            mid_half   = n_mid // 2
            mid_start  = max(n_top, mid_center - mid_half)
            mid_end    = min(size - n_bot, mid_start + n_mid)
            mid_start  = max(n_top, mid_end - n_mid)
            mid_part   = (ranked[mid_start:mid_end]
                          if mid_start < mid_end else ranked[:0])
        else:
            mid_part = ranked[:0]
        return np.concatenate([top, mid_part, bot])

    sel: list[int] = []
    per_class = top_k // num_classes
    remainder = top_k %  num_classes
    for k in range(num_classes):
        idx = np.where(y_np == k)[0]
        if idx.size == 0:
            continue
        ranked = idx[np.argsort(-c_np[idx])]
        n_k    = per_class + (1 if k < remainder else 0)
        sel.extend(_slice(ranked, n_k).tolist())

    # Shortfall: top up from the globally-ranked remainder using the
    # SAME mode's preference (top: largest first, bottom: smallest first,
    # otherwise just by descending c).
    shortfall = top_k - len(sel)
    if shortfall > 0:
        already = set(sel)
        if mode == "bottom":
            global_order = np.argsort(c_np).tolist()
        else:
            global_order = np.argsort(-c_np).tolist()
        remaining = [i for i in global_order if i not in already]
        sel.extend(remaining[:shortfall])

    mask = np.zeros(N, dtype=bool)
    mask[np.array(sel, dtype=np.int64)] = True
    return mask