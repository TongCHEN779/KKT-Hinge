"""
run_search.py
=============
CLI entry point for inverse-SVM search on image datasets (MNIST, CIFAR-10).
Classwise hard labels only.

Mode 1 — synthetic support vectors (jointly optimise x and c)
─────────────────────────────────────────────────────────────
The searcher invents `--num_support` synthetic images x_i and dual
coefficients c_i that satisfy the chosen stationarity conditions.
Optionally re-syncs labels every N steps (or once at "end") to rescue
strays whose anchor failed.

    python run_search.py \\
        --ckpt checkpoints/mnist.pt --dataset mnist \\
        --mode synthetic --method kkt \\
        --num_support 40 --steps 3000 \\
        --relabel_every end \\
        --out results/synth_kkt/

Mode 2 — coreset (optimisation-free hinge proximity proxy)
────────────────────────────────────────────────────────────
A single batched forward pass over the FULL training set scores every
sample by  exp(−max(0, m_min)² / σ²)  with m_min the SVM hinge margin.
The top-k samples by score, balanced across classes, become the coreset.

    python run_search.py \\
        --ckpt checkpoints/mnist.pt --dataset mnist \\
        --mode coreset \\
        --num_support 200 \\
        --out results/coreset_proxy/

Initialisation options (synthetic mode)
────────────────────────────────────────
    --init gaussian          : x ~ N(0.5, x_sigma)   [default]
    --init data              : x drawn from real training data (class-matched)
    --init_pool_size N       : how many train samples to load into the pool

SV-only retrained-model gauge
─────────────────────────────
After search, optionally trains a fresh network on the kept SVs only
and reports its accuracy on the original test set — a quick "compression
quality" readout.  See train_on_set.py for the full multi-baseline study.
"""

from __future__ import annotations
import argparse
import os
import numpy as np
import torch

from train_hinge  import MNISTNet, CIFAR10Net, BinaryRestrictedModel
from searcher     import (InverseSVMSearch, SearchConfig, SearchResult,
                          proxy_coreset_scores, proxy_ce_grad_norm,
                          proxy_threshold_scores,
                          select_balanced_topk)
from data_utils   import (build_init_pool, get_input_shape,
                           get_num_classes, get_class_names,
                           load_dataset, filter_to_classes)
from visualise    import (plot_support_vectors, plot_loss_history,
                           plot_dual_coefficients,
                           evaluate_kkt, evaluate_sv_only_model,
                           evaluate_random_baseline,
                           print_evaluation_summary)


def _parse_relabel_every(s: str):
    """argparse type for --relabel_every; accepts 'end' or non-negative int."""
    s_clean = str(s).strip().lower()
    if s_clean == "end":
        return "end"
    try:
        n = int(s_clean)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--relabel_every must be a non-negative integer or 'end' "
            f"(got {s!r})")
    if n < 0:
        raise argparse.ArgumentTypeError(
            f"--relabel_every must be >= 0 (got {n})")
    return n


def _parse_class_pair(s: str):
    """argparse type for --classes; accepts 'A,B' with A != B both int."""
    parts = [p.strip() for p in str(s).split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"--classes expects 'A,B' (two integers separated by a comma); "
            f"got {s!r}")
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--classes expects two integers; got {s!r}")
    if a == b:
        raise argparse.ArgumentTypeError(
            f"--classes must be two DIFFERENT classes; got {a},{b}")
    return (a, b)


# ──────────────────────────────────────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────────────────────────────────────

def load_model(ckpt_path: str, dataset: str, device: torch.device):
    ckpt        = torch.load(ckpt_path, map_location=device)
    saved_args  = ckpt.get("args", {})
    feature_dim = saved_args.get("feature_dim", 128)
    ModelCls    = MNISTNet if dataset == "mnist" else CIFAR10Net
    model       = ModelCls(feature_dim=feature_dim)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    print(f"Loaded checkpoint: {ckpt_path}  "
          f"(best_acc={ckpt.get('best_acc', '?'):.4f})")
    return model


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # ── checkpoint & dataset ───────────────────────────────────────────────
    p.add_argument("--ckpt",      required=True)
    p.add_argument("--dataset",   default="mnist", choices=["mnist", "cifar10"])
    p.add_argument("--data_root", default="./data")
    p.add_argument("--classes",   type=_parse_class_pair, default=None,
                   metavar="A,B",
                   help="Restrict to a BINARY classification problem on "
                        "two of the original classes, e.g. '3,8' for "
                        "MNIST.  All search and evaluation (proxy, "
                        "synthetic SV searcher, SV-only / random "
                        "retraining gauges, test-set scoring) then run "
                        "on this two-class subset, with labels remapped "
                        "to {0, 1}.  Multi-class hinge is approximate; "
                        "this gives a clean one-vs-one SVM analysis.")

    # ── mode, method ───────────────────────────────────────────────────────
    p.add_argument("--mode",   default="synthetic",
                   choices=["synthetic", "coreset"],
                   help="synthetic: invent x_i and c_i jointly via the "
                        "searcher.  coreset: rank existing training "
                        "points by the proxy score (no optimisation).")
    p.add_argument("--method", default="kkt",
                   choices=["kkt", "ce", "threshold", "match"],
                   help="Loss family for both synthetic and coreset:\n"
                        "  kkt : SVM hinge KKT (L1 stationarity, L3 "
                        "complementary slackness, L4 primal feasibility, "
                        "boundary-proximity proxy).\n"
                        "  ce  : cross-entropy KKT analog — induced "
                        "Lagrangian Σ λ_i ∇ L_CE = 0 at the last layer "
                        "(L1_ce stationarity, L4_ce CE-anchor primal "
                        "feasibility, GraNd / EL2N gradient-norm proxy).\n"
                        "  threshold : KKT of the feasibility problem "
                        "min ‖W‖² s.t. ℓ_CE,i ≤ ε.  Stationarity "
                        "‖W^* + Σ α_i g_i‖² + complementary slackness "
                        "Σ [α_i max(0, ε−ℓ_CE,i)]².  Sparse α_i on the "
                        "high-CE-loss subset (active set).\n"
                        "  match : Margin Distribution Matching (MDM).  "
                        "Matches the per-class distribution of the "
                        "hinge proxy h(x) = f_y − max_{k≠y} f_k − T "
                        "between synthetic / coreset and real data via "
                        "1-D 1-Wasserstein distance.  DC-style "
                        "distillation specialised to the task-relevant "
                        "1-D feature projection.")
    p.add_argument("--multiclass", default="auto",
                   choices=["auto", "ovr", "ww"],
                   help="Multi-class SVM formulation:\n"
                        "  auto : ww if num_classes > 2 (and no --classes "
                        "given), else ovr (default).\n"
                        "  ww   : Weston-Watkins / Crammer-Singer pair "
                        "hinge — pair margin f_{y_i}(x) − f_k(x) − 1.  "
                        "Matches what `multiclass_hinge_loss` trains the "
                        "network on, so the SV analysis is consistent "
                        "with the model's training objective.  "
                        "Recommended for K > 2.\n"
                        "  ovr  : one-vs-rest hinge.  Equivalent to ww "
                        "for K = 2; an approximation otherwise.")

    # ── problem size ───────────────────────────────────────────────────────
    p.add_argument("--num_support",  type=int,   default=40,
                   help="Final number of support vectors to KEEP — top-k "
                        "by c_i, balanced across classes.\n"
                        "  synthetic : top-k of the optimised pool of "
                        "size m = --synthetic_pool.\n"
                        "  coreset   : top-k of the proxy-scored pool.")
    p.add_argument("--synthetic_pool", type=int, default=0,
                   help="(synthetic) optimisation pool size m.  The "
                        "searcher updates m (x_i, c_i) pairs each step "
                        "and we sort by c_i to keep the top --num_support.\n"
                        "  0 = use the (binary-subset) dataset size — "
                        "most principled but memory-heavy on large data.\n"
                        "  m >= num_support : explicit pool size.")
    p.add_argument("--C",            type=float, default=1.0)

    # ── optimisation ───────────────────────────────────────────────────────
    p.add_argument("--steps",     type=int,   default=3000)
    p.add_argument("--lr_x",      type=float, default=1e-2)
    p.add_argument("--lr_c",      type=float, default=1e-2)
    p.add_argument("--log_every", type=int,   default=200)
    p.add_argument("--seed",      type=int,   default=42)

    # ── label strategy (classwise only) ────────────────────────────────────
    p.add_argument("--label_strategy", default="balanced",
                   choices=["balanced", "random"],
                   help="(classwise) how to assign hard labels")

    # ── initialisation ─────────────────────────────────────────────────────
    p.add_argument("--init",           default="gaussian",
                   choices=["gaussian", "data"])
    p.add_argument("--init_pool_size", type=int,   default=500)
    p.add_argument("--x_sigma",        type=float, default=0.1)

    # ── KKT weights ────────────────────────────────────────────────────────
    p.add_argument("--lambda_L1",  type=float, default=1.0,
                   help="primal weight stationarity ‖w_L − Σ c_i y_i φ_i‖²")
    p.add_argument("--lambda_L2",  type=float, default=0.0,
                   help="feature stationarity (expensive 2nd-order autograd)")
    p.add_argument("--lambda_L3",  type=float, default=1.0,
                   help="complementary slackness Σ [c_i (y(⟨w,φ⟩−b)−1)]²")
    p.add_argument("--lambda_L4",  type=float, default=1.0,
                   help="primal feasibility — KKT margin barrier:\n"
                        "  Σ [max(0, 1 − y(⟨w,φ⟩−b))]²\n"
                        "Keeps synthetic x_i on the correct side of the "
                        "SVM margin during optimisation.  Set to 0 to "
                        "disable.")
    p.add_argument("--lambda_reg", type=float, default=1e-3)

    # ── Image-only priors ─────────────────────────────────────────────────
    p.add_argument("--tv_scale",            type=float, default=1.0)
    p.add_argument("--alpha_scale",         type=float, default=1e-5)
    p.add_argument("--pixel_scale",         type=float, default=1.0)

    # ── Classification / diversity losses ──────────────────────────────────
    p.add_argument("--lambda_cls",       type=float, default=1.0)
    p.add_argument("--lambda_div_inter", type=float, default=0.1)
    p.add_argument("--lambda_div_intra", type=float, default=0.01)
    p.add_argument("--cls_temperature",  type=float, default=1.0)

    # ── Warmup schedule ───────────────────────────────────────────────────
    p.add_argument("--warmup_mode",       default="none",
                   choices=["none", "linear", "cosine"],
                   help="none: constant weights | linear/cosine: ramp in "
                        "L1 and L2 after cls/L3 have anchored x to its class")
    p.add_argument("--warmup_end_frac",   type=float, default=0.5,
                   help="Fraction of steps at which all terms reach full weight")
    p.add_argument("--warmup_start_L1",   type=float, default=0.25,
                   help="Step fraction at which L1 starts ramping in")
    p.add_argument("--warmup_start_L2",   type=float, default=0.5,
                   help="Step fraction at which L2 starts ramping in")
    p.add_argument("--warmup_start_cls",  type=float, default=0.0)
    p.add_argument("--warmup_start_L3",   type=float, default=0.0)
    p.add_argument("--warmup_start_L4",   type=float, default=0.0)
    p.add_argument("--warmup_start_reg",  type=float, default=0.0)
    p.add_argument("--warmup_start_div",  type=float, default=0.0)

    # ── Coreset proxy ──────────────────────────────────────────────────────
    p.add_argument("--coreset_method",  default="proxy",
                   choices=["proxy", "optimize"],
                   help="How to compute c_i for each training point:\n"
                        "  proxy     : one-pass hinge-proximity score "
                        "(default; cheap and works well in practice).\n"
                        "  optimize  : solve the SVM dual via SGD on c_i "
                        "(L1 stationarity + L3 complementary slackness "
                        "+ entropy regulariser, with c clamped to "
                        "[0, C]).  Slower but recovers the principled "
                        "dual coefficients; pair with --steps and "
                        "--lr_c to control the search.")
    p.add_argument("--coreset_sigma",   type=float, default=1.0,
                   help="(coreset) bandwidth σ in the hinge proximity "
                        "score exp(−max(0, m_min)² / σ²).  Smaller = "
                        "stricter (only points very close to the SVM "
                        "margin score highly).")
    p.add_argument("--lambda_boundary", type=float, default=0.0,
                   help="(coreset/optimize) auxiliary curriculum signal: "
                        "adds −Σ c_i exp(−m²/σ²) to the KKT loss with "
                        "this weight.  0 = pure KKT.  Useful when L1+L3 "
                        "alone are slow to differentiate the c_i.")

    # ── threshold method (--method threshold) ──────────────────────────────
    p.add_argument("--threshold_quantile", type=float, default=0.7,
                   help="(method=threshold) quantile of the per-sample CE "
                        "loss used as ε.  q=0.7 → ε = 70-th percentile of "
                        "ℓ_CE on the pool, so the top 30%% of samples are "
                        "ACTIVE (allowed α_i > 0).  Ignored if "
                        "--threshold_eps > 0.")
    p.add_argument("--threshold_eps",      type=float, default=0.0,
                   help="(method=threshold) explicit absolute CE-loss "
                        "threshold ε in nats.  >0 overrides "
                        "--threshold_quantile.")
    p.add_argument("--threshold_lambda_slack", type=float, default=1.0,
                   help="(method=threshold) weight on the complementary-"
                        "slackness penalty Σ [α_i · max(0, ε − ℓ_CE,i)]².  "
                        "Higher = stricter sparsity (α_i must vanish on "
                        "samples below threshold).")

    # ── match method (--method match) ──────────────────────────────────────
    p.add_argument("--match_distance",      default="mean",
                   choices=["mean", "moments", "wasserstein"],
                   help="(method=match) per-class h-distribution distance.  "
                        "mean: (μ_s − μ_r)² — DM-style, first moment only "
                        "(default).  moments: + (σ_s − σ_r)² (adds variance).  "
                        "wasserstein: 1-D 1-Wasserstein (full distribution).")
    p.add_argument("--match_target_margin", type=float, default=1.0,
                   help="(method=match) target T in h(x) = f_y − max f_k − T.")
    p.add_argument("--match_n_quantiles",   type=int,   default=256,
                   help="(method=match, wasserstein) quantile-grid "
                        "resolution for the 1-D W_1 estimate.")
    p.add_argument("--match_lambda_l1",     type=float, default=0.01,
                   help="(method=match, coreset) L1 sparsity weight on c.  "
                        "Higher = sparser coreset.")
    p.add_argument("--match_real_batch",    type=int,   default=0,
                   help="(method=match) per-class real-data BATCH size used "
                        "as the matching target.  0 (default) uses the "
                        "full cached real-data h-distribution — "
                        "deterministic target that converges to a point.  "
                        "Positive (e.g. 256) samples a fresh per-class "
                        "batch of indices each iteration — stochastic "
                        "DM-style target that helps escape local optima.")
    p.add_argument("--match_target",        default="hinge",
                   choices=["hinge", "feature", "both"],
                   help="What to match between synthetic / coreset and real:\n"
                        "  hinge   : per-class hinge-proxy distribution "
                        "(the project's task-relevant 1-D projection).\n"
                        "  feature : per-class mean penultimate feature "
                        "(original DM, Zhao & Bilen 2023).\n"
                        "  both    : sum of hinge + λ_feat·feature, where "
                        "λ_feat = --match_lambda_feature.")
    p.add_argument("--match_lambda_feature", type=float, default=1.0,
                   help="(match_target=both) relative weight on the "
                        "feature-matching term.  Hinge term is fixed at 1.")
    p.add_argument("--coreset_pool",    type=int,   default=0,
                   help="(coreset) cap on the candidate pool size.  "
                        "0 = use the FULL training set.  Reduce only "
                        "for speed; the principled choice is 0.")
    p.add_argument("--proxy_batch",     type=int,   default=512,
                   help="(coreset) batch size for the one-pass proxy "
                        "forward pass.  Lower it if you OOM.")
    p.add_argument("--coreset_select",  default="top",
                   choices=["top", "medium", "bottom", "even",
                             "quantile", "uniform"],
                   help="Which slice of the c-ranked list to keep as the "
                        "final SV / coreset, balanced across classes.  "
                        "Applies to BOTH modes:\n"
                        "  coreset   — slices the proxy-scored training pool.\n"
                        "  synthetic — slices the optimised synthetic pool.\n"
                        "Choices:\n"
                        "  top      : highest c (closest to SVM margin) "
                        "[default; the actual support vectors].\n"
                        "  medium   : middle of the c distribution "
                        "(moderate distance from the boundary).\n"
                        "  bottom   : lowest c (deep interior, well-"
                        "classified — ablation baseline).\n"
                        "  even     : 1/3 top + 1/3 middle + 1/3 bottom.\n"
                        "  quantile : per class, samples at i/n_k-quantiles "
                        "of c (i = 0..n_k-1).  Uniform in CDF — each bin "
                        "holds the same NUMBER of samples; dense regions "
                        "of the distribution contribute most picks.\n"
                        "  uniform  : per class, samples uniformly spaced "
                        "in the c VALUE RANGE [c_min, c_max].  Each bin "
                        "spans the same RANGE of c; dense regions "
                        "contribute fewer picks, sparse / extreme "
                        "regions contribute more — useful when you want "
                        "an honest sample of the full c range "
                        "regardless of how the mass is distributed.")

    # ── Synthetic-mode label re-sync ──────────────────────────────────────
    p.add_argument("--relabel_every",     type=_parse_relabel_every, default=0,
                   help="(synthetic) re-label any synthetic x_i whose "
                        "CURRENT prediction strongly disagrees with its "
                        "assigned y_i.  Accepts:\n"
                        "  N (int > 0) : check every N optimisation steps.\n"
                        "  'end'       : check ONCE at the final step.\n"
                        "  0           : disabled.\n"
                        "Most points keep their label so the classification "
                        "anchor still functions normally.")
    p.add_argument("--relabel_threshold", type=float, default=0.,
                   help="(synthetic) min softmax confidence on an alternate "
                        "class required before a stray SV is re-labelled.")

    # ── SV-only / random-baseline retrained-model gauges ──────────────────
    p.add_argument("--sv_eval",        action="store_true",
                   help="After search, train a fresh model on the kept SVs "
                        "only and report its accuracy on the held-out test "
                        "set.  See train_on_set.py for the full study.")
    p.add_argument("--random_eval",    action="store_true",
                   help="After search, train a fresh model on a SIZE-MATCHED "
                        "stratified random subset of the training set, for "
                        "an apples-to-apples comparison against the SV-only "
                        "model.  Tells you whether the SV selection is "
                        "doing real work over a random pick of the same "
                        "budget.  Implies the same retrain hyperparams as "
                        "--sv_eval.")
    p.add_argument("--sv_eval_epochs", type=int,   default=50,
                   help="(sv_eval / random_eval) epochs for the retraining.  "
                        "Keep small for a quick gauge; bump for a more "
                        "reliable number.")
    p.add_argument("--sv_eval_lr",     type=float, default=1e-3)
    p.add_argument("--sv_eval_bs",     type=int,   default=64)
    p.add_argument("--random_seed",    type=int,   default=12345,
                   help="(random_eval) seed for the stratified random "
                        "subset, independent of --seed.")

    # ── output ─────────────────────────────────────────────────────────────
    p.add_argument("--out", default="results/run")
    p.add_argument("--compute_only", action="store_true",
                   help="Phase-1 mode: compute scores and save result.pt, "
                        "then stop.  Skips selection (no sel_mask), "
                        "image-grid plotting, KKT post-hoc evaluation, "
                        "and the SV-only / random retraining gauges.  "
                        "Use sweep_eval.py or view_selection.py on the "
                        "saved result.pt to do selection + evaluation.")

    return p


def _run_synthetic(args, model, input_shape, num_classes, device,
                    train_size: int):
    """Use the InverseSVMSearch optimisation loop for synthetic mode.

    Optimises over m = --synthetic_pool synthetic (x_i, c_i) pairs.
    Final top-k selection (size --num_support) is applied later.
    """
    init_x_pool = init_x_pool_y = None
    if args.init == "data":
        print(f"Loading real-data init pool (size={args.init_pool_size}) …")
        # Load extra so we have enough after the binary filter
        load_n = (args.init_pool_size * 5
                  if args.classes is not None else args.init_pool_size)
        init_x_pool, init_x_pool_y = build_init_pool(
            args.dataset, load_n, args.data_root, args.seed)
        if args.classes is not None:
            init_x_pool, init_x_pool_y = filter_to_classes(
                init_x_pool, init_x_pool_y, *args.classes)
            init_x_pool = init_x_pool[:args.init_pool_size]
            init_x_pool_y = init_x_pool_y[:args.init_pool_size]
        print(f"  pool shape: {init_x_pool.shape}")

    # m = optimisation pool size; 0 means "use dataset size".
    m = args.synthetic_pool if args.synthetic_pool > 0 else train_size
    m = max(m, args.num_support)
    if args.compute_only:
        print(f"[synthetic] optimising over {m} synthetic (x_i, c_i) "
              f"pairs; saving the FULL scored pool for phase-2 "
              f"selection (--num_support / --coreset_select are "
              f"applied later by view_selection.py / sweep_eval.py).")
    else:
        print(f"[synthetic] optimising over {m} synthetic (x_i, c_i) "
              f"pairs; will keep {args.coreset_select}-"
              f"{args.num_support} by c_i.")

    cfg = SearchConfig(
        mode            = "synthetic",
        method          = args.method,
        multiclass      = args.multiclass,
        num_support     = m,
        num_classes     = num_classes,
        C               = args.C,
        label_strategy  = args.label_strategy,
        init_mode       = args.init,
        x_sigma         = args.x_sigma,
        init_x_pool     = init_x_pool,
        init_x_pool_y   = init_x_pool_y,
        steps           = args.steps,
        lr_x            = args.lr_x,
        lr_c            = args.lr_c,
        log_every       = args.log_every,
        seed            = args.seed,
        # KKT
        lambda_L1       = args.lambda_L1,
        lambda_L2       = args.lambda_L2,
        lambda_L3       = args.lambda_L3,
        lambda_L4       = args.lambda_L4,
        lambda_reg      = args.lambda_reg,
        # Threshold method
        threshold_quantile     = args.threshold_quantile,
        threshold_eps          = args.threshold_eps,
        threshold_lambda_slack = args.threshold_lambda_slack,
        # Match method
        match_distance         = args.match_distance,
        match_target_margin    = args.match_target_margin,
        match_n_quantiles      = args.match_n_quantiles,
        match_lambda_l1        = args.match_lambda_l1,
        match_real_batch       = args.match_real_batch,
        match_target           = args.match_target,
        match_lambda_feature   = args.match_lambda_feature,
        match_real_pool        = init_x_pool,
        match_real_labels      = init_x_pool_y,
        # Image priors
        tv_scale             = args.tv_scale,
        alpha_scale          = args.alpha_scale,
        pixel_scale          = args.pixel_scale,
        # Classification / diversity
        lambda_cls           = args.lambda_cls,
        lambda_div_inter     = args.lambda_div_inter,
        lambda_div_intra     = args.lambda_div_intra,
        cls_temperature      = args.cls_temperature,
        # Warmup
        warmup_mode          = args.warmup_mode,
        warmup_end_frac      = args.warmup_end_frac,
        warmup_start_cls     = args.warmup_start_cls,
        warmup_start_L3      = args.warmup_start_L3,
        warmup_start_L4      = args.warmup_start_L4,
        warmup_start_L1      = args.warmup_start_L1,
        warmup_start_L2      = args.warmup_start_L2,
        warmup_start_reg     = args.warmup_start_reg,
        warmup_start_div     = args.warmup_start_div,
        # Label re-sync
        relabel_every        = args.relabel_every,
        relabel_threshold    = args.relabel_threshold,
    )
    searcher = InverseSVMSearch(model, input_shape, cfg)
    return searcher.fit(device=device)


def _run_coreset_optimize(args, model, num_classes, device):
    """
    Optimisation-based coreset: solve the SVM dual on c_i directly,
    using KKT residuals (L1 stationarity + L3 complementary slackness
    + entropy regulariser, with 0 ≤ c_i ≤ C enforced via sigmoid).

    Same downstream format as `_run_coreset_proxy` — saves a SearchResult
    with x = full pool, c = optimised dual coefficients, labels = y_i —
    so view_selection.py and sweep_eval.py both work transparently.
    """
    pool_cap = args.coreset_pool if args.coreset_pool > 0 else 10**9
    print(f"Loading training set as coreset pool …")
    pool_x, pool_y = build_init_pool(
        args.dataset, pool_cap, args.data_root, args.seed)
    if args.classes is not None:
        pool_x, pool_y = filter_to_classes(pool_x, pool_y, *args.classes)
        print(f"  filtered to classes {args.classes} → "
              f"{pool_x.shape[0]} samples")
    print(f"  pool shape: {pool_x.shape}")

    print(f"\n[coreset/optimize/{args.method}] solving dual on c_i for "
          f"{pool_x.size(0)} pool points")
    if args.method == "kkt":
        print(f"          loss = λ_L1·‖w − Σ c_i y_i φ_i‖² "
              f"+ λ_L3·Σ[c·m]² + λ_reg·H(c_norm)"
              + (f" + λ_boundary·boundary"
                 if args.lambda_boundary > 0 else ""))
    elif args.method == "ce":
        print(f"          loss = λ_L1·‖Σ (λ_i − 1) g_i^CE‖² + λ_reg·H(c_norm)")
    elif args.method == "threshold":
        print(f"          loss = λ_L1·‖W^* + Σ α_i g_i^CE‖² "
              f"+ λ_slack·Σ [α_i·max(0,ε−ℓ_CE,i)]² + λ_reg·H(c_norm)")
        print(f"          ε from quantile={args.threshold_quantile} "
              f"(or --threshold_eps={args.threshold_eps} if > 0); "
              f"λ_slack={args.threshold_lambda_slack}")
    elif args.method == "match":
        print(f"          loss = W_1(P_h^{{pool, weighted by c}}, "
              f"P_h^{{full}}) + λ_l1·‖c‖_1/N")
        print(f"          per-class hinge-proxy matching; "
              f"T={args.match_target_margin}, "
              f"distance={args.match_distance}, "
              f"λ_l1={args.match_lambda_l1}")
    print(f"          ({args.steps} SGD steps, lr_c={args.lr_c}, "
          f"C={args.C})")

    cfg = SearchConfig(
        mode            = "coreset",
        method          = args.method,
        multiclass      = args.multiclass,
        num_support     = pool_x.size(0),     # informative; coreset uses pool
        num_classes     = num_classes,
        C               = args.C,
        init_x_pool     = pool_x,
        init_x_pool_y   = pool_y,
        steps           = args.steps,
        lr_x            = args.lr_x,
        lr_c            = args.lr_c,
        log_every       = args.log_every,
        seed            = args.seed,
        lambda_L1       = args.lambda_L1,
        lambda_L3       = args.lambda_L3,
        lambda_reg      = args.lambda_reg,
        lambda_boundary = args.lambda_boundary,
        coreset_sigma   = args.coreset_sigma,
        threshold_quantile     = args.threshold_quantile,
        threshold_eps          = args.threshold_eps,
        threshold_lambda_slack = args.threshold_lambda_slack,
        match_distance         = args.match_distance,
        match_target_margin    = args.match_target_margin,
        match_n_quantiles      = args.match_n_quantiles,
        match_lambda_l1        = args.match_lambda_l1,
        match_real_batch       = args.match_real_batch,
        match_target           = args.match_target,
        match_lambda_feature   = args.match_lambda_feature,
        match_real_pool        = pool_x,
        match_real_labels      = pool_y,
    )
    searcher = InverseSVMSearch(model, get_input_shape(args.dataset), cfg)
    return searcher.fit(device=device)


def _run_coreset_proxy(args, model, num_classes, device):
    """Optimisation-free: rank training set by either the hinge proximity
    (KKT method) or per-sample CE gradient norm (CE method, GraNd / EL2N).
    Returns a SearchResult whose .x is the FULL pool and .c is the proxy
    score; downstream code applies balanced top-k selection."""
    pool_cap = args.coreset_pool if args.coreset_pool > 0 else 10**9
    print(f"Loading training set as coreset pool …")
    pool_x, pool_y = build_init_pool(
        args.dataset, pool_cap, args.data_root, args.seed)
    if args.classes is not None:
        pool_x, pool_y = filter_to_classes(pool_x, pool_y, *args.classes)
        print(f"  filtered to classes {args.classes} → "
              f"{pool_x.shape[0]} samples")
    print(f"  pool shape: {pool_x.shape}")

    if args.method == "match":
        raise ValueError(
            "method='match' has no one-pass proxy (the matching objective "
            "is intrinsically iterative).  Use --coreset_method optimize.")
    if args.method == "ce":
        print(f"\n[coreset/ce] scoring {pool_x.size(0)} samples by GraNd:\n"
              f"          score_i = ‖∇_{{w_L}} L_CE(x_i, y_i)‖²\n"
              f"                  = ‖p_i − e_{{y_i}}‖² · ‖φ_i‖²")
        c_proxy = proxy_ce_grad_norm(
            model, pool_x, pool_y,
            device     = device,
            batch_size = args.proxy_batch,
        )
    elif args.method == "threshold":
        print(f"\n[coreset/threshold] scoring {pool_x.size(0)} samples by:\n"
              f"          score_i = max(0, ℓ_CE,i − ε) · ‖g_i‖_F\n"
              f"          ε  = quantile_{args.threshold_quantile}(ℓ_CE) "
              f"(or {args.threshold_eps} if > 0)")
        c_proxy = proxy_threshold_scores(
            model, pool_x, pool_y,
            threshold_quantile = args.threshold_quantile,
            threshold_eps      = args.threshold_eps,
            device             = device,
            batch_size         = args.proxy_batch,
        )
    else:
        print(f"\n[coreset/kkt] scoring {pool_x.size(0)} samples by\n"
              f"          score_i = exp(−max(0, m_min)² / σ²)   σ={args.coreset_sigma}\n"
              f"          m_min[i] = min_k (y_pm1[i,k] · logit[i,k] − 1)")
        c_proxy = proxy_coreset_scores(
            model, pool_x, pool_y,
            sigma       = args.coreset_sigma,
            num_classes = num_classes,
            device      = device,
            batch_size  = args.proxy_batch,
            multiclass  = args.multiclass,
        )
    print(f"  c range: [{float(c_proxy.min()):.4f}, "
          f"{float(c_proxy.max()):.4f}]")

    return SearchResult(
        x       = pool_x,
        c       = c_proxy,
        labels  = pool_y,
        losses  = {},
        history = [],
    )


def main():
    args = build_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    print(f"Device: {device}")
    print(f"Mode:   {args.mode}  |  Method: {args.method}"
          + (f"  |  Init: {args.init}" if args.mode == "synthetic" else ""))

    # ── Load model ────────────────────────────────────────────────────────
    model       = load_model(args.ckpt, args.dataset, device)
    input_shape = get_input_shape(args.dataset)
    num_classes = get_num_classes(args.dataset)
    class_names = get_class_names(args.dataset)

    # ── Resolve --multiclass auto → ovr/ww ────────────────────────────────
    # auto picks ww when there are more than two effective classes; for
    # the binary case (--classes A,B or a 2-class dataset) ovr is the
    # legacy / equivalent choice.
    eff_K = 2 if args.classes is not None else num_classes
    if args.multiclass == "auto":
        args.multiclass = "ww" if eff_K > 2 else "ovr"
    print(f"Multi-class formulation: {args.multiclass} "
          f"(effective K = {eff_K})")

    # ── Optional binary restriction ───────────────────────────────────────
    # If --classes A,B is given, wrap the model so all downstream code
    # sees a 2-class problem, and remember the original class names so
    # the visualisation still shows meaningful labels.
    if args.classes is not None:
        a, b = args.classes
        if a >= num_classes or b >= num_classes:
            raise SystemExit(
                f"--classes {a},{b} is out of range for the "
                f"{num_classes}-class {args.dataset} dataset")
        full_class_names = list(class_names)
        model        = BinaryRestrictedModel(model, a, b).to(device).eval()
        num_classes  = 2
        class_names  = [full_class_names[a], full_class_names[b]]
        print(f"[binary] restricted to classes {a} ({full_class_names[a]}) "
              f"vs {b} ({full_class_names[b]})  → labels remapped to (0, 1)")

    # ── Run ───────────────────────────────────────────────────────────────
    # `train_size` = effective training set size used as the default for
    # --synthetic_pool.  When --classes is set we count only the two
    # filtered classes; otherwise the full multi-class size.
    full_train = load_dataset(args.dataset, args.data_root, train=True)
    if args.classes is not None:
        # Count members of the two requested classes
        loader = torch.utils.data.DataLoader(full_train, batch_size=4096,
                                              shuffle=False, num_workers=2)
        train_size = 0
        for _, yb in loader:
            train_size += int(((yb == args.classes[0])
                               | (yb == args.classes[1])).sum())
    else:
        train_size = len(full_train)
    del full_train

    if args.mode == "coreset":
        if args.coreset_method == "optimize":
            result = _run_coreset_optimize(args, model, num_classes, device)
        else:
            result = _run_coreset_proxy(args, model, num_classes, device)
    else:
        result = _run_synthetic(args, model, input_shape, num_classes,
                                 device, train_size=train_size)

    # ── Phase-1 short-circuit ─────────────────────────────────────────────
    # In --compute_only mode we save the scored pool and exit.  Selection,
    # visualisation, KKT stats and retraining gauges all happen in phase 2
    # (sweep_eval.py / view_selection.py), which loads this result.pt and
    # applies whatever --coreset_select / --num_support / hyperparameter
    # combination the user wants without redoing the expensive scoring.
    if args.compute_only:
        torch.save({
            "x":              result.x,
            "c":              result.c,
            "labels":         result.labels,
            "initial_labels": getattr(result, "initial_labels", None),
            "losses":         result.losses,
            "history":        result.history,
            "snapshots":      result.snapshots,
            "relabel_log":    getattr(result, "relabel_log", []),
            "binary_classes": list(args.classes) if args.classes is not None else None,
            "class_names":    class_names,
            "config":         {k: v for k, v in vars(args).items()
                               if not isinstance(v, torch.Tensor)},
        }, os.path.join(args.out, "result.pt"))
        print(f"\n[compute_only] scored pool saved to {args.out}/result.pt")
        print(f"  pool size: {result.x.size(0)}")
        print(f"  c range:   [{float(result.c.min()):.4f}, "
              f"{float(result.c.max()):.4f}]")
        print(f"  next:      run sweep_eval.py or view_selection.py")
        return

    # ── Per-class balanced selection ──────────────────────────────────────
    # Both modes use the same slicing logic: keep top-k by c_i, balanced
    # across classes, with --coreset_select choosing top / medium /
    # bottom / even.  In synthetic mode the c values come from the
    # searcher's dual coefficients; in coreset mode they come from the
    # one-pass proxy score.  In either case "highest c = closest to the
    # SVM margin", so the same selection semantics apply.
    if args.num_support < result.x.size(0):
        sel_mask = select_balanced_topk(
            result.c, result.labels, args.num_support, num_classes,
            mode=args.coreset_select)
    else:
        sel_mask = np.ones(result.x.size(0), dtype=bool)

    # Subset for visualisation: image grid renders only the selected SVs
    # (sorted by c descending so the top ones come first).
    sel_idx     = np.where(sel_mask)[0]
    order       = np.argsort(-result.c.cpu().numpy()[sel_idx])
    sel_sorted  = sel_idx[order]
    sub_result  = SearchResult(
        x       = result.x[sel_sorted],
        c       = result.c[sel_sorted],
        labels  = result.labels[sel_sorted],
        losses  = result.losses,
        history = result.history,
    )

    # Re-labelled mask, restricted to the selection (for gold borders)
    if result.initial_labels is not None:
        init_lbl          = result.initial_labels.cpu().numpy()
        relabel_mask_full = (init_lbl != result.labels.cpu().numpy())
        relabel_mask_sel  = relabel_mask_full[sel_sorted]
    else:
        relabel_mask_full = np.zeros(len(result.c), dtype=bool)
        relabel_mask_sel  = np.zeros(len(sel_sorted), dtype=bool)

    # ── Visualise ─────────────────────────────────────────────────────────
    plot_support_vectors(
        sub_result, args.dataset, args.out, class_names,
        max_show=min(args.num_support, sub_result.x.size(0)),
        relabel_mask=relabel_mask_sel,
        filename="support_vectors.png",
    )
    plot_dual_coefficients(sub_result, args.out)

    if args.mode == "synthetic" and result.history:
        plot_loss_history(result.history, args.method, args.out)

    kkt_stats = evaluate_kkt(model, sub_result, num_classes, device)

    # ── SV-only retrained model (optional) ────────────────────────────────
    sv_train_acc = sv_test_acc = None
    if args.sv_eval:
        print(f"\n[sv_eval] training fresh model on {sub_result.x.size(0)} SVs "
              f"({args.sv_eval_epochs} epochs) …")
        sv_train_acc, sv_test_acc = evaluate_sv_only_model(
            sub_result, model, args.dataset, num_classes, device,
            data_root  = args.data_root,
            epochs     = args.sv_eval_epochs,
            lr         = args.sv_eval_lr,
            batch_size = args.sv_eval_bs,
            class_pair = args.classes,
        )

    # ── Random-baseline retrained model (size-matched, stratified) ────────
    rand_train_acc = rand_test_acc = None
    if args.random_eval:
        n_match = sub_result.x.size(0)
        print(f"\n[random_eval] training fresh model on {n_match} stratified "
              f"random training points ({args.sv_eval_epochs} epochs) …")
        rand_train_acc, rand_test_acc = evaluate_random_baseline(
            model, args.dataset, num_classes, n_match, device,
            data_root  = args.data_root,
            seed       = args.random_seed,
            epochs     = args.sv_eval_epochs,
            lr         = args.sv_eval_lr,
            batch_size = args.sv_eval_bs,
            class_pair = args.classes,
        )

    # ── Summary ───────────────────────────────────────────────────────────
    print_evaluation_summary(
        model, result, args.dataset, num_classes, device,
        sel_mask         = sel_mask,
        kkt_stats        = kkt_stats,
        sv_only_acc      = sv_train_acc,
        sv_only_test     = sv_test_acc,
        random_train_acc = rand_train_acc,
        random_test_acc  = rand_test_acc,
        select_mode      = args.coreset_select,
        class_pair       = args.classes,
        data_root        = args.data_root,
    )

    # ── Save ───────────────────────────────────────────────────────────────
    torch.save({
        "x":           result.x,
        "c":           result.c,
        "labels":      result.labels,
        "losses":      result.losses,
        "history":     result.history,
        "snapshots":   result.snapshots,
        "relabel_log": getattr(result, "relabel_log", []),
        "sel_mask":    sel_mask,
        "kkt":         kkt_stats,
        "sv_only_train_acc":  sv_train_acc,
        "sv_only_test_acc":   sv_test_acc,
        "random_train_acc":   rand_train_acc,
        "random_test_acc":    rand_test_acc,
        # Binary-restriction info (None for multi-class runs)
        "binary_classes":     list(args.classes) if args.classes is not None else None,
        "class_names":        class_names,
        "config":      {k: v for k, v in vars(args).items()
                        if not isinstance(v, torch.Tensor)},
    }, os.path.join(args.out, "result.pt"))

    print(f"\nAll outputs saved to:  {args.out}/")


if __name__ == "__main__":
    main()