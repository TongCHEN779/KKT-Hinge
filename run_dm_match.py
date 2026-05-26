"""
run_dm_match.py
===============
Distribution-Matching-style synthesis of support vectors.  Port of
`main_DM.py` from VICO-UoE/DatasetCondensation (Zhao & Bilen, "Dataset
Condensation with Distribution Matching", WACV 2023) with a generalised
matching objective.

Three matching targets (--match_target):
  • feature : ‖μ_φ^real − μ_φ^synth‖²₂   per class
              (original DM — match per-class mean penultimate features)
  • hinge   : ( μ_h^real − μ_h^synth )²  per class
              (our variant — match per-class mean hinge proxies
              h(x; θ) = f_y(x) − max_{k≠y} f_k(x) − T)
  • both    : hinge + match_lambda_feature · feature
              (combined — match features AND geometry of the boundary)

Recipe (closely follows main_DM.py):
  • One iteration  =  one batch of REAL images per class + one batch of
    synthetic images per class (size --ipc).
  • DSA-style differentiable augmentation applied with the SAME seed to
    real and synthetic batches (siamese).
  • Per-class loss is summed and averaged across iterations.
  • Optimiser: SGD with momentum on the synthetic images.

Two network sources (--source):
  • "trained" : Use a single FIXED trained checkpoint as θ throughout.
                Hinge proxy is computed against the trained decision
                boundary.  Matches the project's "post-hoc SV analysis
                of a trained model" framing.

  • "random"  : Use a FRESH RANDOMLY-INITIALISED network at every
                iteration (DM's choice).  No --ckpt required.  Although
                any single random network has an arbitrary decision
                boundary (and therefore a meaningless absolute hinge-
                proxy value), the matching signal averaged over many
                random networks coherently constrains the synthetic
                data: two batches that are statistically similar in
                input space produce statistically similar hinge-proxy
                distributions through a random network, and matching
                this across many networks pulls the synthetic
                distribution toward the real one.

                In random-network mode the post-hoc c is computed as
                the average hinge-proxy boundary score over an
                ensemble of fresh random networks (--random_eval_nets).

Differences from DM:
  • Replaces  ‖μ_features(real) − μ_features(synth)‖²  with
              ( μ_h(real)        − μ_h(synth) )²
    — first-moment matching on the *task-relevant* 1-D projection.

Usage
-----
    # Original DM (feature matching) — baseline:
    python run_dm_match.py --source trained --dataset cifar10 \\
        --ckpt checkpoints/cifar10_ce.pt \\
        --match_target feature \\
        --ipc 10 --iters 20000 --lr_img 1.0 \\
        --init real --dsa_strategy color_crop_cutout_flip_scale \\
        --out results/dm/cifar10_ipc10/

    # Our variant (hinge-proxy matching):
    python run_dm_match.py --source trained --dataset cifar10 \\
        --ckpt checkpoints/cifar10_ce.pt \\
        --match_target hinge \\
        --ipc 10 --iters 20000 --lr_img 1.0 \\
        --init real --dsa_strategy color_crop_cutout_flip_scale \\
        --out results/dm_hinge/cifar10_ipc10/

    # Combined (DM + hinge):
    python run_dm_match.py --source trained --dataset cifar10 \\
        --ckpt checkpoints/cifar10_ce.pt \\
        --match_target both --match_lambda_feature 1.0 \\
        --ipc 10 --iters 20000 --lr_img 1.0 \\
        --init real --dsa_strategy color_crop_cutout_flip_scale \\
        --out results/dm_both/cifar10_ipc10/

    # Random-network variant (no checkpoint required):
    python run_dm_match.py --source random --dataset cifar10 \\
        --match_target feature \\
        --ipc 10 --iters 20000 --lr_img 1.0 \\
        --init real --dsa_strategy color_crop_cutout_flip_scale \\
        --out results/dm_rand/cifar10_ipc10/
"""

from __future__ import annotations
import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image

from data_utils import (load_dataset, get_input_shape, get_num_classes,
                          get_class_names, _STATS)
from losses      import hinge_proxy_values, hinge_reg_values
from searcher    import SearchResult
from train_hinge import MNISTNet, CIFAR10Net


# ─────────────────────────────────────────────────────────────────────────────
# Differentiable Siamese Augmentation (lightweight inline version)
# ─────────────────────────────────────────────────────────────────────────────
#
# Each transformation takes (x, seed) and applies the same random
# parameters across the batch, derived deterministically from `seed`.
# Real and synthetic batches are augmented with the same seed in the
# same iteration so the matching is across SAME-augmentation pairs.

def _rng(seed: int, device):
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g

def _flip(x: torch.Tensor, seed: int) -> torch.Tensor:
    g = _rng(seed, x.device)
    do_flip = (torch.rand(1, generator=g).item() < 0.5)
    return x.flip(-1) if do_flip else x

def _crop(x: torch.Tensor, seed: int, pad: int = 4) -> torch.Tensor:
    g = _rng(seed, x.device)
    n, c, h, w = x.shape
    x_pad = F.pad(x, [pad, pad, pad, pad], mode="reflect")
    h_off = int(torch.randint(0, 2 * pad + 1, (1,), generator=g).item())
    w_off = int(torch.randint(0, 2 * pad + 1, (1,), generator=g).item())
    return x_pad[:, :, h_off:h_off + h, w_off:w_off + w]

def _color(x: torch.Tensor, seed: int) -> torch.Tensor:
    g = _rng(seed, x.device)
    # Brightness + contrast jitter, factor uniform in [1 - r, 1 + r]
    b = (torch.rand(1, generator=g).item() - 0.5) * 0.5      # ±0.25
    c = 0.5 + torch.rand(1, generator=g).item()              # 0.5..1.5
    x_mean = x.mean(dim=[2, 3], keepdim=True)
    return torch.clamp((x - x_mean) * c + x_mean + b, -3.0, 3.0)

def _scale(x: torch.Tensor, seed: int, max_ratio: float = 0.2) -> torch.Tensor:
    g = _rng(seed, x.device)
    n, c, h, w = x.shape
    s = 1.0 + (torch.rand(1, generator=g).item() * 2 - 1) * max_ratio
    new_h, new_w = max(8, int(h * s)), max(8, int(w * s))
    x_resized = F.interpolate(x, size=(new_h, new_w),
                                mode="bilinear", align_corners=False)
    # Center-crop / pad back to (h, w)
    pad_h = max(0, h - new_h)
    pad_w = max(0, w - new_w)
    x_resized = F.pad(x_resized,
                        [pad_w // 2, pad_w - pad_w // 2,
                         pad_h // 2, pad_h - pad_h // 2],
                        mode="reflect")
    off_h = max(0, (x_resized.size(2) - h) // 2)
    off_w = max(0, (x_resized.size(3) - w) // 2)
    return x_resized[:, :, off_h:off_h + h, off_w:off_w + w]

def _cutout(x: torch.Tensor, seed: int, ratio: float = 0.5) -> torch.Tensor:
    g = _rng(seed, x.device)
    n, c, h, w = x.shape
    cut_h = int(h * ratio); cut_w = int(w * ratio)
    y0 = int(torch.randint(0, h, (1,), generator=g).item())
    x0 = int(torch.randint(0, w, (1,), generator=g).item())
    y1 = min(h, y0 + cut_h);  x1 = min(w, x0 + cut_w)
    mask = torch.ones_like(x)
    mask[:, :, y0:y1, x0:x1] = 0.0
    return x * mask

_AUG_MAP = {
    "color":  _color,
    "crop":   _crop,
    "cutout": _cutout,
    "flip":   _flip,
    "scale":  _scale,
}

def diff_augment(x: torch.Tensor, strategy: str, seed: int) -> torch.Tensor:
    """Apply a list of augmentations sequentially with a shared seed."""
    if not strategy or strategy.lower() == "none":
        return x
    for op_name in strategy.split("_"):
        op = _AUG_MAP.get(op_name, None)
        if op is None:
            continue
        x = op(x, seed)
    return x


# ─────────────────────────────────────────────────────────────────────────────
# Model loading / generation
# ─────────────────────────────────────────────────────────────────────────────

def _model_cls(dataset: str):
    return MNISTNet if dataset == "mnist" else CIFAR10Net

def _load_trained_model(ckpt_path: str, dataset: str, device):
    """Load a trained checkpoint and put it in eval mode (BN stats frozen)."""
    ModelCls = _model_cls(dataset)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_args  = state.get("args", {}) or {}
    feature_dim = saved_args.get("feature_dim", 128)
    model = ModelCls(num_classes=get_num_classes(dataset),
                       feature_dim=feature_dim)
    model.load_state_dict(state["model_state"])
    return model.to(device).eval()

def _fresh_random_model(dataset: str, device, feature_dim: int = 128):
    """
    Instantiate a freshly random-initialised network.  Mirrors DM:
    set parameters to require_grad=False so we don't accidentally update
    them (we only optimise the synthetic images), put in TRAIN mode so
    BatchNorm uses batch statistics (no running stats to be trusted on
    a random network).
    """
    ModelCls = _model_cls(dataset)
    model = ModelCls(num_classes=get_num_classes(dataset),
                       feature_dim=feature_dim).to(device)
    model.train()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="DM-style synthesis of SVs.  Choose --match_target "
                    "feature (original DM), hinge (ours), or both.")
    p.add_argument("--dataset",   default="cifar10", choices=["mnist", "cifar10"])
    p.add_argument("--source",    default="trained",
                   choices=["trained", "random"],
                   help="Network θ source for the hinge proxy h(x; θ).\n"
                        "  trained: load --ckpt once, freeze, use throughout.\n"
                        "  random : sample a fresh random init network each\n"
                        "           --random_resample_every iters (DM-style).")
    p.add_argument("--ckpt",      default=None,
                   help="Trained checkpoint (required when --source trained).")
    p.add_argument("--random_resample_every", type=int, default=1,
                   help="(source=random) resample a fresh random network "
                        "every N iters.  N=1 (default) matches DM; larger "
                        "N reuses the same random net for several gradient "
                        "steps (cheaper, lower-variance gradients).")
    p.add_argument("--random_feature_dim",    type=int, default=128,
                   help="(source=random) feature_dim for the random net.")
    p.add_argument("--random_eval_nets",      type=int, default=10,
                   help="(source=random) number of random networks "
                        "averaged when computing the post-hoc c (boundary "
                        "score on the final synthetic x).  Larger = less "
                        "noisy ranking.")
    # ── stability knobs ────────────────────────────────────────────────────
    p.add_argument("--grad_accum_nets", type=int, default=1,
                   help="(source=random) number of random networks whose "
                        "loss is AVERAGED before each gradient step.  N=1 "
                        "is one-net-per-step (DM-style; noisy with hinge "
                        "proxy).  N=4-16 dramatically reduces variance — "
                        "use this whenever the per-step loss bounces by "
                        "5×+ in a single run.")
    p.add_argument("--match_metric",    default="l2",
                   choices=["l2", "l1"],
                   help="Per-class matching norm.  l2: (μ_r − μ_s)², "
                        "l1: |μ_r − μ_s|.  l1 is more robust to outlier "
                        "iterations with anomalously large net outputs.")
    p.add_argument("--normalize",       action="store_true",
                   help="Divide each class's loss by (std(h_real)² + 1e-6).  "
                        "Makes the loss scale-invariant — the per-class "
                        "term becomes a (signed-)Mahalanobis distance in "
                        "h-space.  Strongly recommended for source=random "
                        "where raw h scales vary wildly across random nets.")
    p.add_argument("--grad_clip",       type=float, default=0.0,
                   help="Global L2 norm clip on the gradient of the "
                        "synthetic images.  0 = off.  Try 1.0 if SGD steps "
                        "occasionally produce huge synthetic-image updates "
                        "(visible as the image grid briefly going to "
                        "extremes mid-training).")
    p.add_argument("--ema_log",         type=float, default=0.95,
                   help="EMA decay for the loss value printed in the log.  "
                        "0 = no smoothing (raw); 0.95 averages over ~20 "
                        "iters; 0.99 over ~100.  Doesn't affect the "
                        "optimisation, only the print.")
    p.add_argument("--ipc",       type=int, default=10,
                   help="Images per class to synthesise.")
    p.add_argument("--iters",     type=int, default=20000,
                   help="Outer iterations.")
    p.add_argument("--lr_img",    type=float, default=1.0,
                   help="SGD lr for synthetic images.  DM defaults to 1.0 "
                        "for ConvNet on CIFAR-10 with --ipc up to 50.")
    p.add_argument("--momentum",  type=float, default=0.5,
                   help="SGD momentum for synthetic-image update.")
    p.add_argument("--batch_real", type=int, default=256,
                   help="Real-batch size per class per iteration.")
    p.add_argument("--init",      default="real", choices=["real", "noise"],
                   help="Initialise synthetic images from random real "
                        "samples per class, or N(0, 1).")
    p.add_argument("--dsa_strategy", default="color_crop_cutout_flip_scale",
                   help="Underscore-joined list of DSA augmentations.  "
                        "Supported: color crop cutout flip scale.  "
                        "Use 'none' to disable.")
    p.add_argument("--target_margin", type=float, default=1.0,
                   help="T in h(x) = f_y − max f_k − T.")
    p.add_argument("--hinge_smooth_temp", type=float, default=0.0,
                   help="Replace the hard `max_{k≠y} f_k` in the hinge "
                        "proxy by the LogSumExp smooth-max with this "
                        "temperature τ.  0 (default) = hard max.  "
                        "τ = 1 is a smooth approximation that removes "
                        "discontinuities when the argmax switches "
                        "between competitors — strongly recommended "
                        "when matching is unstable.  Larger τ smooths "
                        "further but moves toward matching the MEAN "
                        "competitor rather than the WORST competitor.")
    p.add_argument("--hinge_form",     default="raw",
                   choices=["raw", "exp", "hinge_sq", "hinge_l1", "hinge_norm"],
                   help="Per-sample transformation applied to the hinge "
                        "proxy before matching.  raw (default) matches "
                        "h(x) directly.  exp/hinge_sq/hinge_l1/hinge_norm "
                        "transform h through a bounded function first; "
                        "the per-class mean of the bounded values is then "
                        "matched.  Bounded forms are more robust to "
                        "outlier samples and give a less spiky loss "
                        "landscape.  hinge_sq combines well with "
                        "--hinge_smooth_temp 1 for the smoothest gradient.")
    p.add_argument("--hinge_form_sigma", type=float, default=1.0,
                   help="(hinge_form=exp) bandwidth σ in exp(−max(0,h)²/σ²).")
    p.add_argument("--match_target",  default="hinge",
                   choices=["hinge", "feature", "both"],
                   help="What to match between synthetic and real:\n"
                        "  hinge   : per-class mean hinge proxy (project's "
                        "task-relevant 1-D projection).\n"
                        "  feature : per-class mean penultimate feature "
                        "(original DM).\n"
                        "  both    : sum of hinge + λ_feat · feature.")
    p.add_argument("--match_lambda_feature", type=float, default=1.0,
                   help="(match_target=both) weight on the feature term; "
                        "hinge term is fixed at 1.")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out",       required=True,
                   help="Output directory for result.pt and the periodic "
                        "image grids.")
    p.add_argument("--save_every", type=int, default=2000,
                   help="Save a PNG visualisation of the synthetic set "
                        "every N iterations.")
    p.add_argument("--log_every",  type=int, default=50,
                   help="Print the running matching loss every N iters.")
    p.add_argument("--seed",       type=int, default=0,
                   help="RNG seed used for synthetic-image init, real-batch "
                        "sampling, and DSA augmentations.  -1 = pick a "
                        "time-based random seed and PRINT it so the run is "
                        "reproducible after the fact.")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Resolve a time-based random seed if the user passed -1.  We print
    # the actual seed used so the run remains reproducible — re-running
    # with --seed <printed value> recovers the same init.
    if args.seed < 0:
        args.seed = int(time.time() * 1000) % (2**32 - 1)
        print(f"[seed] --seed=-1 → using time-based random seed {args.seed}; "
              f"re-run with --seed {args.seed} to reproduce.")
    torch.manual_seed(args.seed);  np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    print(f"Device       : {device}")
    print(f"Dataset      : {args.dataset}")
    print(f"Match target : {args.match_target}"
          + (f"  (λ_feat={args.match_lambda_feature})"
             if args.match_target == "both" else ""))
    print(f"Source       : {args.source}")
    if args.source == "trained":
        print(f"Checkpoint   : {args.ckpt}")
    else:
        print(f"Random nets  : fresh every {args.random_resample_every} iter(s), "
              f"feature_dim={args.random_feature_dim}")
    print(f"ipc          : {args.ipc}")
    print(f"Iterations   : {args.iters}")
    print(f"DSA strategy : {args.dsa_strategy}")

    channel, im_h, im_w = get_input_shape(args.dataset)
    num_classes = get_num_classes(args.dataset)
    class_names = get_class_names(args.dataset)
    mean, std   = _STATS[args.dataset]

    # ── Network handle ──────────────────────────────────────────────────────
    # In "trained" mode we load it once and use it throughout.
    # In "random"  mode we instantiate a new random net inside the loop.
    if args.source == "trained":
        if not args.ckpt:
            raise SystemExit("--source trained requires --ckpt")
        net = _load_trained_model(args.ckpt, args.dataset, device)
        for prm in net.parameters():
            prm.requires_grad_(False)
    else:
        if args.ckpt:
            print("[note] --ckpt is ignored when --source random")
        net = None   # built per iteration below

    # ── Load training set, organise by class ────────────────────────────────
    dst_train = load_dataset(args.dataset, args.data_root, train=True)
    # Materialise to a single tensor (CIFAR-10 ≈ 600 MB normalised) so per-class
    # sampling is cheap.  For larger datasets this should switch to a
    # DataLoader with WeightedRandomSampler.
    print("Loading training set into memory …")
    images_all, labels_all = [], []
    for img, lab in dst_train:
        images_all.append(img.unsqueeze(0))
        labels_all.append(int(lab))
    images_all = torch.cat(images_all).to(device)
    labels_all = torch.tensor(labels_all, dtype=torch.long, device=device)
    indices_class = [[] for _ in range(num_classes)]
    for i, lab in enumerate(labels_all.tolist()):
        indices_class[lab].append(i)
    for c in range(num_classes):
        print(f"  class {c}: {len(indices_class[c])} real images")

    def get_images(c: int, n: int) -> torch.Tensor:
        idx = np.random.permutation(indices_class[c])[:n]
        return images_all[idx]

    # ── Initialise synthetic images ─────────────────────────────────────────
    syn_shape = (num_classes * args.ipc, channel, im_h, im_w)
    if args.init == "real":
        print("Initialising synthetic images from random real samples.")
        image_syn = torch.empty(syn_shape, device=device)
        for c in range(num_classes):
            image_syn[c * args.ipc:(c + 1) * args.ipc] = get_images(c, args.ipc).detach()
    else:
        print("Initialising synthetic images from N(0, 1) noise.")
        image_syn = torch.randn(syn_shape, device=device)
    image_syn.requires_grad_(True)

    label_syn = torch.tensor(
        np.repeat(np.arange(num_classes), args.ipc), dtype=torch.long, device=device)

    # ── Optimiser on synthetic images only (no model params, no c) ──────────
    optim_img = torch.optim.SGD([image_syn], lr=args.lr_img, momentum=args.momentum)

    # ── Helper: one matching pass through ONE network ──────────────────────
    def _matching_loss_one_net(some_net, dsa_seed):
        """Return per-iteration loss summed across classes, going through
        the given network.  Dispatches on args.match_target ∈
        {hinge, feature, both}."""
        loss_n = torch.tensor(0.0, device=device)
        for c in range(num_classes):
            img_real = get_images(c, args.batch_real)
            img_syn  = image_syn[c * args.ipc:(c + 1) * args.ipc]
            img_real = diff_augment(img_real, args.dsa_strategy,
                                     seed=dsa_seed + c)
            img_syn  = diff_augment(img_syn,  args.dsa_strategy,
                                     seed=dsa_seed + c)

            yb_r = torch.full((img_real.size(0),), c,
                                dtype=torch.long, device=device)
            yb_s = torch.full((img_syn.size(0),), c,
                                dtype=torch.long, device=device)

            # ── Hinge-proxy mean matching ──────────────────────────────
            # The per-sample quantity matched is controlled by:
            #   --hinge_smooth_temp τ  : smooth-max in the proxy itself
            #                            (smoothes rank-2 competitor flips)
            #   --hinge_form          : raw h, or a bounded transform of it
            #                            (exp / hinge_sq / hinge_l1 / hinge_norm)
            # The mean of these per-sample values is then matched between
            # real and synth, per class.
            term_h = torch.tensor(0.0, device=device)
            if args.match_target in ("hinge", "both"):
                def _per_sample(logits, ys):
                    if args.hinge_form == "raw":
                        return hinge_proxy_values(
                            logits, ys,
                            target_margin = args.target_margin,
                            smooth_temp   = args.hinge_smooth_temp)
                    return hinge_reg_values(
                        logits, ys,
                        target_margin = args.target_margin,
                        smooth_temp   = args.hinge_smooth_temp,
                        mode          = args.hinge_form,
                        sigma         = args.hinge_form_sigma)
                with torch.no_grad():
                    logits_r = some_net(img_real)
                    h_real = _per_sample(logits_r, yb_r)
                logits_s = some_net(img_syn)
                h_syn = _per_sample(logits_s, yb_s)
                diff = h_real.mean() - h_syn.mean()
                term_h = (diff.pow(2) if args.match_metric == "l2"
                                       else diff.abs())
                if args.normalize:
                    std_r = h_real.std(unbiased=False).detach()
                    scale = (std_r.pow(2) + 1e-6 if args.match_metric == "l2"
                                                  else std_r + 1e-6)
                    term_h = term_h / scale

            # ── Feature mean matching (original DM) ────────────────────
            term_phi = torch.tensor(0.0, device=device)
            if args.match_target in ("feature", "both"):
                with torch.no_grad():
                    phi_real = some_net.phi(img_real)
                phi_syn = some_net.phi(img_syn)
                # Per-class squared L2 distance between mean features
                term_phi = (phi_real.mean(dim=0) - phi_syn.mean(dim=0)).pow(2).sum()

            if args.match_target == "hinge":
                loss_n = loss_n + term_h
            elif args.match_target == "feature":
                loss_n = loss_n + term_phi
            else:  # both
                loss_n = loss_n + term_h + args.match_lambda_feature * term_phi
        return loss_n

    # ── Optimisation loop ───────────────────────────────────────────────────
    print(f"\n=== Starting {args.match_target}-matching ({args.iters} iters) ===")
    history    = []
    loss_ema   = None
    t0         = time.time()
    iter_net   = net   # may be replaced inside the loop when source=random

    for it in range(args.iters + 1):

        if it > 0 and it % args.save_every == 0 or it == args.iters:
            _save_grid(image_syn.detach(), args.ipc, num_classes,
                        os.path.join(args.out, f"syn_iter{it:06d}.png"),
                        mean, std, channel)

        # ── Build per-step loss, averaging over `grad_accum_nets` networks
        # (only random source benefits from accumulation; trained mode
        # always uses the single fixed `net`). ─────────────────────────────
        if args.source == "random":
            if it % max(args.random_resample_every, 1) == 0 or iter_net is None:
                iter_net = _fresh_random_model(
                    args.dataset, device,
                    feature_dim=args.random_feature_dim)
            n_accum = max(args.grad_accum_nets, 1)
        else:
            n_accum = 1

        loss_accum = torch.tensor(0.0, device=device)
        for k_acc in range(n_accum):
            # First net is the already-sampled iter_net; additional ones
            # are fresh draws so accumulation gives real variance reduction.
            cur_net = iter_net if k_acc == 0 else _fresh_random_model(
                args.dataset, device, feature_dim=args.random_feature_dim)
            dsa_seed = int(time.time() * 1000) % 1_000_000 + 9973 * k_acc
            loss_accum = loss_accum + _matching_loss_one_net(cur_net, dsa_seed)
        loss = loss_accum / n_accum

        optim_img.zero_grad()
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_([image_syn], args.grad_clip)
        optim_img.step()

        # EMA-smoothed loss for logging only (doesn't affect optimisation).
        if loss_ema is None:
            loss_ema = loss.item()
        else:
            loss_ema = args.ema_log * loss_ema + (1.0 - args.ema_log) * loss.item()

        if it % args.log_every == 0:
            elapsed = time.time() - t0
            print(f"iter {it:6d}  loss={loss.item():.6f}  "
                  f"ema={loss_ema:.6f}  elapsed={elapsed:7.1f}s")
            history.append({"step": it,
                             "loss": loss.item(),
                             "loss_ema": loss_ema,
                             "elapsed_s": elapsed})

    # ── Build a SearchResult-compatible result.pt ───────────────────────────
    # c values: post-hoc hinge-proxy boundary score on the final synthetic x.
    #   source=trained: one forward pass through the trained net.
    #   source=random : average the score over --random_eval_nets fresh
    #                   random networks (single random net would be too
    #                   noisy a ranking).
    print("\nComputing post-hoc c (hinge-proxy boundary score) …")
    with torch.no_grad():
        if args.source == "trained":
            eval_nets = [net]
        else:
            eval_nets = [
                _fresh_random_model(args.dataset, device,
                                     feature_dim=args.random_feature_dim)
                for _ in range(args.random_eval_nets)
            ]
            print(f"  averaging over {len(eval_nets)} random networks "
                  f"(each fresh init).")

        # Sum scores across nets, then average.
        score_sum = torch.zeros(image_syn.size(0))
        for eval_net in eval_nets:
            eval_net.eval()
            h_final = []
            bs = 512
            for i in range(0, image_syn.size(0), bs):
                logits = eval_net(image_syn[i:i + bs])
                h_final.append(hinge_proxy_values(
                    logits, label_syn[i:i + bs],
                    target_margin=args.target_margin))
            h_final = torch.cat(h_final).cpu()
            interior = h_final.clamp(min=0)
            score = torch.exp(-interior.pow(2))      # σ=1 by default
            bonus = torch.sigmoid(-h_final) * 1e-3
            score_sum = score_sum + (score + bonus)
        c_final = score_sum / max(len(eval_nets), 1)

    torch.save({
        "x":              image_syn.detach().cpu(),
        "c":              c_final,
        "labels":         label_syn.cpu(),
        "initial_labels": label_syn.cpu(),
        "losses":         history[-1] if history else {},
        "history":        history,
        "snapshots":      [],
        "relabel_log":    [],
        "binary_classes": None,
        "class_names":    class_names,
        "config":         vars(args),
    }, os.path.join(args.out, "result.pt"))

    print(f"\n[done] saved {image_syn.size(0)} synthetic images "
          f"({num_classes}×{args.ipc}) → {args.out}/result.pt")


def _save_grid(image_syn: torch.Tensor,
                 ipc: int, num_classes: int,
                 save_path: str,
                 mean, std, channel: int):
    """De-normalise and save the synthetic set as a (num_classes × ipc) grid."""
    img = image_syn.cpu().clone()
    for ch in range(channel):
        img[:, ch] = img[:, ch] * std[ch] + mean[ch]
    img.clamp_(0.0, 1.0)
    save_image(img, save_path, nrow=ipc)


if __name__ == "__main__":
    main()
