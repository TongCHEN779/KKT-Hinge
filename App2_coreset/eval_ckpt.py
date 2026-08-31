"""
eval_ckpt.py
============
Checkpoint loading for the App1 tooling (solve_kkt_qp.py, eval_coreset.py).
The architectures + `build_model` now live in the shared DSV/dsv_models.py; this module
re-exports them and adds `_load_model`, which rebuilds a network from a train_hinge.py
checkpoint and returns it exposing the `.phi(x)` interface for feature extraction.

Checkpoint format (written by train_hinge.py):
    {"model_state": state_dict, "args": vars(args), "epoch", "best_acc"}
`args` carries `dataset`, `feature_dim`, and (for fine-tuned runs) `pretrained` / `arch`.
"""
from __future__ import annotations
import os, sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
# shared architectures + factory (single source of truth for all DSV apps)
from dsv_models import (build_model, _canon, num_classes_for,        # noqa: F401 (re-exported)
                        MNISTNet, CIFAR10Net, CIFAR100Net, TinyImageNetResNet,
                        ImageNetResNet, TimmModel, BinaryRestrictedModel)


def _load_model(ckpt_path: str, dataset: str | None, device) -> tuple[torch.nn.Module, dict]:
    """Load a train_hinge.py checkpoint and return (model.eval(), saved_args).

    `dataset` may be None -> taken from the checkpoint's args.  The returned model exposes
    `.phi(x)`.  The second element (saved args) is returned for callers that want
    feature_dim / arch / dataset; existing callers ignore it via `model, _ = _load_model(...)`."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # tolerate a bare state_dict as well as the training wrapper dict
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
        args = ckpt.get("args", {}) or {}
    else:
        state = ckpt
        args = {}

    ds = _canon(dataset or args.get("dataset"))
    if not ds:
        raise ValueError("eval_ckpt._load_model: dataset not given and not stored in the "
                         "checkpoint's args; pass dataset explicitly.")
    # A checkpoint trained with train_hinge.py --pretrained or --scratch_timm is a TimmModel
    # (a timm backbone, feature_dim = backbone width, e.g. 512 for resnet18), NOT the dataset's
    # hand-rolled net (MNISTNet is 128-d).  Rebuild the SAME branch train_hinge used, or the
    # classifier head shape will mismatch on load.
    if args.get("scratch_timm") or args.get("pretrained") or args.get("pretrained_timm"):
        model = TimmModel(arch=args.get("arch") or "resnet18",
                          num_classes=num_classes_for(ds),
                          pretrained=False,           # weights come from the state_dict below
                          feature_dim=None)
    else:
        model = build_model(ds,
                            num_classes=num_classes_for(ds),
                            feature_dim=args.get("feature_dim"),  # None -> architecture default
                            pretrained=False,
                            arch=args.get("arch", "resnet18"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[eval_ckpt] load_state_dict: {len(missing)} missing / {len(unexpected)} "
              f"unexpected keys (ok if only the classifier head differs).")
    model.to(device).eval()
    ba = args.get("best_acc")
    tail = f"  best_acc={ba:.4f}" if isinstance(ba, (int, float)) else ""
    print(f"[eval_ckpt] loaded {ckpt_path}  dataset={ds}  feature_dim={model.feature_dim}{tail}")
    return model, args


# convenience alias
load_model = _load_model
