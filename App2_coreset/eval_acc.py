"""
Report test accuracy for one or more trained checkpoints.

Two modes:
  --stored   : just print the best_acc saved in each checkpoint (no GPU, instant).
  (default)  : re-evaluate on the dataset's TEST split, using the SAME preprocessing the
               checkpoint was trained with (timm 224px+ImageNet-norm for _res/_finetune, the
               dataset-native transform for _ce).  Also prints the stored best_acc for comparison.

The dataset is taken from each checkpoint's saved args, so you can mix datasets in one call.

RUN (from the DSV root)
  # every checkpoint, stored accuracy only (fast):
  python App2_coreset/eval_acc.py checkpoints/*.pt --stored

  # re-evaluate specific checkpoints on their test sets:
  python App2_coreset/eval_acc.py checkpoints/cifar100_ce.pt checkpoints/cifar100_res.pt \
                                  checkpoints/cifar100_finetune.pt

  # re-evaluate everything:
  python App2_coreset/eval_acc.py checkpoints/*.pt
"""
from __future__ import annotations
import argparse, glob, os
import torch
from torch.utils.data import DataLoader

import sys; sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from eval_ckpt import _load_model, _canon
from data_utils import load_dataset, load_dataset_timm   # shared DSV/data_utils.py (root, on sys.path above)


@torch.no_grad()
def test_accuracy(model, dataset, data_root, args, device, batch_size, workers):
    """Test-set accuracy with the checkpoint's own preprocessing."""
    is_timm = bool(args.get("scratch_timm") or args.get("pretrained") or args.get("pretrained_timm"))
    if is_timm:
        ds = load_dataset_timm(dataset, data_root, train=False, image_size=args.get("image_size", 224))
    else:
        ds = load_dataset(dataset, data_root, train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    correct = total = 0
    for xb, yb in loader:
        pred = model(xb.to(device)).argmax(1).cpu()
        correct += (pred == yb).sum().item()
        total += yb.numel()
    return correct / max(total, 1), total


def _stored_acc(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        return ckpt.get("best_acc"), (ckpt.get("args", {}) or {})
    return None, {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+", help="checkpoint path(s) or glob(s), e.g. checkpoints/*.pt")
    p.add_argument("--stored", action="store_true",
                   help="only print the best_acc stored in each checkpoint (no evaluation)")
    p.add_argument("--data-root", dest="data_root", default="./data")
    p.add_argument("--batch-size", dest="batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    # expand globs / de-dup, keep order
    paths = []
    for pat in a.ckpts:
        hits = sorted(glob.glob(pat)) or [pat]
        for h in hits:
            if h not in paths:
                paths.append(h)

    dev = torch.device(a.device if a.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    hdr = f"{'checkpoint':32s} {'dataset':13s} {'stored':>8s}"
    if not a.stored:
        hdr += f" {'test_acc':>9s} {'n':>7s}"
    print(hdr); print("-" * len(hdr))

    for path in paths:
        if not os.path.exists(path):
            print(f"{os.path.basename(path):32s} MISSING"); continue
        stored, args = _stored_acc(path)
        dataset = _canon(args.get("dataset"))
        stored_s = f"{stored:.4f}" if isinstance(stored, (int, float)) else "  --  "
        if a.stored:
            print(f"{os.path.basename(path):32s} {str(dataset):13s} {stored_s:>8s}")
            continue
        try:
            model, margs = _load_model(path, dataset, dev)
            acc, n = test_accuracy(model, dataset, a.data_root, margs, dev, a.batch_size, a.workers)
            print(f"{os.path.basename(path):32s} {str(dataset):13s} {stored_s:>8s} {acc:>9.4f} {n:>7d}")
        except Exception as e:
            print(f"{os.path.basename(path):32s} {str(dataset):13s} {stored_s:>8s}  ERROR {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
