"""
compare_defenses.py
===================
Train all six adversarial-training baselines back-to-back with matched
hyperparameters, evaluate each with eval_ckpt.py (clean / PGD-20 /
AutoAttack), and print a single comparison table.

The six baselines:
  1. standard CE (no defense; clean-acc upper bound, robust-acc lower bound)
  2. PGD-AT       (Madry et al. 2018, canonical baseline)
  3. TRADES       (Zhang et al. 2019, β=6 default)
  4. MART         (Wang et al. 2020, β=5 default)
  5. Fast AT      (Wong et al. 2020, single-step FGSM with random init)
  6. Margin reg   (this paper, hinge_l1 mode, warmup)

For each baseline the script:
  * spawns `train_hinge.py` with the appropriate --defense / --margin_reg
    flags, --epochs / --lr / --wd held constant across runs.
  * times the training (wall-clock).
  * spawns `eval_ckpt.py` against the resulting checkpoint with
    --robust --autoattack flags.
  * parses the printed accuracies and the wall-clock time.

Outputs: a CSV file and a stdout-printed Markdown-ish table.

Usage
-----
    python compare_defenses.py --dataset cifar10 --epochs 40 \\
        --out_dir results/defense_compare/cifar10/

If you've already trained one or more of the baselines and don't want
to retrain them, pass --skip_train; the script will only evaluate
existing checkpoints in `--out_dir`.
"""

from __future__ import annotations
import argparse
import csv
import os
import re
import subprocess
import sys
import time
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Per-baseline configuration
# ─────────────────────────────────────────────────────────────────────────────

# Each entry: (name, train_flags_str).  The training-time defense and
# any defense-specific hyperparameters; all other flags (epochs, lr, wd,
# adv_eps/alpha/steps) are passed identically to every baseline at the
# bottom of `_train_one`.
BASELINES = [
    ("standard",  "--defense none"),
    ("pgd_at",    "--defense pgd_at"),
    ("trades",    "--defense trades --defense_beta 6.0"),
    ("mart",      "--defense mart   --defense_beta 5.0"),
    ("fast_at",   "--defense fast_at"),
    ("margin_reg",
       "--margin_reg 1.0 --margin_reg_mode hinge_l1 --margin_reg_target 100.0 "
       "--margin_reg_warmup_epochs 5 --grad_clip 5.0"),
    # ── new (gradient-mask-resistant) margin variants ───────────────────
    ("margin_lip",
       "--margin_reg 1.0 --margin_reg_mode hinge_l1 --margin_reg_target 0.0314 "
       "--margin_reg_form lipschitz "
       "--margin_reg_warmup_epochs 5 --grad_clip 5.0"),
    ("margin_adv",
       "--margin_reg 1.0 --margin_reg_mode hinge_l1 --margin_reg_target 3.0 "
       "--margin_reg_form adversarial --margin_reg_adv_steps 5 "
       "--margin_reg_warmup_epochs 5 --grad_clip 5.0"),
    ("pgd_at_plus_margin",
       "--defense pgd_at "
       "--margin_reg 0.5 --margin_reg_mode hinge_l1 --margin_reg_target 3.0 "
       "--margin_reg_warmup_epochs 5 --grad_clip 5.0"),
    ("fast_at_plus_margin",
       "--defense fast_at "
       "--margin_reg 0.5 --margin_reg_mode hinge_l1 --margin_reg_target 3.0 "
       "--margin_reg_warmup_epochs 5 --grad_clip 5.0"),
    ("mart_plus_margin",
       "--defense mart --defense_beta 5.0 "
       "--margin_reg 0.5 --margin_reg_mode hinge_l1 --margin_reg_target 3.0 "
       "--margin_reg_warmup_epochs 5 --grad_clip 5.0"),
    ("trades_plus_margin",
       "--defense trades --defense_beta 6.0 "
       "--margin_reg 0.5 --margin_reg_mode hinge_l1 --margin_reg_target 3.0 "
       "--margin_reg_warmup_epochs 5 --grad_clip 5.0"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Subprocess helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run(cmd: list[str], log_path: str) -> tuple[int, str]:
    """Run a command; tee stdout/stderr to `log_path` AND to the parent
    process' stdout.  Return (returncode, log_contents)."""
    print(f"  $ {' '.join(cmd)}")
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
        log_buf = []
        for line in proc.stdout:
            print(f"    {line}", end="")
            logf.write(line)
            log_buf.append(line)
        proc.wait()
    return proc.returncode, "".join(log_buf)


def _train_one(name: str,
                defense_flags: str,
                args,
                ckpt_path: str,
                log_path:  str
                ) -> Optional[float]:
    """Train one baseline; return wall-clock seconds, or None on failure."""
    cmd = (
        [sys.executable, "train_hinge.py",
         "--dataset",     args.dataset,
         "--epochs",      str(args.epochs),
         "--batch_size",  str(args.batch_size),
         "--lr",          str(args.lr),
         "--wd",          str(args.wd),
         "--save",        ckpt_path,
         "--loss",        args.loss,
         "--adv_eps",     str(args.adv_eps),
         "--adv_alpha",   str(args.adv_alpha),
         "--adv_steps",   str(args.adv_steps),
        ]
        + defense_flags.split()
    )
    t0 = time.time()
    rc, _ = _run(cmd, log_path)
    elapsed = time.time() - t0
    if rc != 0:
        print(f"  [FAIL] {name} training returned exit code {rc}")
        return None
    return elapsed


def _eval_one(name: str,
               ckpt_path: str,
               args,
               log_path: str,
               csv_path: str) -> dict:
    """Evaluate a single checkpoint with eval_ckpt.py and return parsed
    accuracies."""
    cmd = [
        sys.executable, "eval_ckpt.py",
        "--dataset",     args.dataset,
        "--ckpt",        ckpt_path,
        "--robust_eps",  str(args.adv_eps),
        "--robust_steps", str(args.eval_pgd_steps),
        "--out",         csv_path,
    ]
    if args.robust:
        cmd.append("--robust")
    if args.autoattack:
        cmd.append("--autoattack")
        cmd += ["--aa_version", args.aa_version]
    rc, log = _run(cmd, log_path)
    if rc != 0:
        print(f"  [FAIL] {name} evaluation returned exit code {rc}")
        return {"clean": None, "pgd": None, "autoattack": None}

    # Parse the printed accuracies.  eval_ckpt.py prints lines like
    #   "  clean accuracy:           0.9028"
    #   "  PGD-20 (ε=0.0314): 0.0000"
    #   "  AutoAttack (standard):  0.0312"
    def _find(pattern):
        m = re.search(pattern, log)
        return float(m.group(1)) if m else None
    return {
        "clean":      _find(r"clean accuracy:\s*([0-9.]+)"),
        "pgd":        _find(r"PGD-\d+\s*\([^)]*\):\s*([0-9.]+)"),
        "autoattack": _find(r"AutoAttack\s*\([^)]*\):\s*([0-9.]+)"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Train+evaluate six adv-training baselines for "
                    "side-by-side comparison.")
    p.add_argument("--dataset",   default="cifar10", choices=["mnist", "cifar10"])
    p.add_argument("--epochs",    type=int,   default=40)
    p.add_argument("--batch_size", type=int,  default=256)
    p.add_argument("--lr",        type=float, default=1e-3)
    p.add_argument("--wd",        type=float, default=1e-4)
    p.add_argument("--loss",      default="ce",
                   choices=["hinge", "ce", "ce_ls", "focal"])
    p.add_argument("--adv_eps",   type=float, default=8.0 / 255)
    p.add_argument("--adv_alpha", type=float, default=2.0 / 255)
    p.add_argument("--adv_steps", type=int,   default=7)
    p.add_argument("--eval_pgd_steps", type=int, default=20)
    p.add_argument("--robust",     action="store_true", default=True,
                   help="Run PGD-K robust evaluation on each ckpt.")
    p.add_argument("--autoattack", action="store_true", default=True,
                   help="Run AutoAttack on each ckpt.")
    p.add_argument("--aa_version", default="std",
                   choices=["std", "rand", "plus"])
    p.add_argument("--out_dir",   required=True,
                   help="Output directory for checkpoints, logs, and CSV.")
    p.add_argument("--baselines", default="all",
                   help="Comma-separated subset of baselines to run; "
                        "default 'all' runs every entry in BASELINES.  "
                        "E.g. 'standard,trades,margin_reg'.")
    p.add_argument("--skip_train", action="store_true",
                   help="Skip training; only evaluate existing checkpoints.")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "ckpts")
    log_dir  = os.path.join(args.out_dir, "logs")
    csv_dir  = os.path.join(args.out_dir, "evals")
    for d in (ckpt_dir, log_dir, csv_dir):
        os.makedirs(d, exist_ok=True)

    # Filter baselines
    if args.baselines == "all":
        run_list = BASELINES
    else:
        wanted = set(args.baselines.split(","))
        run_list = [(n, f) for (n, f) in BASELINES if n in wanted]
        unknown = wanted - set(n for n, _ in BASELINES)
        if unknown:
            print(f"WARNING: unknown baseline names ignored: {unknown}")

    rows: list[dict] = []
    for name, defense_flags in run_list:
        ckpt_path  = os.path.join(ckpt_dir, f"{args.dataset}_{name}.pt")
        train_log  = os.path.join(log_dir,  f"{name}_train.log")
        eval_log   = os.path.join(log_dir,  f"{name}_eval.log")
        eval_csv   = os.path.join(csv_dir,  f"{name}_eval.csv")

        print(f"\n══════ {name} ══════")
        elapsed_s = None
        if not args.skip_train:
            elapsed_s = _train_one(name, defense_flags, args,
                                     ckpt_path, train_log)
            if elapsed_s is None:
                continue
            print(f"  train wall-clock: {elapsed_s:.1f} s "
                  f"({elapsed_s/60:.1f} min)")
        elif not os.path.exists(ckpt_path):
            print(f"  [skip] no ckpt at {ckpt_path}, skipping eval too.")
            continue

        accs = _eval_one(name, ckpt_path, args, eval_log, eval_csv)
        rows.append({
            "name":       name,
            "clean":      accs["clean"],
            "pgd":        accs["pgd"],
            "autoattack": accs["autoattack"],
            "train_s":    elapsed_s,
        })

    # ── Summary table ──────────────────────────────────────────────────────
    print("\n══════════════════════════════════════════════════════════")
    print(f"  COMPARISON  ({args.dataset}, ε={args.adv_eps:.4f}, "
          f"epochs={args.epochs})")
    print("══════════════════════════════════════════════════════════")
    header = f"  {'method':<14}  {'clean':>7}  {'PGD-20':>7}  {'AutoAttack':>10}  {'time':>10}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in rows:
        def _f(x): return f"{x:>7.4f}" if x is not None else "      —"
        def _f10(x): return f"{x:>10.4f}" if x is not None else "         —"
        def _t(x):
            if x is None: return "         —"
            return f"{x/60:>8.1f}m"
        print(f"  {r['name']:<14}  {_f(r['clean'])}  {_f(r['pgd'])}  "
              f"{_f10(r['autoattack'])}  {_t(r['train_s'])}")

    if rows:
        # Save combined CSV
        out_csv = os.path.join(args.out_dir, "comparison.csv")
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\n  → CSV: {out_csv}")


if __name__ == "__main__":
    main()
