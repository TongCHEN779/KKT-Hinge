import os
import argparse
import numpy as np
import torch
import pickle
import matplotlib.pyplot as plt

import main_train_networks
from main_train_networks import run_expriment

def get_balanced_dsv_coreset_indices(scores_file, labels, drop_top_ratio, total_budget):
    if scores_file.endswith('.pt'):
        data = torch.load(scores_file, map_location="cpu")
        scores = data['c'].numpy().squeeze() if 'c' in data else data.numpy().squeeze()
    else:
        scores = np.load(scores_file).squeeze()
        
    num_classes = len(np.unique(labels))
    budget_per_class = total_budget // num_classes
    
    coreset_indices = []
    for c in range(num_classes):
        class_idx = np.where(labels == c)[0]
        class_scores = scores[class_idx]
        local_descending = np.argsort(class_scores)[::-1]
        sorted_class_idx = class_idx[local_descending]
        start_idx = int(len(sorted_class_idx) * drop_top_ratio)
        coreset_indices.extend(sorted_class_idx[start_idx : start_idx + budget_per_class])
        
    return np.array(coreset_indices)

def get_balanced_random_coreset_indices(labels, total_budget):
    num_classes = len(np.unique(labels))
    budget_per_class = total_budget // num_classes
    coreset_indices = []
    for c in range(num_classes):
        class_idx = np.where(labels == c)[0]
        np.random.shuffle(class_idx)
        coreset_indices.extend(class_idx[:budget_per_class])
    return np.array(coreset_indices)

def get_dsv_chunk_indices(scores_file, labels, chunk_to_prune="top"):
    if scores_file.endswith('.pt'):
        data = torch.load(scores_file, map_location="cpu")
        scores = data['c'].numpy().squeeze() if 'c' in data else data.numpy().squeeze()
    else:
        scores = np.load(scores_file).squeeze()
        
    num_classes = len(np.unique(labels))
    coreset_indices = []
    for c in range(num_classes):
        class_idx = np.where(labels == c)[0]
        class_scores = scores[class_idx]
        local_descending = np.argsort(class_scores)[::-1]
        sorted_class_idx = class_idx[local_descending]
        total_class_items = len(sorted_class_idx)
        ten_percent = int(total_class_items * 0.10)
        
        if chunk_to_prune == "top":
            selected = sorted_class_idx[ten_percent:]
        elif chunk_to_prune == "bottom":
            selected = sorted_class_idx[:-ten_percent]
        elif chunk_to_prune == "middle":
            mid_start, mid_end = int(total_class_items * 0.45), int(total_class_items * 0.55)
            selected = np.concatenate([sorted_class_idx[:mid_start], sorted_class_idx[mid_end:]])
        coreset_indices.extend(selected)
    return np.array(coreset_indices)

def apply_coreset_patch(coreset_indices):
    original_load_dataset = main_train_networks.load_dataset
    original_load_order = main_train_networks.load_order
    original_balance_order = main_train_networks.balance_order

    def patched_load_dataset(dataset_name):
        ds = original_load_dataset(dataset_name)
        ds.x_train = ds.x_train[coreset_indices]
        ds.y_train = ds.y_train[coreset_indices]
        if hasattr(ds, 'y_train_labels'):
            ds.y_train_labels = ds.y_train_labels[coreset_indices]
        return ds

    def safe_balance_order(order, dataset):
        num_classes = dataset.n_classes
        class_orders = [[i for i in range(len(order)) if dataset.y_train[order[i]] == cls] for cls in range(num_classes)]
        new_order = []
        max_items = max(len(c) for c in class_orders) if class_orders else 0
        for group_idx in range(max_items):
            group = sorted([class_orders[cls][group_idx] for cls in range(num_classes) if group_idx < len(class_orders[cls])])
            new_order.extend([order[idx] for idx in group])
        return new_order

    def patched_load_order(order_name, dataset):
        main_train_networks.load_dataset = original_load_dataset
        main_train_networks.load_order = original_load_order
        orig_ds = original_load_dataset(dataset.name)
        orig_order = original_load_order(order_name, orig_ds)
        main_train_networks.load_dataset = patched_load_dataset
        main_train_networks.load_order = patched_load_order
        valid_indices = set(coreset_indices)
        old_to_new = {old: new for new, old in enumerate(coreset_indices)}
        return np.array([old_to_new[idx] for idx in orig_order if idx in valid_indices])

    main_train_networks.load_dataset = patched_load_dataset
    main_train_networks.load_order = patched_load_order
    main_train_networks.balance_order = safe_balance_order
    return original_load_dataset, original_load_order, original_balance_order

def restore_patch(orig_load_ds, orig_load_order, orig_balance):
    main_train_networks.load_dataset = orig_load_ds
    main_train_networks.load_order = orig_load_order
    main_train_networks.balance_order = orig_balance

def run_experiment_wrapper(args, coreset_indices, output_path, curriculum_mode):
    # write per-run history under DSV/curri_history
    output_path = os.path.join(args.history_dir, output_path)
    total_samples = len(coreset_indices)
    batch_sz = min(args.batch_size, max(10, total_samples // 10)) 
    eval_freq = min(args.test_each, max(5, total_samples // 10))
    pool_expand_freq = min(100, max(10, total_samples // 5))
    
    ns_args = argparse.Namespace(
        dataset=args.dataset, model=args.model, output_path=output_path, verbose=True,
        optimizer=args.optimizer, curriculum=curriculum_mode, batch_size=batch_sz,
        num_epochs=args.epochs, learning_rate=0.0003 if args.optimizer == "adam" else 0.12,
        lr_decay_rate=1.1, minimal_lr=1e-5 if args.optimizer == "adam" else 1e-3,
        lr_batch_size=700, batch_increase=pool_expand_freq, increase_amount=1.9,
        starting_percent=batch_sz/total_samples, order="inception", test_each=eval_freq,
        repeats=args.repeats, balance=True
    )
    
    orig_ds, orig_ord, orig_bal = apply_coreset_patch(coreset_indices)
    try:
        run_expriment(ns_args)
    finally:
        restore_patch(orig_ds, orig_ord, orig_bal)

ZOOM_LO, ZOOM_HI = 300, 600   # eval-step window plotted (zoomed view of the converged region)


def plot_results(dataset_name, history_files, title, out_filename):
    plt.figure(figsize=(12, 7))
    plt.title(title, fontsize=14)
    plt.xlabel("Total Batches Trained", fontsize=12)
    plt.ylabel("Test Accuracy (%)", fontsize=12)

    for file_name, style in history_files.items():
        if not os.path.exists(file_name):
            continue
        with open(file_name, "rb") as f:
            history = pickle.load(f)
        
        # Read exact batch numbers saved dynamically during training loop
        x_batches = history.get("batch_num", [])
        acc_values = history.get("val_acc", []) if isinstance(history, dict) else np.mean([i.get("val_acc", []) for i in history], axis=0)

        if len(acc_values) > 0:
            if len(x_batches) == 0:
                x_batches = np.linspace(0, max(len(acc_values)*50, 1), len(acc_values))
            # zoom to eval-steps [300:600] for a clearer view of the converged region
            x_batches = np.asarray(x_batches)[ZOOM_LO:ZOOM_HI]
            acc_values = np.asarray(acc_values)[ZOOM_LO:ZOOM_HI]
            plt.plot(x_batches, acc_values, label=style["label"], color=style["color"], linestyle=style["linestyle"], linewidth=2.5)

    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_filename, dpi=300)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["6way", "chunk"])
    parser.add_argument("--dataset", default="cifar10")
    parser.add_argument("--model", default="stVGG")
    # ── external shared folders (all default OUTSIDE App2, at the DSV root) ──
    _here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--data_root", default=os.path.join(_here, "..", "data"),
                        help="dataset root (shared DSV/data); downloaded once, reused by all apps")
    parser.add_argument("--score", default="exact", choices=["exact", "proxy"],
                        help="which DSV score root under ../results to use (results/<score>/<dataset>)")
    parser.add_argument("--scores_dir", default=None,
                        help="override the score folder (default: ../results/<--score>)")
    parser.add_argument("--scores_file", default=None,
                        help="explicit DSV score file (.pt or .npy); if omitted, auto-resolved "
                             "for --dataset under --scores_dir")
    parser.add_argument("--history_dir", default=None,
                        help="per-run history files (default: ../curri_history/<--score>)")
    parser.add_argument("--plots_dir", default=None,
                        help="comparison plots (default: ../curri_plots/<--score>)")
    parser.add_argument("--net", default="dsv", choices=["dsv", "stvgg"],
                        help="model architecture: dsv = shared App1 net (CIFAR10Net/MNISTNet); "
                             "stvgg = the original Cifar100Net (small VGG)")
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--prune_ratio", type=float, default=0.10, help="Fraction of data to drop for coresets (e.g., 0.10 for 10%)")
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--test_each", type=int, default=50)
    parser.add_argument("--optimizer", default="adam", choices=["adam", "sgd"])
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()

    # Resolve the score root (results/exact or results/proxy) and point the engine at it.
    if args.scores_dir is None:
        args.scores_dir = os.path.join(_here, "..", "results", args.score)
    # history / plots go to <base>/<score>/<net>  (e.g. curri_plots/exact/stVGG)
    net_tag = {"stvgg": "stVGG", "dsv": "dsv_model"}.get(args.net, args.net)
    if args.history_dir is None:
        args.history_dir = os.path.join(_here, "..", "curri_history", args.score, net_tag)
    if args.plots_dir is None:
        args.plots_dir = os.path.join(_here, "..", "curri_plots", args.score, net_tag)
    main_train_networks.DATA_ROOT  = os.path.abspath(args.data_root)
    main_train_networks.SCORES_DIR = os.path.abspath(args.scores_dir)
    main_train_networks.NET_KIND   = args.net                    # dsv | stvgg
    os.makedirs(args.history_dir, exist_ok=True)
    os.makedirs(args.plots_dir, exist_ok=True)
    scores_file = args.scores_file or main_train_networks.resolve_scores_path(
        args.dataset, args.scores_dir)
    print(f"[paths] data_root={main_train_networks.DATA_ROOT}")
    print(f"[paths] score={args.score}  scores_file={scores_file}")
    print(f"[paths] history_dir={os.path.abspath(args.history_dir)}  "
          f"plots_dir={os.path.abspath(args.plots_dir)}  net={args.net}")

    orig_ds = main_train_networks.load_dataset(args.dataset)
    labels = np.array(orig_ds.y_train if hasattr(orig_ds, 'y_train') else orig_ds.targets)
    total_samples = len(labels)
    target_budget = int(total_samples * (1.0 - args.prune_ratio))
    
    if args.experiment == "6way":
        dsv_idx = get_balanced_dsv_coreset_indices(scores_file, labels, args.prune_ratio, target_budget)
        rnd_idx = get_balanced_random_coreset_indices(labels, target_budget)
        full_idx = np.arange(total_samples)

        configs = [
            ("Full", full_idx, f"{args.dataset}_full_standard", "vanilla"),
            ("Full", full_idx, f"{args.dataset}_full_curriculum", "curriculum"),
            ("Random", rnd_idx, f"{args.dataset}_random_standard", "vanilla"),
            ("Random", rnd_idx, f"{args.dataset}_random_curriculum", "curriculum"),
            ("DSV", dsv_idx, f"{args.dataset}_dsv_standard", "vanilla"),
            ("DSV", dsv_idx, f"{args.dataset}_dsv_curriculum", "curriculum"),
        ]

        for name, idxs, path, mode in configs:
            run_experiment_wrapper(args, idxs, path, mode)

        od = args.history_dir
        h_map = {
            os.path.join(od, f"{args.dataset}_full_standard_history"): {"label": "Full - Standard", "color": "blue", "linestyle": "--"},
            os.path.join(od, f"{args.dataset}_full_curriculum_history"): {"label": "Full - Curriculum", "color": "blue", "linestyle": "-"},
            os.path.join(od, f"{args.dataset}_random_standard_history"): {"label": "Random - Standard", "color": "gray", "linestyle": "--"},
            os.path.join(od, f"{args.dataset}_random_curriculum_history"): {"label": "Random - Curriculum", "color": "gray", "linestyle": "-"},
            os.path.join(od, f"{args.dataset}_dsv_standard_history"): {"label": "DSV - Standard", "color": "crimson", "linestyle": "--"},
            os.path.join(od, f"{args.dataset}_dsv_curriculum_history"): {"label": "DSV - Curriculum", "color": "crimson", "linestyle": "-"},
        }
        plot_results(args.dataset, h_map, f"Pruning vs Curriculum ({args.dataset})",
                     os.path.join(args.plots_dir, f"comparison_{args.dataset}_6way.png"))

    elif args.experiment == "chunk":
        full_idx = np.arange(total_samples)
        top_idx = get_dsv_chunk_indices(scores_file, labels, "top")
        mid_idx = get_dsv_chunk_indices(scores_file, labels, "middle")
        bot_idx = get_dsv_chunk_indices(scores_file, labels, "bottom")

        configs = [
            ("Full Dataset", full_idx, f"{args.dataset}_chunk_full"),
            ("Top 10%", top_idx, f"{args.dataset}_chunk_top"),
            ("Mid 10%", mid_idx, f"{args.dataset}_chunk_mid"),
            ("Bot 10%", bot_idx, f"{args.dataset}_chunk_bot"),
        ]

        for name, idxs, path in configs:
            run_experiment_wrapper(args, idxs, path, "vanilla")

        od = args.history_dir
        h_map = {
            os.path.join(od, f"{args.dataset}_chunk_full_history"): {"label": "Full Dataset", "color": "blue", "linestyle": "--"},
            os.path.join(od, f"{args.dataset}_chunk_top_history"): {"label": "Pruned Top 10%", "color": "crimson", "linestyle": "-"},
            os.path.join(od, f"{args.dataset}_chunk_mid_history"): {"label": "Pruned Mid 10%", "color": "darkorange", "linestyle": "-"},
            os.path.join(od, f"{args.dataset}_chunk_bot_history"): {"label": "Pruned Bot 10%", "color": "forestgreen", "linestyle": "-"},
        }
        plot_results(args.dataset, h_map, f"DSV Chunk Ablation ({args.dataset})",
                     os.path.join(args.plots_dir, f"comparison_{args.dataset}_chunk.png"))