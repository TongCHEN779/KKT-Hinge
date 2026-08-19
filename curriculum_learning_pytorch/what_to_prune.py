import os
import numpy as np
import torch
from argparse import Namespace
import pickle
import matplotlib.pyplot as plt

import main_train_networks
from main_train_networks import run_expriment


# -----------------------------------------------------------------------------
# 1. Plotting Function (Chunk Ablation)
# -----------------------------------------------------------------------------
def plot_chunk_ablation_results(dataset_name, save_dir="."):
    """
    Plots test accuracy comparison curves for the 4 pruning strategies.
    All runs use standard/vanilla training, aligned by absolute batches trained.
    """
    history_files = {
        f"{dataset_name}_chunk_ablation_full_50k_history": {
            "label": "Full Dataset (50k) - No Pruning", "color": "blue", "linestyle": "--"
        },
        f"{dataset_name}_chunk_ablation_prune_top10_45k_history": {
            "label": "Pruned Top 10% (45k)", "color": "crimson", "linestyle": "-"
        },
        f"{dataset_name}_chunk_ablation_prune_mid10_45k_history": {
            "label": "Pruned Middle 10% (45k)", "color": "darkorange", "linestyle": "-"
        },
        f"{dataset_name}_chunk_ablation_prune_bot10_45k_history": {
            "label": "Pruned Bottom 10% (45k)", "color": "forestgreen", "linestyle": "-"
        },
    }

    plt.figure(figsize=(10, 6))
    plt.title(f"DSV Pruning Chunk Ablation ({dataset_name} - Vanilla Training)", fontsize=14)
    # 1. Updated X-axis label
    plt.xlabel("Total Batches Trained", fontsize=12)
    plt.ylabel("Test Accuracy (%)", fontsize=12)

    loaded_any = False

    for file_name, style in history_files.items():
        file_path = os.path.join(save_dir, file_name)

        if not os.path.exists(file_path):
            print(f"[Warning] Could not find {file_path}")
            continue

        try:
            with open(file_path, "rb") as f:
                history = pickle.load(f)

            acc_values = []
            if isinstance(history, dict):
                acc_values = history.get("test_acc", history.get("val_acc", history.get("acc", [])))
            elif isinstance(history, list) and len(history) > 0:
                if isinstance(history[0], dict):
                    all_accs = [
                        item.get("test_acc", item.get("val_acc", item.get("acc", [])))
                        for item in history if isinstance(item, dict)
                    ]
                    if all_accs:
                        acc_values = np.mean(all_accs, axis=0)
                else:
                    acc_values = history

            if len(acc_values) > 0:
                # 2. Dynamically set total batch limits based on dataset size
                if "50k" in file_name:
                    total_batches = 70000  # 140 epochs * 500 batches
                else:
                    total_batches = 63000  # 140 epochs * 450 batches
                
                # 3. Map the X-axis to absolute batches instead of epochs
                x_batches = np.linspace(0, total_batches, len(acc_values))
                
                plt.plot(x_batches, acc_values, label=style["label"], color=style["color"], 
                         linestyle=style["linestyle"], linewidth=2.5)
                loaded_any = True
                print(f"Successfully plotted: {file_name}")

        except Exception as e:
            print(f"Could not read {file_name}: {e}")

    if not loaded_any:
        print(f"[Error] Could not find or read any history files in {save_dir}.")
        plt.close()
        return

    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    
    output_plot = f"comparison_{dataset_name}_chunk_ablation.png"
    plt.savefig(output_plot, dpi=300)
    print(f"\n--> Success! Plot saved to: {os.path.abspath(output_plot)}")
    plt.show()


# -----------------------------------------------------------------------------
# 2. Chunk-Based DSV Coreset Index Generator
# -----------------------------------------------------------------------------
def get_dsv_chunk_indices(scores_file, labels, chunk_to_prune="top"):
    """
    Slices specific 10% chunks out of the dataset based on DSV scores.
    Options for chunk_to_prune: "top", "middle", "bottom", "none"
    """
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
        
        # Sort descending (highest DSV score to lowest)
        local_descending = np.argsort(class_scores)[::-1]
        sorted_class_idx = class_idx[local_descending]
        
        total_class_items = len(sorted_class_idx)  # Typically 5000
        ten_percent = int(total_class_items * 0.10) # Typically 500
        
        if chunk_to_prune == "top":
            # Drop 0 to 500, keep 500 to end
            selected = sorted_class_idx[ten_percent:]
            
        elif chunk_to_prune == "bottom":
            # Keep 0 to 4500, drop 4500 to end
            selected = sorted_class_idx[:-ten_percent]
            
        elif chunk_to_prune == "middle":
            # Drop the exact middle 10% (45% to 55%)
            mid_start = int(total_class_items * 0.45)
            mid_end = int(total_class_items * 0.55)
            selected = np.concatenate([
                sorted_class_idx[:mid_start], 
                sorted_class_idx[mid_end:]
            ])
            
        elif chunk_to_prune == "none":
            # Keep everything
            selected = sorted_class_idx
            
        else:
            raise ValueError("chunk_to_prune must be 'top', 'middle', 'bottom', or 'none'")
            
        coreset_indices.extend(selected)
        
    print(f"Pruned '{chunk_to_prune}' 10%: Selected {len(coreset_indices)} total samples.")
    return np.array(coreset_indices)


# -----------------------------------------------------------------------------
# 3. Dataset & Order Interceptors (Monkey-Patching)
# -----------------------------------------------------------------------------
def safe_balance_order(order, dataset):
    num_classes = dataset.n_classes
    class_orders = []
    for cls in range(num_classes):
        class_orders.append([i for i in range(len(order)) if dataset.y_train[order[i]] == cls])
    
    new_order = []
    max_items = max(len(c) for c in class_orders) if class_orders else 0
    
    for group_idx in range(max_items):
        group = []
        for cls in range(num_classes):
            if group_idx < len(class_orders[cls]):
                group.append(class_orders[cls][group_idx])
        
        group = sorted(group)
        for idx in group:
            new_order.append(order[idx])
            
    return new_order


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

    def patched_load_order(order_name, dataset):
        main_train_networks.load_dataset = original_load_dataset
        main_train_networks.load_order = original_load_order
        
        orig_ds = original_load_dataset(dataset.name)
        orig_order = original_load_order(order_name, orig_ds)
        
        main_train_networks.load_dataset = patched_load_dataset
        main_train_networks.load_order = patched_load_order
        
        valid_indices_set = set(coreset_indices)
        old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(coreset_indices)}
        
        new_order = [old_to_new[idx] for idx in orig_order if idx in valid_indices_set]
        return np.array(new_order)

    main_train_networks.load_dataset = patched_load_dataset
    main_train_networks.load_order = patched_load_order
    main_train_networks.balance_order = safe_balance_order

    return original_load_dataset, original_load_order, original_balance_order


def restore_patch(orig_load_ds, orig_load_order, orig_balance):
    main_train_networks.load_dataset = orig_load_ds
    main_train_networks.load_order = orig_load_order
    main_train_networks.balance_order = orig_balance


# -----------------------------------------------------------------------------
# 4. Experiment Wrapper (Forced Vanilla)
# -----------------------------------------------------------------------------
def run_chunk_experiment(dataset_name, repeats, coreset_indices, output_path="", optimizer="adamw"):
    total_samples = len(coreset_indices)
    
    batch_sz = min(100, max(10, total_samples // 10)) 
    eval_freq = min(50, max(5, total_samples // 10))
    start_pct = batch_sz / total_samples
    
    lr = 0.0003 if optimizer in ["adam", "adamw"] else 0.12
    min_lr = 1e-5 if optimizer in ["adam", "adamw"] else 1e-3

    args = Namespace(
        dataset=dataset_name,
        model='stVGG',
        output_path=output_path,
        verbose=True,
        optimizer=optimizer,
        curriculum="vanilla",       # FORCE VANILLA ONLY
        batch_size=batch_sz,
        num_epochs=140,
        learning_rate=lr,
        lr_decay_rate=1.1,
        minimal_lr=min_lr,
        lr_batch_size=700,
        batch_increase=100,         # Irrelevant for vanilla, kept for formatting
        increase_amount=1.9,
        starting_percent=start_pct,
        order="inception",
        test_each=eval_freq,
        repeats=repeats,
        balance=True
    )
    orig_ds, orig_ord, orig_bal = apply_coreset_patch(coreset_indices)
    try:
        run_expriment(args)
    finally:
        restore_patch(orig_ds, orig_ord, orig_bal)


# -----------------------------------------------------------------------------
# 5. Main Execution Block
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    dataset = "cifar10"
    # scores_file = "result_cifar10.pt"
    # num_repeats = 1
    # opt = "adam"  
    
    # print("Loading initial dataset to extract labels...")
    # orig_ds = main_train_networks.load_dataset(dataset)
    # labels = np.array(orig_ds.y_train if hasattr(orig_ds, 'y_train') else orig_ds.targets)
    
    # # 1. Generate Indices for all 4 combinations
    # indices_full = get_dsv_chunk_indices(scores_file, labels, chunk_to_prune="none")
    # indices_prune_top = get_dsv_chunk_indices(scores_file, labels, chunk_to_prune="top")
    # indices_prune_mid = get_dsv_chunk_indices(scores_file, labels, chunk_to_prune="middle")
    # indices_prune_bot = get_dsv_chunk_indices(scores_file, labels, chunk_to_prune="bottom")
    
    # # 2. Run Experiments
    # print(f"\n=== RUN 1/4: Full Dataset (50000) ===")
    # run_chunk_experiment(dataset, num_repeats, indices_full, output_path=f"{dataset}_chunk_ablation_full_50k", optimizer=opt)

    # print(f"\n=== RUN 2/4: Pruned Top 10% (45000) ===")
    # run_chunk_experiment(dataset, num_repeats, indices_prune_top, output_path=f"{dataset}_chunk_ablation_prune_top10_45k", optimizer=opt)
    
    # print(f"\n=== RUN 3/4: Pruned Middle 10% (45000) ===")
    # run_chunk_experiment(dataset, num_repeats, indices_prune_mid, output_path=f"{dataset}_chunk_ablation_prune_mid10_45k", optimizer=opt)

    # print(f"\n=== RUN 4/4: Pruned Bottom 10% (45000) ===")
    # run_chunk_experiment(dataset, num_repeats, indices_prune_bot, output_path=f"{dataset}_chunk_ablation_prune_bot10_45k", optimizer=opt)

    # 3. Plot Results
    print("\n=== Generating Ablation Comparison Plot ===")
    plot_chunk_ablation_results(dataset)