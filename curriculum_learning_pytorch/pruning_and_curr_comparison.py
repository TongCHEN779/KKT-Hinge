import os
import numpy as np
import torch
from argparse import Namespace
import pickle
import matplotlib.pyplot as plt

import main_train_networks
from main_train_networks import run_expriment


# -----------------------------------------------------------------------------
# 1. Plotting Function (Updated for 6-Way Comparison)
# -----------------------------------------------------------------------------
def plot_coreset_results(dataset_name, save_dir="."):
    """
    Plots test accuracy comparison curves for the 6 experiments:
    (Full / Random / DSV) x (Standard / Curriculum)
    Aligned by absolute batches trained.
    """
    history_files = {
        # Full Dataset (Vanilla Data)
        f"{dataset_name}_full_standard_50k_history": {
            "label": "Full (50k) - Standard", "color": "blue", "linestyle": "--"
        },
        f"{dataset_name}_full_curriculum_50k_history": {
            "label": "Full (50k) - Curriculum", "color": "blue", "linestyle": "-"
        },
        # Random Pruning
        f"{dataset_name}_random_standard_45k_history": {
            "label": "Random (45k) - Standard", "color": "gray", "linestyle": "--"
        },
        f"{dataset_name}_random_curriculum_45k_history": {
            "label": "Random (45k) - Curriculum", "color": "gray", "linestyle": "-"
        },
        # DSV Pruning
        f"{dataset_name}_dsv_standard_45k_history": {
            "label": "DSV (45k) - Standard", "color": "crimson", "linestyle": "--"
        },
        f"{dataset_name}_dsv_curriculum_45k_history": {
            "label": "DSV (45k) - Curriculum", "color": "crimson", "linestyle": "-"
        },
    }

    plt.figure(figsize=(12, 7))
    plt.title(f"Pruning & Curriculum Learning Comparison ({dataset_name})", fontsize=14)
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
    
    output_plot = f"comparison_{dataset_name}_6way_dsv.png"
    plt.savefig(output_plot, dpi=300)
    print(f"\n--> Success! Plot saved to: {os.path.abspath(output_plot)}")
    plt.show()


# -----------------------------------------------------------------------------
# 2. Class-Balanced Coreset Index Generators
# -----------------------------------------------------------------------------
def get_balanced_dsv_coreset_indices(scores_file, labels, drop_top_ratio=0.10, total_budget=45000):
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
        end_idx = start_idx + budget_per_class
        
        selected = sorted_class_idx[start_idx:end_idx]
        coreset_indices.extend(selected)
        
    print(f"Balanced DSV Coreset: Selected {len(coreset_indices)} samples ({budget_per_class} per class).")
    return np.array(coreset_indices)


def get_balanced_random_coreset_indices(labels, total_budget=45000):
    num_classes = len(np.unique(labels))
    budget_per_class = total_budget // num_classes
    
    coreset_indices = []
    for c in range(num_classes):
        class_idx = np.where(labels == c)[0]
        np.random.shuffle(class_idx)
        selected = class_idx[:budget_per_class]
        coreset_indices.extend(selected)
        
    print(f"Balanced Random Coreset: Selected {len(coreset_indices)} samples ({budget_per_class} per class).")
    return np.array(coreset_indices)


def get_full_dataset_indices(total_samples=50000):
    """Returns the full unbroken index array for the 50k baseline."""
    print(f"Full Dataset: Selected all {total_samples} samples.")
    return np.arange(total_samples)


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
# 4. Experiment Wrappers
# -----------------------------------------------------------------------------
def run_experiment_wrapper(dataset_name, repeats, coreset_indices, output_path="", optimizer="adamw", curriculum_mode="curriculum"):
    total_samples = len(coreset_indices)
    
    batch_sz = min(100, max(10, total_samples // 10)) 
    eval_freq = min(50, max(5, total_samples // 10))
    pool_expand_freq = min(100, max(10, total_samples // 5))
    start_pct = batch_sz / total_samples
    
    lr = 0.0003 if optimizer in ["adam", "adamw"] else 0.12
    min_lr = 1e-5 if optimizer in ["adam", "adamw"] else 1e-3

    args = Namespace(
        dataset=dataset_name,
        model='stVGG',
        output_path=output_path,
        verbose=True,
        optimizer=optimizer,
        curriculum=curriculum_mode, # Dynamic assignment for Standard vs Curriculum
        batch_size=batch_sz,
        num_epochs=140,
        learning_rate=lr,
        lr_decay_rate=1.1,
        minimal_lr=min_lr,
        lr_batch_size=700,
        batch_increase=pool_expand_freq,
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
    scores_file = "result_cifar10.pt"
    num_repeats = 1
    coreset_budget = 45000
    opt = "adam"  
    
    # print("Loading initial dataset to extract labels...")
    # orig_ds = main_train_networks.load_dataset(dataset)
    # labels = np.array(orig_ds.y_train if hasattr(orig_ds, 'y_train') else orig_ds.targets)
    
    # # Generate the 3 index sets
    # dsv_indices = get_balanced_dsv_coreset_indices(scores_file, labels, drop_top_ratio=0.10, total_budget=coreset_budget)
    # random_indices = get_balanced_random_coreset_indices(labels, total_budget=coreset_budget)
    # full_indices = get_full_dataset_indices(total_samples=50000)
    
    # # --- RUN GROUP 1: FULL DATASET (VANILLA) ---
    # print(f"\n=== RUN 1/6: Full Dataset (50000) - Standard Training ===")
    # run_experiment_wrapper(dataset, num_repeats, full_indices, output_path=f"{dataset}_full_standard_50k", optimizer=opt, curriculum_mode="vanilla")

    # print(f"\n=== RUN 2/6: Full Dataset (50000) - Curriculum Learning ===")
    # run_experiment_wrapper(dataset, num_repeats, full_indices, output_path=f"{dataset}_full_curriculum_50k", optimizer=opt, curriculum_mode="curriculum")

    # # --- RUN GROUP 2: RANDOM PRUNING ---
    # print(f"\n=== RUN 3/6: Random Coreset ({coreset_budget}) - Standard Training ===")
    # run_experiment_wrapper(dataset, num_repeats, random_indices, output_path=f"{dataset}_random_standard_45k", optimizer=opt, curriculum_mode="vanilla")

    # print(f"\n=== RUN 4/6: Random Coreset ({coreset_budget}) - Curriculum Learning ===")
    # run_experiment_wrapper(dataset, num_repeats, random_indices, output_path=f"{dataset}_random_curriculum_45k", optimizer=opt, curriculum_mode="curriculum")

    # # --- RUN GROUP 3: DSV PRUNING ---
    # print(f"\n=== RUN 5/6: DSV Coreset ({coreset_budget}) - Standard Training ===")
    # run_experiment_wrapper(dataset, num_repeats, dsv_indices, output_path=f"{dataset}_dsv_standard_45k", optimizer=opt, curriculum_mode="vanilla")

    # print(f"\n=== RUN 6/6: DSV Coreset ({coreset_budget}) - Curriculum Learning ===")
    # run_experiment_wrapper(dataset, num_repeats, dsv_indices, output_path=f"{dataset}_dsv_curriculum_45k", optimizer=opt, curriculum_mode="curriculum")

    # --- PLOT RESULTS ---
    print("\n=== Generating 6-Way Comparison Plot ===")
    plot_coreset_results(dataset)