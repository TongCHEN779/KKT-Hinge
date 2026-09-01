import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
from sklearn.datasets import make_blobs
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 1. Output Directory Configuration
output_dir = "five_blobs_results"
os.makedirs(output_dir, exist_ok=True)

# 2. Grid Parameters
prune_ratios = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,0.85, 0.90]
noise_ratios = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
epochs = 150
n_runs = 4

# Blob spatial centers mapping to 5 distinct classes
blob_centers = [[-4.0, -4.0], [4.0, 4.0], [-4.0, 4.0], [4.0, -4.0], [0.0, 0.0]]

# 3. Environment Setup (Mapped to cluster_std)
noise_clean = 1.0 
noise_entangled = 2.0 

# 4. Plot Dataset Distributions
X_test_viz, y_test_viz = make_blobs(n_samples=1000, centers=blob_centers, cluster_std=noise_clean, random_state=43)
X_train_viz, y_train_viz = make_blobs(n_samples=1000, centers=blob_centers, cluster_std=noise_entangled, random_state=42)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
colors = ['#4A90E2', '#D0021B', '#F5A623', '#7ED321', '#9013FE']

for c_idx in range(5):
    axes[0].scatter(X_train_viz[y_train_viz == c_idx, 0], X_train_viz[y_train_viz == c_idx, 1], 
                    color=colors[c_idx], edgecolor='k', label=f'Class {c_idx}', s=40)
    axes[1].scatter(X_test_viz[y_test_viz == c_idx, 0], X_test_viz[y_test_viz == c_idx, 1], 
                    color=colors[c_idx], edgecolor='k', label=f'Class {c_idx}', s=40)

axes[0].set_title(f"Train 5-Class Blobs (Spatial Noise = {noise_entangled:.1f})", fontsize=14, fontweight='bold')
axes[0].legend()
axes[1].set_title(f"Clean Test 5-Class Blobs (Spatial Noise = {noise_clean:.1f})", fontsize=14, fontweight='bold')
axes[1].legend()

plt.tight_layout()
plt.savefig(f'{output_dir}/dataset_distributions.png', dpi=300)
plt.close()
print(f"Saved {output_dir}/dataset_distributions.png")

# 5. Grid Search Execution across Multiple Runs
all_results = []

for run in range(n_runs):
    print(f"Starting Run {run + 1}/{n_runs}...")
    
    seed_test = 43 + run
    seed_train = 42 + run
    
    X_test_clean, y_test_clean = make_blobs(n_samples=1000, centers=blob_centers, cluster_std=noise_clean, random_state=seed_test)
    X_train_base, y_train_base = make_blobs(n_samples=1000, centers=blob_centers, cluster_std=noise_entangled, random_state=seed_train)
    n_train = len(X_train_base)
    
    for n_ratio in noise_ratios:
        y_train_noisy = y_train_base.copy()
        
        # Mutliclass Label Noise: Shift the current label by a random offset (1 to 4) modulo 5 to guarantee a wrong class
        if n_ratio > 0:
            np.random.seed(seed_train * 10) 
            flip_idx = np.random.choice(n_train, int(n_train * n_ratio), replace=False)
            offsets = np.random.randint(1, 5, size=len(flip_idx))
            y_train_noisy[flip_idx] = (y_train_noisy[flip_idx] + offsets) % 5
            
        svm = SVC(kernel='rbf', C=1.0).fit(X_train_base, y_train_noisy)
        scores = np.zeros(n_train)
        
        # Scikit-learn multiclass SVM uses One-Vs-One, resulting in dual_coef_ shape (n_classes-1, n_SV).
        # Summing across axis=0 correctly aggregates the total hardness for each support vector across all class comparisons.
        scores[svm.support_] = np.sum(np.abs(svm.dual_coef_), axis=0)
        sorted_idx = np.argsort(scores)[::-1]
        
        clf_full = MLPClassifier(hidden_layer_sizes=(16, 16), solver='adam', learning_rate_init=0.005, 
                                 alpha=0.1, random_state=seed_train, max_iter=epochs)
        clf_full.fit(X_train_base, y_train_noisy)
        acc_full = accuracy_score(y_test_clean, clf_full.predict(X_test_clean))
        
        for p_ratio in prune_ratios:
            chunk_sz = int(n_train * p_ratio)
            mid_start = int(n_train * (0.5 - p_ratio / 2))
            mid_end = int(n_train * (0.5 + p_ratio / 2))
            
            idx_top = sorted_idx[chunk_sz:]
            idx_mid = np.concatenate([sorted_idx[:mid_start], sorted_idx[mid_end:]])
            idx_bot = sorted_idx[:-chunk_sz]
            
            accs = {}
            for name, idx in zip(['Top', 'Mid', 'Bot'], [idx_top, idx_mid, idx_bot]):
                clf = MLPClassifier(hidden_layer_sizes=(16, 16), solver='adam', learning_rate_init=0.005, 
                                    alpha=0.1, random_state=seed_train, max_iter=epochs)
                clf.fit(X_train_base[idx], y_train_noisy[idx])
                accs[name] = accuracy_score(y_test_clean, clf.predict(X_test_clean))
                
            all_results.append({
                'run': run,
                'noise_ratio': n_ratio,
                'prune_ratio': p_ratio,
                'acc_full': acc_full,
                'acc_top': accs['Top'],
                'acc_mid': accs['Mid'],
                'acc_bot': accs['Bot']
            })

# 6. Save and Aggregate
with open(f'{output_dir}/grid_experiment_results_4runs.pkl', 'wb') as f:
    pickle.dump(all_results, f)

df = pd.DataFrame(all_results)
df_mean = df.groupby(['prune_ratio', 'noise_ratio']).mean().reset_index()

# 7. Extract Pivot Tables for Mean Accuracies (Percentages)
pivot_std = df_mean.pivot(index='prune_ratio', columns='noise_ratio', values='acc_full') * 100
pivot_top = df_mean.pivot(index='prune_ratio', columns='noise_ratio', values='acc_top') * 100
pivot_mid = df_mean.pivot(index='prune_ratio', columns='noise_ratio', values='acc_mid') * 100
pivot_bot = df_mean.pivot(index='prune_ratio', columns='noise_ratio', values='acc_bot') * 100

# 8. Main Multi-line Combined Matrix Plot
annot_matrix = np.empty(pivot_std.shape, dtype=object)
for i in range(pivot_std.shape[0]):
    for j in range(pivot_std.shape[1]):
        annot_matrix[i, j] = (f"T: {pivot_top.iloc[i, j]:.1f}%\n"
                              f"S: {pivot_std.iloc[i, j]:.1f}%\n"
                              f"M: {pivot_mid.iloc[i, j]:.1f}%\n"
                              f"B: {pivot_bot.iloc[i, j]:.1f}%")

plt.figure(figsize=(22, 18))
sns.heatmap(pivot_top, cmap='viridis', annot=annot_matrix, fmt="", 
            cbar_kws={'label': 'Top Prune Mean Accuracy (%)'},
            annot_kws={"size": 9, "weight": "bold"})
plt.title("Comprehensive Mean Ablation Matrix (4 Runs) - 5-Class Blobs\n(T: Top | S: Standard | M: Mid | B: Bot)", 
          fontsize=16, fontweight='bold', pad=20)
plt.ylabel("Prune Ratio", fontsize=14)
plt.xlabel("Label Noise Ratio", fontsize=14)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(f'{output_dir}/combined_mean_accuracy_matrix.png', dpi=300)
plt.close()
print(f"Saved {output_dir}/combined_mean_accuracy_matrix.png")

# 9. Individual Benefit Heatmaps (Pruned Acc - Standard Baseline)
benefit_configs = [
    ('Top', pivot_top - pivot_std, f'{output_dir}/mean_top_pruning_benefit.png'),
    ('Mid', pivot_mid - pivot_std, f'{output_dir}/mean_mid_pruning_benefit.png'),
    ('Bottom', pivot_bot - pivot_std, f'{output_dir}/mean_bot_pruning_benefit.png')
]

for name, diff_matrix, save_path in benefit_configs:
    plt.figure(figsize=(12, 10))
    sns.heatmap(diff_matrix, cmap='coolwarm', center=0, annot=True, fmt=".1f", 
                cbar_kws={'label': 'Mean Accuracy Gain/Loss (%)'})
    plt.title(f"Mean Benefit of {name} Pruning (4 Runs) - 5-Class Blobs\n({name} Prune Acc - Standard Acc)", 
              fontsize=14, fontweight='bold')
    plt.ylabel("Prune Ratio", fontsize=12)
    plt.xlabel("Label Noise Ratio", fontsize=12)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved {save_path}")

# 10. Side-by-Side Comparative Benefit Grid (Top, Mid, Bottom)
fig, axes = plt.subplots(1, 3, figsize=(32, 9))

for ax, (name, diff_matrix, _) in zip(axes, benefit_configs):
    sns.heatmap(diff_matrix, ax=ax, cmap='coolwarm', center=0, annot=True, fmt=".1f", 
                cbar_kws={'label': 'Mean Accuracy Gain/Loss (%)'})
    ax.set_title(f"{name} Pruning Benefit\n({name} - Standard)", fontsize=14, fontweight='bold')
    ax.set_ylabel("Prune Ratio", fontsize=12)
    ax.set_xlabel("Label Noise Ratio", fontsize=12)
    ax.invert_yaxis()

plt.tight_layout()
plt.savefig(f'{output_dir}/all_pruning_benefits_comparison.png', dpi=300)
plt.close()
print(f"Saved {output_dir}/all_pruning_benefits_comparison.png")