import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

def analyze_score_distribution(file_path):
    print(f"--- Analyzing Score Distribution for: {file_path} ---")

    if not os.path.exists(file_path):
        print("Error: File not found!")
        return

    # 1. Load data
    try:
        if file_path.endswith(".pt"):
            data = torch.load(file_path, map_location="cpu")
            scores = data.get('c', list(data.values())[0]) if isinstance(data, dict) else data
            if torch.is_tensor(scores):
                scores = scores.detach().cpu().numpy()
        elif file_path.endswith(".npy"):
            scores = np.load(file_path)
        else:
            print("Unsupported format. Please provide .pt or .npy")
            return
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    scores = np.asarray(scores).squeeze()

    # 2. Compute Statistics
    n = len(scores)
    unique_vals = len(np.unique(scores))
    s_min, s_max = np.min(scores), np.max(scores)
    s_mean, s_median = np.mean(scores), np.median(scores)
    
    print("\n[Basic Statistics]")
    print(f"Total Samples: {n}")
    print(f"Unique Values: {unique_vals} ({(unique_vals/n)*100:.2f}% rankability)")
    print(f"Range:         [{s_min:.6f}, {s_max:.6f}]")
    print(f"Mean:          {s_mean:.6f}")
    print(f"Median:        {s_median:.6f}")

    # 3. Percentiles
    quantiles = [10, 25, 50, 75, 90, 95, 99]
    q_vals = np.percentile(scores, quantiles)
    print("\n[Percentiles (Data Density)]")
    for q, v in zip(quantiles, q_vals):
        print(f"{q}th Percentile: {v:.6f}")

    # 4. Diagnostic Warnings
    print("\n[Diagnostic Warnings]")
    warnings = 0
    if unique_vals < n * 0.1:
        print("! WARNING: Very few unique values. The scores might be tied or step-functions, which hurts fine-grained curriculum ranking.")
        warnings += 1
    if s_max == 0 and s_min == 0:
        print("! WARNING: All scores are exactly zero.")
        warnings += 1
    if np.isnan(scores).any():
        print("! WARNING: Data contains NaNs.")
        warnings += 1
    if warnings == 0:
        print("None. The distribution appears mathematically healthy for ranking.")

    # 5. Plotting
    plt.figure(figsize=(14, 5))

    # Histogram
    plt.subplot(1, 2, 1)
    plt.hist(scores, bins=100, color='royalblue', edgecolor='black', alpha=0.7)
    plt.title("Score Distribution (Histogram)")
    plt.xlabel("Score Value")
    plt.ylabel("Frequency")
    plt.grid(alpha=0.3, linestyle=":")

    # Sorted Rank Curve
    plt.subplot(1, 2, 2)
    plt.plot(np.sort(scores)[::-1], color='crimson', lw=2)
    plt.title("Sorted Scores (High to Low)")
    plt.xlabel("Rank (Sample Index)")
    plt.ylabel("Score Value")
    plt.grid(alpha=0.3, linestyle=":")

    plt.tight_layout()
    out_name = "score_distribution_plot.png"
    plt.savefig(out_name, dpi=300)
    print(f"\n--> Success! Saved visual diagnostic to: {out_name}")

if __name__ == "__main__":
    target_file = sys.argv[1] if len(sys.argv) > 1 else "result.pt"
    analyze_score_distribution(target_file)