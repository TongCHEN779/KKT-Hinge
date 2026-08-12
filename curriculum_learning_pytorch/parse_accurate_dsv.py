import os
import pickle
import numpy as np
import torch


def parse_dsv_for_small_mammals():
    dsv_file = "c_qp_cifar100.npy"
    if not os.path.exists(dsv_file):
        raise FileNotFoundError(
            f"Could not find '{dsv_file}' in working directory."
        )

    # 1. Load full 50,000 DSV scores
    c_full = np.load(dsv_file)
    print(f"Loaded full CIFAR-100 DSV array: shape {c_full.shape}")

    # 2. Point directly to your local file path from the image tree
    cifar100_train_path = os.path.join(
        "./data", "cifar100", "cifar-100-python", "train"
    )

    if not os.path.exists(cifar100_train_path):
        raise FileNotFoundError(
            f"Could not find local CIFAR-100 train file at '{cifar100_train_path}'"
        )

    # 3. Read the coarse labels to extract Superclass 16
    with open(cifar100_train_path, "rb") as f:
        entry = pickle.load(f, encoding="latin1")

    coarse_labels = np.array(entry["coarse_labels"])
    subset_indices = np.where(coarse_labels == 16)[0]

    print(
        f"Identified {len(subset_indices)} training indices for Superclass 16 (small_mammals)."
    )

    # 4. Slice the 2,500 accurate DSV scores
    c_small_mammals = c_full[subset_indices]

    # 5. Save formatted PyTorch payload matching codebase structure
    output_dict = {"c": torch.from_numpy(c_small_mammals).float()}

    torch.save(output_dict, "result_small_mammals.pt")

    print("\n--> Success!")
    print(
        f"Saved parsed DSV tensor to 'result_small_mammals.pt' (Shape: {output_dict['c'].shape})"
    )


if __name__ == "__main__":
    parse_dsv_for_small_mammals()