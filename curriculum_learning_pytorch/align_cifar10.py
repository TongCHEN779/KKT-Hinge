import os
import torch
import numpy as np
from main_train_networks import load_dataset

def align_cifar10():
    input_file = "result_cifar10.pt"
    output_file = "result_cifar10_aligned.pt"

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Source file '{input_file}' not found.")

    print(f"Loading CIFAR-10 dataset and {input_file}...")
    ds = load_dataset('cifar10')
    data_dict = torch.load(input_file, map_location="cpu")

    c_values = data_dict['c']
    labels = data_dict['labels']

    if torch.is_tensor(c_values):
        c_values = c_values.numpy()
    if torch.is_tensor(labels):
        labels = labels.numpy()

    # Get dataset target class indices (0..9)
    if hasattr(ds, 'y_train_labels'):
        ds_labels = np.argmax(ds.y_train_labels, axis=1) if ds.y_train_labels.ndim > 1 else ds.y_train_labels
    else:
        ds_labels = np.argmax(ds.y_train, axis=1) if ds.y_train.ndim > 1 else ds.y_train

    # Align c_values class-by-class
    aligned_c = np.zeros_like(c_values)
    aligned_labels = np.zeros_like(labels)

    for cls in range(10):
        pt_cls_mask = np.where(labels == cls)[0]
        ds_cls_mask = np.where(ds_labels == cls)[0]

        assert len(pt_cls_mask) == len(ds_cls_mask), f"Mismatch in count for class {cls}"

        aligned_c[ds_cls_mask] = c_values[pt_cls_mask]
        aligned_labels[ds_cls_mask] = labels[pt_cls_mask]

    # Check match
    matches = (aligned_labels == ds_labels).sum()
    print(f"Datapoint Alignment: {matches} / {len(ds_labels)} ({matches / len(ds_labels) * 100:.2f}%)")

    torch.save({'c': torch.from_numpy(aligned_c), 'labels': torch.from_numpy(aligned_labels)}, output_file)
    print(f"Saved aligned CIFAR-10 scores to '{output_file}'.")

if __name__ == "__main__":
    align_cifar10()