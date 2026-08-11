import torch
import numpy as np
import main_train_networks

# Load DSV labels and dataset labels
dsv_data = torch.load("result_cifar100_subset_16.pt", map_location="cpu")
dsv_labels = dsv_data['labels'].numpy().squeeze() if torch.is_tensor(dsv_data['labels']) else np.array(dsv_data['labels']).squeeze()

dataset = main_train_networks.load_dataset("cifar100_subset_16")
dataset_labels = np.array(dataset.y_train if hasattr(dataset, 'y_train') else dataset.targets)

# Remap global IDs [36, 50, 65, 74, 80] -> [0, 1, 2, 3, 4]
unique_global = sorted(np.unique(dsv_labels))
mapping = {global_id: local_id for local_id, global_id in enumerate(unique_global)}
mapped_dsv_labels = np.array([mapping[val] for val in dsv_labels])

matches = np.sum(mapped_dsv_labels == dataset_labels)
pct = (matches / len(dataset_labels)) * 100

print(f"Alignment after class remapping: {matches} / {len(dataset_labels)} ({pct:.2f}%)")