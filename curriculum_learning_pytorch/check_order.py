import torch
import numpy as np
from main_train_networks import load_dataset

# 1. Load Small Mammals dataset & the NEW filtered PT file
ds = load_dataset('cifar100_subset_16')

pt_file = 'result_cifar100_subset_16.pt'
pt_data = torch.load(pt_file, map_location='cpu')

pt_labels = pt_data['labels']
if torch.is_tensor(pt_labels):
    pt_labels = pt_labels.numpy()
else:
    pt_labels = np.array(pt_labels)

pt_c_values = pt_data['c']
if torch.is_tensor(pt_c_values):
    pt_c_values = pt_c_values.numpy()

# 2. Basic Length Verification
print(f"Total samples in filtered PT file: {len(pt_labels)}")
print(f"Total samples in dataset subset: {len(ds.y_train)}")

# 3. Label Alignment Check
# CIFAR-100 Fine Class IDs for Superclass 16 in standard order:
small_mammal_classes = [36, 50, 65, 74, 80]
class_to_local_idx = {cid: i for i, cid in enumerate(small_mammal_classes)}

# Map PT global fine class IDs (e.g. 50) to local class indices (0 to 4)
pt_local_classes = np.array([class_to_local_idx[label] for label in pt_labels])

# Convert one-hot ds.y_train_labels to scalar class indices (0 to 4)
if hasattr(ds, 'y_train_labels'):
    ds_local_classes = np.argmax(ds.y_train_labels, axis=1)
else:
    ds_local_classes = np.argmax(ds.y_train, axis=1) if ds.y_train.ndim > 1 else ds.y_train

# 4. Compare exact datapoint class alignment
matches = (pt_local_classes == ds_local_classes).sum()
total = len(ds_local_classes)

print("\n--------------------------------------------------")
print(f"Datapoint Class Matching: {matches} / {total} ({matches/total * 100:.2f}%)")
print("--------------------------------------------------")

if matches == total:
    print("SUCCESS: The filtered file contains the exact same data points in identical sequence!")
else:
    print("WARNING: Label ordering differs. Additional index sorting may be required.")