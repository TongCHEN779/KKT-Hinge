import os
import torch
import numpy as np
from main_train_networks import load_dataset

def extract_and_align_subset():
    input_file = "result_cifar100.pt"
    output_file = "result_cifar100_subset_16.pt"
    
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Source file '{input_file}' not found.")
        
    print(f"Loading dataset and {input_file}...")
    ds = load_dataset('cifar100_subset_16')
    data_dict = torch.load(input_file, map_location="cpu")
    
    c_values = data_dict['c']
    labels = data_dict['labels']
    
    if torch.is_tensor(c_values):
        c_values = c_values.numpy()
    if torch.is_tensor(labels):
        labels = labels.numpy()
        
    # Standard CIFAR-100 Fine Class IDs for Superclass 16:
    small_mammal_classes = [36, 50, 65, 74, 80]
    class_to_local_idx = {cid: i for i, cid in enumerate(small_mammal_classes)}
    
    # 1. Filter PT file to Small Mammals
    subset_indices = np.where(np.isin(labels, small_mammal_classes))[0]
    pt_c_filtered = c_values[subset_indices]
    pt_labels_filtered = labels[subset_indices]
    
    # Convert PT labels to local class indices (0..4)
    pt_local = np.array([class_to_local_idx[lbl] for lbl in pt_labels_filtered])
    
    # Convert DS labels to local class indices (0..4)
    if hasattr(ds, 'y_train_labels'):
        ds_local = np.argmax(ds.y_train_labels, axis=1)
    else:
        ds_local = np.argmax(ds.y_train, axis=1) if ds.y_train.ndim > 1 else ds.y_train

    # 2. Re-align PT samples class by class to match ds ordering
    aligned_c = np.zeros_like(pt_c_filtered)
    aligned_labels = np.zeros_like(pt_labels_filtered)
    
    for cls in range(5):
        pt_cls_mask = np.where(pt_local == cls)[0]
        ds_cls_mask = np.where(ds_local == cls)[0]
        
        assert len(pt_cls_mask) == len(ds_cls_mask), f"Mismatch in count for class {cls}"
        
        # Place PT values into the positions corresponding to ds layout
        aligned_c[ds_cls_mask] = pt_c_filtered[pt_cls_mask]
        aligned_labels[ds_cls_mask] = pt_labels_filtered[pt_cls_mask]

    # 3. Save aligned dictionary
    filtered_dict = {
        'c': torch.from_numpy(aligned_c),
        'labels': torch.from_numpy(aligned_labels)
    }
    
    torch.save(filtered_dict, output_file)
    print(f"Successfully generated aligned subset file at '{output_file}'.")

if __name__ == "__main__":
    extract_and_align_subset()