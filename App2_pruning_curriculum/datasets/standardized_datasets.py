import os
import numpy as np
import torch
import torchvision.datasets as tv_datasets
import torchvision.transforms as transforms

# Default dataset root: a shared folder OUTSIDE App2 (the DSV-level data/), so all
# apps download once into the same place.  Override per-instance via data_root=, or
# globally via the DSV_DATA_ROOT env var.
_DEFAULT_DATA_ROOT = os.environ.get(
    "DSV_DATA_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))

class UniversalDataset:
    def __init__(self, dataset_name, normalize=False, data_root=None):
        self.name = dataset_name.lower()
        self.data_dir = os.path.join(data_root or _DEFAULT_DATA_ROOT, self.name)
        
        # Determine dataset source and transformations
        if self.name == "mnist":
            ds_class = tv_datasets.MNIST
            transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: x.repeat(3, 1, 1))])
        elif self.name in ["fashionmnist", "fashion_mnist"]:
            ds_class = tv_datasets.FashionMNIST
            transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: x.repeat(3, 1, 1))])
        elif self.name == "svhn":
            ds_class = tv_datasets.SVHN
            transform = transforms.ToTensor()
        elif self.name == "cifar10":
            ds_class = tv_datasets.CIFAR10
            transform = transforms.ToTensor()
        elif self.name == "cifar100":
            ds_class = tv_datasets.CIFAR100
            transform = transforms.ToTensor()
        elif self.name == "imagenet":
            # Note: ImageNet requires pre-downloaded data in the root folder.
            ds_class = tv_datasets.ImageNet
            transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
        else:
            raise ValueError(f"Dataset {self.name} is not supported.")

        # Load raw data
        try:
            if self.name == "svhn":
                train_data = ds_class(root=self.data_dir, split='train', download=True, transform=transform)
                test_data = ds_class(root=self.data_dir, split='test', download=True, transform=transform)
            else:
                train_data = ds_class(root=self.data_dir, train=True, download=True, transform=transform)
                test_data = ds_class(root=self.data_dir, train=False, download=True, transform=transform)
        except Exception as e:
            raise RuntimeError(f"Failed to load {self.name}. If using ImageNet, ensure it is manually downloaded. Error: {e}")

        # Extract features (N, H, W, C format expected by your backend)
        self.x_train = self._extract_features(train_data)
        self.x_test = self._extract_features(test_data)
        
        # Extract labels
        if self.name == "svhn":
            self.y_train = np.array(train_data.labels)
            self.y_test = np.array(test_data.labels)
        else:
            self.y_train = np.array(train_data.targets)
            self.y_test = np.array(test_data.targets)

        self.n_classes = len(np.unique(self.y_train))
        
        # Create one-hot labels
        self.y_train_labels = np.eye(self.n_classes)[self.y_train]
        self.y_test_labels = np.eye(self.n_classes)[self.y_test]

        if normalize:
            self.normalize_dataset()

    def _extract_features(self, dataset_obj):
        if self.name == "imagenet":
            print("Warning: ImageNet loaded. Using raw dataset references instead of RAM arrays.")
            return dataset_obj
            
        loader = torch.utils.data.DataLoader(dataset_obj, batch_size=len(dataset_obj), shuffle=False)
        data = next(iter(loader))[0].numpy()
        # Convert (N, C, H, W) to (N, H, W, C) and scale back to [0, 255]
        data = np.transpose(data, (0, 2, 3, 1))
        return (data * 255.0).astype(np.float32)

    def normalize_dataset(self):
        if self.name != "imagenet":
            self.x_train = (self.x_train - np.mean(self.x_train)) / (np.std(self.x_train) + 1e-7)
            self.x_test = (self.x_test - np.mean(self.x_test)) / (np.std(self.x_test) + 1e-7)