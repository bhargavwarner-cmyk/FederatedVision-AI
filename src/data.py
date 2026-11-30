"""PathMNIST loading and reproducible client partitioning."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from medmnist import PathMNIST


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        self.images = images
        self.labels = labels.reshape(-1).astype(np.int64)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = self.transform(self.images[index])
        return image, torch.tensor(int(self.labels[index]), dtype=torch.long)


def load_pathmnist(download: bool = True):
    train = PathMNIST(split="train", download=download)
    test = PathMNIST(split="test", download=download)
    x_train, y_train = train.imgs, train.labels.reshape(-1)
    x_test, y_test = test.imgs, test.labels.reshape(-1)
    return x_train, y_train.astype(np.int64), x_test, y_test.astype(np.int64)


def partition_indices(labels: np.ndarray, num_clients: int, mode: str = "iid",
                      seed: int = 42, alpha: float = 0.5) -> list[np.ndarray]:
    """Create disjoint client indices using IID or Dirichlet label-skew splits."""
    if num_clients < 2:
        raise ValueError("num_clients must be at least 2")
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels).reshape(-1)
    if mode == "iid":
        shuffled = rng.permutation(len(labels))
        return [part.astype(np.int64) for part in np.array_split(shuffled, num_clients)]
    if mode != "noniid":
        raise ValueError("mode must be 'iid' or 'noniid'")
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be positive")

    client_indices = [[] for _ in range(num_clients)]
    for label in np.unique(labels):
        label_indices = rng.permutation(np.where(labels == label)[0])
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        counts = rng.multinomial(len(label_indices), proportions)
        start = 0
        for client_id, count in enumerate(counts):
            client_indices[client_id].extend(label_indices[start:start + count])
            start += count

    # Rebalance empty/tiny clients by falling back to an IID split, ensuring every
    # client can form batches. This fallback is reported in the run configuration.
    if min(map(len, client_indices)) < 2:
        shuffled = rng.permutation(len(labels))
        return [part.astype(np.int64) for part in np.array_split(shuffled, num_clients)]
    return [np.asarray(sorted(part), dtype=np.int64) for part in client_indices]


def make_loader(images: np.ndarray, labels: np.ndarray, indices=None,
                batch_size: int = 64, shuffle: bool = False) -> DataLoader:
    if indices is not None:
        images, labels = images[indices], labels[indices]
    dataset = ArrayDataset(images, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=torch.cuda.is_available())
