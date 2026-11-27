"""MNIST loading, fixed train/validation split and ordered test loading."""
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from config import (DATA_DIR, TRAIN_SIZE, VAL_SIZE, TEST_SIZE, SPLIT_SEED,
                    NUM_WORKERS)


def load_training_datasets(download=False):
    dataset = datasets.MNIST(root=str(DATA_DIR), train=True,
                             download=download, transform=transforms.ToTensor())
    return split_training_dataset(dataset)


def split_training_dataset(dataset):
    # The split is independent of the model/optimizer seed and never uses test.
    if len(dataset) != TRAIN_SIZE + VAL_SIZE:
        raise ValueError("Expected the official 60,000-image training split.")
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    return random_split(dataset, [TRAIN_SIZE, VAL_SIZE], generator=generator)


def load_test_dataset(download=False):
    dataset = datasets.MNIST(root=str(DATA_DIR), train=False,
                             download=download, transform=transforms.ToTensor())
    if len(dataset) != TEST_SIZE:
        raise ValueError("Expected the official 10,000-image test split.")
    return dataset


def make_loader(dataset, batch_size, device, shuffle=False, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator, num_workers=NUM_WORKERS,
                      pin_memory=device.type == "cuda", drop_last=False)
