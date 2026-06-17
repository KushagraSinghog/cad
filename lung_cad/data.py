"""
Data loading, transforms, and visualisation utilities.

All augmentation parameters, normalisation stats, and batch sizes
are pulled from lung_cad.config.
"""

import numpy as np
import matplotlib.pyplot as plt
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from lung_cad import config as cfg


# Data Transformations

def get_transforms():
    """Return (transform_train, transform_test, transform_valid).

    Augmentation pipeline :
      Train  — RandomResizedCrop(360, scale=(0.9, 1.0)),
               RandomHorizontalFlip(p=0.5),
               RandomRotation(15),
               ToTensor, Normalize
      Test   — Resize(360, 360), ToTensor, Normalize
      Valid  — Resize(360, 360), ToTensor, Normalize
    """
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(cfg.IMG_SIZE, scale=(0.9, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(cfg.IMAGENET_MEAN, cfg.IMAGENET_STD),
    ])

    transform_test = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(cfg.IMAGENET_MEAN, cfg.IMAGENET_STD),
    ])

    transform_valid = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(cfg.IMAGENET_MEAN, cfg.IMAGENET_STD),
    ])

    return transform_train, transform_test, transform_valid


# Fetch Datasets

def get_datasets(train_dir=None, test_dir=None, val_dir=None):
    """Load ImageFolder datasets.
    Falls back to paths defined in config if arguments are None.
    """
    train_dir = train_dir or cfg.TRAIN_DIR
    test_dir  = test_dir  or cfg.TEST_DIR
    val_dir   = val_dir   or cfg.VAL_DIR

    transform_train, transform_test, transform_valid = get_transforms()

    train_data = datasets.ImageFolder(root=train_dir, transform=transform_train)
    test_data  = datasets.ImageFolder(root=test_dir,  transform=transform_test)
    val_data   = datasets.ImageFolder(root=val_dir,   transform=transform_valid)

    return train_data, test_data, val_data


# Create Dataloaders

def get_dataloaders(train_data, test_data, val_data, batch_size=None):
    """ Create DataLoaders.    
    batch_size defaults to cfg.BATCH_SIZE (16).
    """
    batch_size = batch_size or cfg.BATCH_SIZE

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_data,  batch_size=batch_size, shuffle=False)
    val_loader   = DataLoader(val_data,   batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, val_loader


# Image Visualization

def imshow(img):
    """ Function to unnormalize and display images.
    Unnormalizes the images and converts the tensors from [-1,1] to [0,1].
    """
    img = img / 2 + 0.5                                     # unnormalize
    npimg = img.numpy()                                      # tensor → numpy
    plt.imshow(np.transpose(npimg, (1, 2, 0)))               # (C,H,W) → (H,W,C)
    plt.show()


def preview_batch(loader, dataset, n=8):
    """Show the first *n* images from *loader* with their class labels."""
    dataiter = iter(loader)                                  # creates an iterator
    images, labels = next(dataiter)                          # gets a batch

    imshow(torchvision.utils.make_grid(images[:n]))          # grid of n images
    print("Labels: ", [dataset.classes[i] for i in labels[:n]])
