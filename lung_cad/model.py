"""
Model construction and checkpoint loading.

Architecture: DenseNet-121 pretrained on ImageNet.
  - Last 12 feature layers unfrozen
  - Classifier replaced with Dropout(0.4) → Linear(in_features, num_classes)

"""

import torch
import torch.nn as nn
from torchvision import models

from lung_cad import config as cfg


def build_model(num_classes, device=None):
    """Build a DenseNet-121 with a custom classification head.

    Parameters:
    
        num_classes : int
            Number of output classes (4 in the current dataset).
        device : torch.device, optional
            Falls back to CUDA if available.

        Returns
    
            model : nn.Module
        Ready-to-train model on *device*.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.densenet121(weights=cfg.PRETRAINED_WEIGHTS)

    # Unfreeze last dense block and transitional layer
    for param in model.features[-cfg.UNFREEZE_LAST_N:].parameters():
        param.requires_grad = True

    # Replace the classifier
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(cfg.DROPOUT),
        nn.Linear(num_ftrs, num_classes),
    )

    model = model.to(device)
    return model


def load_best_model(num_classes, checkpoint_path=None, device=None):
    """Instantiate the model and load saved weights.

    Parameters
    ----------
    num_classes : int
        Must match the checkpoint.
    checkpoint_path : str, optional
        Defaults to cfg.CHECKPOINT_PATH.
    device : torch.device, optional
        Falls back to CUDA if available.

    Returns
    -------
    model : nn.Module
        Model in eval mode with loaded weights.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = checkpoint_path or cfg.CHECKPOINT_PATH

    model = models.densenet121(weights=cfg.PRETRAINED_WEIGHTS)
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(cfg.DROPOUT),
        nn.Linear(num_ftrs, num_classes),
    )

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model
