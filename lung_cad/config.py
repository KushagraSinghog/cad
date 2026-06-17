"""
Configuration constants for the Lung Cancer CAD System.

"""

import os

# Paths 
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # …/code
DATA_ROOT = os.path.join(BASE_DIR, "Data")
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
TEST_DIR  = os.path.join(DATA_ROOT, "test")
VAL_DIR   = os.path.join(DATA_ROOT, "valid")

CHECKPOINT_PATH = os.path.join(BASE_DIR, "densenet.pt")

# Image 
IMG_SIZE = 360

# ImageNet normalisation stats (used in all transforms)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Data loading 
BATCH_SIZE = 16

# Model 
MODEL_NAME      = "densenet121"
PRETRAINED_WEIGHTS = "IMAGENET1K_V1"
DROPOUT         = 0.4
UNFREEZE_LAST_N = 12          # model.features[-12:] are trainable

# Training 
NUM_EPOCHS = 20
LR = 1e-4

# Class weights for CrossEntropyLoss (from notebook cell 8)
CLASS_WEIGHTS = [0.79, 1.33, 1.04, 0.99]

# ReduceLROnPlateau scheduler
SCHEDULER_MODE     = "min"
SCHEDULER_FACTOR   = 0.3
SCHEDULER_PATIENCE = 2
