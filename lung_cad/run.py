"""
run.py — End-to-end entry point for the Lung Cancer CAD System.

Usage:
    python -m lung_cad.run          (from the code/ directory)
    python lung_cad/run.py          (from the code/ directory)

Reproduces the full workflow :
  1. Load data
  2. Preview a batch
  3. Build model
  4. Train (20 epochs, saves best checkpoint)
  5. Evaluate on test set (accuracy, confusion matrix, ROC-AUC)
  6. Grad-CAM explanation on a sample image
"""

import os
import sys
import torch

# Ensure the parent directory (code/) is on the path so `lung_cad` is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lung_cad import config as cfg
from lung_cad.data import get_datasets, get_dataloaders, preview_batch
from lung_cad.model import build_model
from lung_cad.trainer import get_criterion, get_optimizer, get_scheduler, train
from lung_cad.evaluate import evaluate_test, plot_confusion_matrix, compute_roc_auc
from lung_cad.explainability import gradcam_explain


def main():
    # 1. Device 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Data 
    train_data, test_data, val_data = get_datasets()
    train_loader, test_loader, val_loader = get_dataloaders(train_data, test_data, val_data)

    print(train_data.classes)
    num_classes = len(train_data.classes)

    # 3. Preview a batch 
    preview_batch(train_loader, train_data, n=8)

    # 4. Build model 
    model = build_model(num_classes, device)

    # 5. Train 
    criterion = get_criterion(device)
    optimizer = get_optimizer(model)
    scheduler = get_scheduler(optimizer)

    train(
        model, train_loader, val_loader,
        criterion, optimizer, scheduler,
        num_epochs=cfg.NUM_EPOCHS,
        checkpoint_path=cfg.CHECKPOINT_PATH,
        device=device,
    )

    # 6. Test evaluation 
    all_preds, all_labels, all_logits, accuracy = evaluate_test(
        model, test_loader, device,
    )

    # Verify class mappings
    print("Train:", train_data.classes)
    print("Val:",   val_data.classes)
    print("Test:",  test_data.classes)

    plot_confusion_matrix(all_preds, all_labels, train_data.classes)
    compute_roc_auc(all_labels, all_logits)

    # 7. Grad-CAM 
    sample_image = os.path.join(
        cfg.TEST_DIR, "large.cell.carcinoma", "000114.png",
    )
    if os.path.exists(sample_image):
        gradcam_explain(model, sample_image, device)
    else:
        print(f"Sample image not found: {sample_image}")


if __name__ == "__main__":
    main()
