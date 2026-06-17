# Walkthrough — Modularized Lung Cancer CAD System

## What Changed

The monolithic `existing.ipynb` (15 code cells, ~300 lines) was refactored into a clean Python package `lung_cad/` with 8 files, **without changing any hyperparameters, metrics, architecture, or training logic**.

## Package Layout

```
lung_cad/
├── __init__.py           ← Public API exports
├── config.py             ← All constants & hyperparameters
├── data.py               ← Transforms, datasets, loaders, imshow
├── model.py              ← build_model(), load_best_model()
├── trainer.py            ← Training loop, loss/optimizer/scheduler
├── evaluate.py           ← Test eval, confusion matrix, ROC-AUC
├── explainability.py     ← Grad-CAM, predict_single_image
└── run.py                ← End-to-end entry point
```

## File ↔ Notebook Cell Mapping

| Module | Notebook Cells | Key Functions |
|---|---|---|
| [config.py](file:///d:/Honey/Fun/cancer%20detection%20using%20sam%202/code/lung_cad/config.py) | Constants from cells 1,2,3,7,8,9 | All hyperparameters as module-level constants |
| [data.py](file:///d:/Honey/Fun/cancer%20detection%20using%20sam%202/code/lung_cad/data.py) | Cells 1–5 | `get_transforms()`, `get_datasets()`, `get_dataloaders()`, `imshow()`, `preview_batch()` |
| [model.py](file:///d:/Honey/Fun/cancer%20detection%20using%20sam%202/code/lung_cad/model.py) | Cells 6–7 | `build_model()`, `load_best_model()` |
| [trainer.py](file:///d:/Honey/Fun/cancer%20detection%20using%20sam%202/code/lung_cad/trainer.py) | Cells 8–9 | `get_criterion()`, `get_optimizer()`, `get_scheduler()`, `train_one_epoch()`, `evaluate_val()`, `train()` |
| [evaluate.py](file:///d:/Honey/Fun/cancer%20detection%20using%20sam%202/code/lung_cad/evaluate.py) | Cells 10, 11, 12, 13 | `evaluate_test()`, `plot_confusion_matrix()`, `compute_roc_auc()` |
| [explainability.py](file:///d:/Honey/Fun/cancer%20detection%20using%20sam%202/code/lung_cad/explainability.py) | Cell 14 | `gradcam_explain()`, `predict_single_image()` |
| [run.py](file:///d:/Honey/Fun/cancer%20detection%20using%20sam%202/code/lung_cad/run.py) | All cells in order | `main()` — full pipeline |

## What Is Preserved (Unchanged)

- **Class weights**: `[0.79, 1.33, 1.04, 0.99]`
- **Optimizer**: Adam, lr=1e-4
- **Scheduler**: ReduceLROnPlateau(factor=0.3, patience=2)
- **Epochs**: 20, **Batch size**: 16, **Image size**: 360
- **Model**: DenseNet-121, last 12 feature layers unfrozen, Dropout(0.4) + Linear classifier
- **Augmentations**: RandomResizedCrop, RandomHorizontalFlip, RandomRotation (exact same params)
- **Metrics**: Accuracy, Confusion Matrix, Classification Report, Macro ROC-AUC
- **Grad-CAM**: targets `model.features.denseblock4`
- **Checkpoint filename**: `densenet2.pt`

## How to Run

```bash
# From the code/ directory
python -m lung_cad.run
# or
python lung_cad/run.py
```

## How to Use Individually

```python
from lung_cad.data import get_datasets, get_dataloaders
from lung_cad.model import build_model, load_best_model
from lung_cad.trainer import get_criterion, get_optimizer, get_scheduler, train
from lung_cad.evaluate import evaluate_test, plot_confusion_matrix, compute_roc_auc
from lung_cad.explainability import gradcam_explain, predict_single_image
```

## Verification

All 6 modules import successfully — tested with a clean Python import check.
