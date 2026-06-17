# 🫁 `lung_cad` Package — Modular Lung Cancer CAD System

`lung_cad` is a modular, self-contained Python package for lung cancer classification and computer-aided detection (CAD) from CT scans. It is refactored from a monolithic implementation into highly cohesive modules, maintaining all hyperparameter selections, weights, and training settings.

---

## 📂 Package Architecture

```
lung_cad/
├── __init__.py           # Public API exports
├── config.py             # Hyperparameters, directories, & constants
├── data.py               # Transforms, custom datasets, and dataloaders
├── model.py              # DenseNet-121 builder & checkpoint loader
├── trainer.py            # Custom training, validation, and optimization loops
├── evaluate.py           # Confusion matrix, ROC-AUC, classification reports
├── explainability.py     # Grad-CAM visualization and single-image prediction
├── requirements.txt      # Core package requirements
├── walkthrough.md        # Monolithic-to-modular refactoring mapping
└── run.py                # End-to-end training and evaluation script
```

---

## 🔧 Module Details

### 1. [`config.py`] :
    Declares all static variables, paths, and training hyperparameters:
*   **Model Backbone**: `densenet121` (pretrained on `IMAGENET1K_V1`)
*   **Dropout**: `0.4`
*   **Unfrozen Feature Layers**: Last 12 layers of DenseNet-121 features.
*   **Epochs**: 20
*   **Batch Size**: 16
*   **Learning Rate**: $1 \times 10^{-4}$
*   **Class Weights**: Balance multipliers for the 4 target categories: `[0.79, 1.33, 1.04, 0.99]`.
*   **Scheduler**: `ReduceLROnPlateau(factor=0.3, patience=2)`.

### 2. [`data.py`] :
    Generates Pytorch datasets and loaders:
*   **Custom `transform_train`** incorporates `RandomResizedCrop(360, scale=(0.9, 1.0))`, `     RandomHorizontalFlip(p=0.5)`, `RandomRotation(15)`, and standard ImageNet normalization.
*   **Custom `transform_test` and `transform_valid`** resize inputs to $360 \times 360$ and     apply normalization.
*   **Exports batch visualization utilities** (`imshow` and `preview_batch`).

### 3. [`model.py`] :
    Contains model instantiation logic:
*   `build_model(num_classes, device)`: Loads pretrained DenseNet-121, replaces the classifier  head, and sets parameter training flags (`requires_grad = True` for classifier head and the     final 12 feature layers; all other parameters are frozen).
*   `load_best_model(model, checkpoint_path, device)`: Safely loads state dictionary checkpoints.

### 4. [`trainer.py`]:
    Handles optimizer, scheduler, criterion definition, and training:
*   **Criterion**: Cross Entropy Loss weighted by class frequency.
*   **Optimizer**: Adam.
*   **Scheduler**: ReduceLROnPlateau monitoring validation loss.
*   Performs checkpointing to save the model yielding the lowest validation loss.

### 5. [`evaluate.py`]: 
    Quantifies model quality on test data:
*   Computes metrics including overall test Accuracy, Classification Report (Precision, Recall, F1), Macro-averaged ROC-AUC, and plots a Confusion Matrix.

### 6. [`explainability.py`]: 
    Enables clinical explainability:
*   **Grad-CAM**: Targets the final dense block (`model.features.denseblock4`) to project   activation maps over CT scan regions to show where the network is focusing.
*   **Single Image Predict**: Feeds an individual scan path through the classifier to predict   class categories and confidence percentages.

---

## 🚀 Usage

### 🚀 Running End-to-End Pipeline
Runs full pipeline: imports dataset, visualizes input batch, builds model, trains for 20 epochs, saves checkpoint, runs test evaluations, and outputs a sample Grad-CAM activation map.

```bash
# Execute from the code/ directory
python -m lung_cad.run
```

### 📦 Importing inside other projects
You can use `lung_cad` as a structured package within other scripts:

```python
from lung_cad import (
    build_model,
    load_best_model,
    train,
    evaluate_test,
    plot_confusion_matrix,
    compute_roc_auc,
    gradcam_explain,
    predict_single_image
)
```

For example, to run inference on a single image:
```python
import torch
from lung_cad.model import build_model, load_best_model
from lung_cad.explainability import predict_single_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize model architecture
model = build_model(num_classes=4, device=device)
model = load_best_model(model, "densenet.pt", device)

# Run classification on a single CT scan image
pred_class, probabilities = predict_single_image(model, "Data/test/large.cell.carcinoma/000114.png", device)
print(f"Predicted: {pred_class}")
```
