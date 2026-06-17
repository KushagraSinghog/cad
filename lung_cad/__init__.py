"""
lung_cad — Modular Lung Cancer CAD System

"""

from lung_cad.model import build_model, load_best_model
from lung_cad.trainer import train
from lung_cad.evaluate import evaluate_test, plot_confusion_matrix, compute_roc_auc
from lung_cad.explainability import gradcam_explain, predict_single_image

__all__ = [
    "build_model",
    "load_best_model",
    "train",
    "evaluate_test",
    "plot_confusion_matrix",
    "compute_roc_auc",
    "gradcam_explain",
    "predict_single_image",
]
