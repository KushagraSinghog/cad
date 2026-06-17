"""
Test-set evaluation, confusion matrix, and ROC-AUC.

"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize


def evaluate_test(model, test_loader, device=None):
    """Run the model on the test set and collect predictions + probabilities.

    Returns:
    
        all_preds  : np.ndarray   
        all_labels : np.ndarray   
        all_logits : np.ndarray   (N, num_classes)  — softmax probabilities
        accuracy   : float        (0-1 range)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    all_preds = []
    all_labels = []
    all_logits = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            _, preds = torch.max(outputs, 1)
            probs = torch.softmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_logits.extend(probs.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_logits = np.array(all_logits)

    accuracy = np.mean(all_preds == all_labels)
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    return all_preds, all_labels, all_logits, accuracy


def plot_confusion_matrix(all_preds, all_labels, class_names):
    """Plot a seaborn heatmap of the confusion matrix + print classification report."""
    
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    # Classification report
    report = classification_report(all_labels, all_preds, target_names=class_names)
    print(report)

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()


def compute_roc_auc(all_labels, all_logits):
    """Compute and print the macro ROC-AUC score.

    Returns:    
        roc_auc : float
    """
    label_true = label_binarize(all_labels, classes=[0, 1, 2, 3])
    label_prob = np.array(all_logits)

    roc_auc = roc_auc_score(label_true, label_prob, average="macro")
    print("roc_auc score: ", roc_auc)

    return roc_auc
