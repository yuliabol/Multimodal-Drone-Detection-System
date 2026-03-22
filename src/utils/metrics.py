"""
Metrics for assessing the quality of models
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix, classification_report
)


def compute_classification_metrics(y_true, y_pred, y_prob=None) -> dict:
    """
    Compute basic classification metrics.

    Args:
        y_true: true labels
        y_pred: predicted labels
        y_prob: prediction probabilities (for AUC)

    Returns:
        dict with metrics
    """
    n_classes = len(set(list(y_true) + list(y_pred)))
    avg = "binary" if n_classes <= 2 else "weighted"

    metrics = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "f1":        f1_score(y_true, y_pred, average=avg, zero_division=0),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall":    recall_score(y_true, y_pred, average=avg, zero_division=0),
    }
    if y_prob is not None:
        try:
            metrics["auc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["auc"] = None

    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return metrics


def print_metrics(metrics: dict, title: str = "Результати") -> None:
    """Show metrics"""
    print(f"  {title}")
    for key, val in metrics.items():
        if key == "confusion_matrix":
            print(f"  Confusion Matrix:")
            for row in val:
                print(f"    {row}")
        else:
            print(f"  {key:<15}: {val:.4f}" if isinstance(val, float) else f"  {key:<15}: {val}")