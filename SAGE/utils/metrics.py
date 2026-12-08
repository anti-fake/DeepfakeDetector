import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> dict:
    predictions = (probabilities >= threshold).astype(int)

    real_mask = labels == 0
    fake_mask = labels == 1
    real_acc = accuracy_score(labels[real_mask], predictions[real_mask]) if real_mask.sum() > 0 else float("nan")
    fake_acc = accuracy_score(labels[fake_mask], predictions[fake_mask]) if fake_mask.sum() > 0 else float("nan")

    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "real_accuracy": real_acc,
        "fake_accuracy": fake_acc,
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "auc": roc_auc_score(labels, probabilities),
        "ap": average_precision_score(labels, probabilities),
    }
    return metrics
