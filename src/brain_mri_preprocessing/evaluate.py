"""Predictions and metrics (used every epoch on validation, and once on test in Phase 9)."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader

from brain_mri_preprocessing.predictor import CLASSES


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device, amp: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities (N, C), true labels (N,)) for every image in ``loader``."""
    model.eval()
    probs, labels = [], []
    for images, targets in loader:
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(images.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(targets.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def compute_metrics(probs: np.ndarray, labels: np.ndarray, full: bool = True) -> dict:
    """Loss, accuracy and macro F1 (always); per-class scores, ROC-AUC, confusion matrix (full)."""
    n_classes = probs.shape[1]
    class_ids = list(range(n_classes))
    pred = probs.argmax(axis=1)
    metrics = {
        "loss": float(log_loss(labels, np.clip(probs, 1e-7, 1.0), labels=class_ids)),
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro", labels=class_ids)),
        "n": int(len(labels)),
    }
    if not full:
        return metrics
    prec, rec, f1, support = precision_recall_fscore_support(
        labels, pred, labels=class_ids, zero_division=0
    )
    names = CLASSES if n_classes == len(CLASSES) else [str(i) for i in class_ids]
    metrics["per_class"] = {
        name: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(names)
    }
    try:
        metrics["roc_auc_macro"] = float(
            roc_auc_score(labels, probs, multi_class="ovr", average="macro", labels=class_ids)
        )
    except ValueError:  # a class is missing (tiny smoke tests)
        metrics["roc_auc_macro"] = float("nan")
    metrics["confusion_matrix"] = confusion_matrix(labels, pred, labels=class_ids).tolist()
    return metrics
