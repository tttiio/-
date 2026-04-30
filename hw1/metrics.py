from __future__ import annotations

import numpy as np


def accuracy_score(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(np.mean(labels == predictions))


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, predicted_label in zip(labels, predictions):
        matrix[int(true_label), int(predicted_label)] += 1
    return matrix


def print_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
) -> None:
    max_name = max(len(name) for name in class_names)
    header = " " * (max_name + 2) + "  ".join(f"{name:>{max_name}}" for name in class_names)
    print(header)
    for row_idx, name in enumerate(class_names):
        row_values = "  ".join(f"{int(matrix[row_idx, col_idx]):>{max_name}}" for col_idx in range(len(class_names)))
        print(f"{name:>{max_name}}  {row_values}")
