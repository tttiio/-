from __future__ import annotations

import json
from math import ceil, sqrt
from pathlib import Path
from typing import Dict, Sequence

import matplotlib
import numpy as np

from .data import EuroSATDataModule
from .model import ThreeLayerMLP

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_curves(history: Dict[str, Sequence[float]], save_path: str | Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["val_accuracy"], label="Val Accuracy", linewidth=2, color="tab:green")
    axes[1].plot(epochs, history["train_accuracy"], label="Train Accuracy", linewidth=2, color="tab:orange")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Curve")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    figure.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: Sequence[str],
    save_path: str | Path,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(np.arange(len(class_names)))
    axis.set_yticks(np.arange(len(class_names)))
    axis.set_xticklabels(class_names, rotation=45, ha="right")
    axis.set_yticklabels(class_names)
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("True Label")
    axis.set_title("Confusion Matrix")

    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            color = "white" if value > threshold else "black"
            axis.text(col, row, str(value), ha="center", va="center", color=color, fontsize=8)

    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def visualize_first_layer_weights(
    model: ThreeLayerMLP,
    image_shape: Sequence[int],
    save_path: str | Path,
    max_neurons: int = 25,
) -> None:
    weight_count = min(max_neurons, model.hidden_dim)
    grid_size = ceil(sqrt(weight_count))
    figure, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    axes_array = np.atleast_1d(axes).reshape(grid_size, grid_size)
    weights = model.W1.T[:weight_count]

    for plot_index, axis in enumerate(axes_array.flatten()):
        axis.axis("off")
        if plot_index >= weight_count:
            continue
        weight_image = weights[plot_index].reshape(image_shape)
        min_value = weight_image.min()
        max_value = weight_image.max()
        normalized = (weight_image - min_value) / (max_value - min_value + 1e-8)
        axis.imshow(normalized)
        axis.set_title(f"Neuron {plot_index}", fontsize=9)

    figure.suptitle("First-Layer Weight Visualization", fontsize=14)
    figure.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def visualize_class_specific_weights(
    model: ThreeLayerMLP,
    class_names: Sequence[str],
    image_shape: Sequence[int],
    save_path: str | Path,
    top_k: int = 4,
) -> None:
    """For each output class, show the top-k hidden neurons with largest W2 weight,
    then visualize the corresponding W1 row as an image.

    This directly answers: "does the weight for 'River' or 'Forest' show
    a clear color / spatial pattern?"
    """
    W2_abs = np.abs(model.W2)  # (hidden_dim, num_classes)
    num_classes = len(class_names)
    figure, axes = plt.subplots(num_classes, top_k, figsize=(3 * top_k, 3 * num_classes))
    if num_classes == 1 or top_k == 1:
        axes = np.atleast_2d(axes)

    for class_idx in range(num_classes):
        neuron_importance = W2_abs[:, class_idx]  # (hidden_dim,)
        top_neurons = np.argsort(neuron_importance)[::-1][:top_k]
        for k_idx, neuron_idx in enumerate(top_neurons):
            ax = axes[class_idx, k_idx]
            weight_image = model.W1[:, neuron_idx].reshape(image_shape)
            vmin, vmax = weight_image.min(), weight_image.max()
            normalized = (weight_image - vmin) / (vmax - vmin + 1e-8)
            ax.imshow(normalized)
            sign = "+" if model.W2[neuron_idx, class_idx] >= 0 else "-"
            ax.set_title(f"N{neuron_idx}({sign})", fontsize=8)
            ax.axis("off")
        # Add class label on the left
        axes[class_idx, 0].set_ylabel(class_names[class_idx], fontsize=10, rotation=0, labelpad=60, ha="right", va="center")

    figure.suptitle("Class-Specific First-Layer Weights (Top Neurons per Class)", fontsize=13)
    figure.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_misclassified_examples(
    data_module: EuroSATDataModule,
    labels: np.ndarray,
    predictions: np.ndarray,
    indices: np.ndarray,
    save_path: str | Path,
    max_examples: int = 16,
) -> None:
    wrong_positions = np.where(labels != predictions)[0]
    if wrong_positions.size == 0:
        figure, axis = plt.subplots(figsize=(6, 3))
        axis.axis("off")
        axis.text(0.5, 0.5, "No misclassified examples.", ha="center", va="center")
        figure.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(figure)
        return

    selected = wrong_positions[:max_examples]
    grid_size = ceil(sqrt(len(selected)))
    figure, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    axes_array = np.atleast_1d(axes).reshape(grid_size, grid_size)

    for axis in axes_array.flatten():
        axis.axis("off")

    for axis, wrong_index in zip(axes_array.flatten(), selected):
        sample_index = int(indices[wrong_index])
        image = data_module.get_raw_image(sample_index)
        true_name = data_module.class_names[int(labels[wrong_index])]
        pred_name = data_module.class_names[int(predictions[wrong_index])]
        axis.imshow(image)
        axis.set_title(f"T:{true_name}\nP:{pred_name}", fontsize=9)
        axis.axis("off")

    figure.suptitle("Misclassified Test Samples", fontsize=14)
    figure.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_misclassified_by_pair(
    data_module: EuroSATDataModule,
    labels: np.ndarray,
    predictions: np.ndarray,
    indices: np.ndarray,
    save_path: str | Path,
    top_pairs: int = 5,
    examples_per_pair: int = 4,
) -> None:
    """Show misclassified images grouped by the most common confusion pairs.

    E.g. a row for Highway->River, a row for Forest->SeaLake, ...
    This makes it easy to discuss WHY they get confused (visual similarity).
    """
    confusion_pairs: Dict[str, List[int]] = {}
    wrong_positions = np.where(labels != predictions)[0]

    for pos in wrong_positions:
        true_name = data_module.class_names[int(labels[pos])]
        pred_name = data_module.class_names[int(predictions[pos])]
        key = f"{true_name} -> {pred_name}"
        confusion_pairs.setdefault(key, []).append(int(pos))

    sorted_pairs = sorted(confusion_pairs.items(), key=lambda item: len(item[1]), reverse=True)[:top_pairs]

    if not sorted_pairs:
        figure, axis = plt.subplots(figsize=(6, 3))
        axis.axis("off")
        axis.text(0.5, 0.5, "No misclassified examples.", ha="center", va="center")
        figure.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(figure)
        return

    figure, axes = plt.subplots(top_pairs, examples_per_pair, figsize=(3 * examples_per_pair, 3 * top_pairs))
    if top_pairs == 1:
        axes = axes[np.newaxis, :]
    if examples_per_pair == 1:
        axes = axes[:, np.newaxis]

    for row_idx, (pair_key, positions) in enumerate(sorted_pairs):
        shown = positions[:examples_per_pair]
        for col_idx in range(examples_per_pair):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(shown):
                pos = shown[col_idx]
                sample_index = int(indices[pos])
                image = data_module.get_raw_image(sample_index)
                ax.imshow(image)
                ax.set_title(f"#{col_idx+1}", fontsize=8)
        axes[row_idx, 0].set_ylabel(pair_key, fontsize=9, rotation=0, labelpad=120, ha="right", va="center")

    figure.suptitle("Misclassified Examples by Confusion Pair", fontsize=13)
    figure.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_error_analysis(
    data_module: EuroSATDataModule,
    labels: np.ndarray,
    predictions: np.ndarray,
    indices: np.ndarray,
    save_path: str | Path,
    top_k: int = 10,
) -> None:
    wrong_positions = np.where(labels != predictions)[0]
    confusion_pairs: Dict[str, int] = {}

    for position in wrong_positions:
        true_name = data_module.class_names[int(labels[position])]
        pred_name = data_module.class_names[int(predictions[position])]
        key = f"{true_name} -> {pred_name}"
        confusion_pairs[key] = confusion_pairs.get(key, 0) + 1

    sorted_pairs = sorted(confusion_pairs.items(), key=lambda item: item[1], reverse=True)
    example_records = []
    for position in wrong_positions[:top_k]:
        sample_index = int(indices[position])
        example_records.append(
            {
                "path": data_module.get_sample_path(sample_index),
                "true_label": data_module.class_names[int(labels[position])],
                "predicted_label": data_module.class_names[int(predictions[position])],
            }
        )

    payload = {
        "num_errors": int(wrong_positions.size),
        "top_confusions": [{"pair": pair, "count": count} for pair, count in sorted_pairs[:top_k]],
        "example_errors": example_records,
    }
    Path(save_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
