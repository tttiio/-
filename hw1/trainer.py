from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .data import EuroSATDataModule
from .metrics import accuracy_score, confusion_matrix
from .model import ThreeLayerMLP


@dataclass
class RunConfig:
    hidden_dim: int
    activation: str
    learning_rate: float
    lr_decay: float
    weight_decay: float
    batch_size: int
    epochs: int
    seed: int = 42
    grad_clip: float = 5.0


def _scheduled_learning_rate(initial_lr: float, lr_decay: float, epoch_index: int) -> float:
    return initial_lr / (1.0 + lr_decay * epoch_index)


def evaluate_model(
    model: ThreeLayerMLP,
    data_module: EuroSATDataModule,
    split: str,
    batch_size: int,
) -> Dict[str, object]:
    losses: List[float] = []
    all_predictions: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_indices: List[np.ndarray] = []

    for batch_x, batch_y, batch_indices in data_module.iter_split(split, batch_size=batch_size, shuffle=False):
        losses.append(model.compute_loss(batch_x, batch_y))
        all_predictions.append(model.predict(batch_x))
        all_labels.append(batch_y)
        all_indices.append(batch_indices)

    predictions = np.concatenate(all_predictions, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    indices = np.concatenate(all_indices, axis=0)
    matrix = confusion_matrix(labels, predictions, data_module.num_classes)

    return {
        "loss": float(np.mean(losses)),
        "accuracy": accuracy_score(labels, predictions),
        "predictions": predictions,
        "labels": labels,
        "indices": indices,
        "confusion_matrix": matrix,
    }


def train_model(
    data_module: EuroSATDataModule,
    config: RunConfig,
    output_dir: str | Path,
    run_name: str,
) -> Tuple[ThreeLayerMLP, Dict[str, object]]:
    if data_module.num_features is None:
        raise RuntimeError("Data module must be prepared before training.")

    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model = ThreeLayerMLP(
        input_dim=data_module.num_features,
        hidden_dim=config.hidden_dim,
        num_classes=data_module.num_classes,
        activation=config.activation,
        seed=config.seed,
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": [],
    }
    best_state: Optional[dict[str, np.ndarray]] = None
    best_metrics: Optional[Dict[str, float]] = None

    for epoch in range(config.epochs):
        current_lr = _scheduled_learning_rate(config.learning_rate, config.lr_decay, epoch)
        history["learning_rate"].append(float(current_lr))
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch_x, batch_y, _ in data_module.iter_split(
            "train",
            batch_size=config.batch_size,
            shuffle=True,
            seed=config.seed + epoch,
        ):
            loss, logits, gradients = model.loss_and_gradients(batch_x, batch_y, config.weight_decay)
            if config.grad_clip > 0:
                gradients = model.clip_gradients(gradients, config.grad_clip)
            model.apply_gradients(gradients, current_lr)
            predictions = np.argmax(logits, axis=1)
            total_loss += loss * batch_x.shape[0]
            total_correct += int(np.sum(predictions == batch_y))
            total_samples += batch_x.shape[0]

        train_loss = total_loss / total_samples
        train_accuracy = total_correct / total_samples
        validation_metrics = evaluate_model(model, data_module, "val", config.batch_size)

        history["train_loss"].append(float(train_loss))
        history["train_accuracy"].append(float(train_accuracy))
        history["val_loss"].append(float(validation_metrics["loss"]))
        history["val_accuracy"].append(float(validation_metrics["accuracy"]))
        print(
            f"[{run_name}] epoch {epoch + 1}/{config.epochs} "
            f"lr={current_lr:.5f} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"val_loss={validation_metrics['loss']:.4f} val_acc={validation_metrics['accuracy']:.4f}"
        )

        is_better = False
        if best_metrics is None:
            is_better = True
        else:
            best_accuracy = best_metrics["accuracy"]
            current_accuracy = float(validation_metrics["accuracy"])
            current_loss = float(validation_metrics["loss"])
            best_loss = best_metrics["loss"]
            is_better = current_accuracy > best_accuracy or (
                np.isclose(current_accuracy, best_accuracy) and current_loss < best_loss
            )

        if is_better:
            best_state = model.state_dict()
            best_metrics = {
                "accuracy": float(validation_metrics["accuracy"]),
                "loss": float(validation_metrics["loss"]),
                "epoch": epoch + 1,
            }
            model.save(str(run_dir / "best_model.npz"))

    if best_state is None or best_metrics is None:
        raise RuntimeError("Training did not produce a valid model.")

    model.load_state_dict(best_state)
    history_path = run_dir / "history.json"
    history_payload = {
        "config": asdict(config),
        "best_val_accuracy": best_metrics["accuracy"],
        "best_val_loss": best_metrics["loss"],
        "best_epoch": best_metrics["epoch"],
        "history": history,
    }
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    return model, {
        "run_dir": str(run_dir),
        "config": asdict(config),
        "history": history,
        "best_val_accuracy": best_metrics["accuracy"],
        "best_val_loss": best_metrics["loss"],
        "best_epoch": best_metrics["epoch"],
        "weights_path": str(run_dir / "best_model.npz"),
    }


def _build_search_configs(
    hidden_dims: Iterable[int],
    activations: Iterable[str],
    learning_rates: Iterable[float],
    lr_decays: Iterable[float],
    weight_decays: Iterable[float],
    batch_size: int,
    epochs: int,
    seed: int,
    mode: str,
    max_trials: Optional[int],
    grad_clip: float = 5.0,
) -> List[RunConfig]:
    candidates = [
        RunConfig(
            hidden_dim=hidden_dim,
            activation=activation,
            learning_rate=learning_rate,
            lr_decay=lr_decay,
            weight_decay=weight_decay,
            batch_size=batch_size,
            epochs=epochs,
            seed=seed,
            grad_clip=grad_clip,
        )
        for hidden_dim, activation, learning_rate, lr_decay, weight_decay in product(
            hidden_dims,
            activations,
            learning_rates,
            lr_decays,
            weight_decays,
        )
    ]
    if mode == "random":
        rng = np.random.default_rng(seed)
        rng.shuffle(candidates)
    if max_trials is not None:
        candidates = candidates[:max_trials]
    return candidates


def hyperparameter_search(
    data_module: EuroSATDataModule,
    output_dir: str | Path,
    hidden_dims: Iterable[int],
    activations: Iterable[str],
    learning_rates: Iterable[float],
    lr_decays: Iterable[float],
    weight_decays: Iterable[float],
    batch_size: int,
    epochs: int,
    seed: int,
    mode: str = "grid",
    max_trials: Optional[int] = None,
    grad_clip: float = 5.0,
) -> Tuple[RunConfig, List[Dict[str, object]]]:
    search_dir = Path(output_dir) / "search"
    search_dir.mkdir(parents=True, exist_ok=True)

    candidates = _build_search_configs(
        hidden_dims=hidden_dims,
        activations=activations,
        learning_rates=learning_rates,
        lr_decays=lr_decays,
        weight_decays=weight_decays,
        batch_size=batch_size,
        epochs=epochs,
        seed=seed,
        mode=mode,
        max_trials=max_trials,
        grad_clip=grad_clip,
    )
    if not candidates:
        raise ValueError("Search space is empty.")

    results: List[Dict[str, object]] = []
    best_result: Optional[Dict[str, object]] = None
    best_config: Optional[RunConfig] = None

    for index, config in enumerate(candidates, start=1):
        run_name = f"trial_{index:03d}"
        print(f"[search] starting {run_name}: {asdict(config)}")
        _, info = train_model(data_module, config, search_dir, run_name)
        result = {
            "trial": index,
            "run_name": run_name,
            "config": asdict(config),
            "best_val_accuracy": info["best_val_accuracy"],
            "best_val_loss": info["best_val_loss"],
            "best_epoch": info["best_epoch"],
            "weights_path": info["weights_path"],
        }
        results.append(result)
        if best_result is None:
            best_result = result
            best_config = config
            continue
        better_accuracy = result["best_val_accuracy"] > best_result["best_val_accuracy"]
        better_loss = (
            np.isclose(result["best_val_accuracy"], best_result["best_val_accuracy"])
            and result["best_val_loss"] < best_result["best_val_loss"]
        )
        if better_accuracy or better_loss:
            best_result = result
            best_config = config

    payload = {
        "mode": mode,
        "total_trials": len(results),
        "best_config": asdict(best_config),
        "results": results,
    }
    (search_dir / "search_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return best_config, results
