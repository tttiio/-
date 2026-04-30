from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from hw1.data import EuroSATDataModule
from hw1.metrics import print_confusion_matrix
from hw1.model import ThreeLayerMLP
from hw1.trainer import RunConfig, evaluate_model, hyperparameter_search, train_model
from hw1.visualization import (
    plot_confusion_matrix,
    plot_misclassified_by_pair,
    plot_misclassified_examples,
    plot_training_curves,
    save_error_analysis,
    visualize_class_specific_weights,
    visualize_first_layer_weights,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HW1: NumPy MLP for EuroSAT land-cover classification.")
    parser.add_argument("--data-root", type=str, default="EuroSAT_RGB")
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--search-epochs", type=int, default=10)
    parser.add_argument("--final-epochs", type=int, default=50)
    parser.add_argument("--subset-per-class", type=int, default=None)
    parser.add_argument("--no-cache-images", action="store_true")
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--search-mode", choices=["grid", "random"], default="grid")
    parser.add_argument("--max-trials", type=int, default=None)

    parser.add_argument("--hidden-dims", nargs="+", type=int, default=[128, 256, 512])
    parser.add_argument("--activations", nargs="+", default=["relu", "tanh"])
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[0.001, 0.005, 0.01, 0.05])
    parser.add_argument("--lr-decays", nargs="+", type=float, default=[0.0, 0.01, 0.1])
    parser.add_argument("--weight-decays", nargs="+", type=float, default=[1e-4, 5e-4, 1e-3])

    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--activation", choices=["relu", "sigmoid", "tanh"], default="relu")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--lr-decay", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0, help="Max gradient norm for clipping (0 to disable)")

    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--load-weights", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    data_module = EuroSATDataModule(
        root=args.data_root,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        cache_images=not args.no_cache_images,
        subset_per_class=args.subset_per_class,
    )
    data_module.prepare()

    summary = {
        "dataset": data_module.summary(),
    }

    if args.eval_only:
        if args.load_weights is None:
            raise ValueError("--eval-only requires --load-weights")
        model = ThreeLayerMLP.load(
            path=args.load_weights,
            input_dim=data_module.num_features,
            hidden_dim=args.hidden_dim,
            num_classes=data_module.num_classes,
            activation=args.activation,
        )
        best_config = RunConfig(
            hidden_dim=args.hidden_dim,
            activation=args.activation,
            learning_rate=args.learning_rate,
            lr_decay=args.lr_decay,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            epochs=0,
            seed=args.seed,
            grad_clip=args.grad_clip,
        )
        training_info = {"history": {}}
        search_results = []
        summary["search_enabled"] = False
    else:
        if args.skip_search:
            best_config = RunConfig(
                hidden_dim=args.hidden_dim,
                activation=args.activation,
                learning_rate=args.learning_rate,
                lr_decay=args.lr_decay,
                weight_decay=args.weight_decay,
                batch_size=args.batch_size,
                epochs=args.final_epochs,
                seed=args.seed,
                grad_clip=args.grad_clip,
            )
            search_results = []
            summary["search_enabled"] = False
        else:
            search_config, search_results = hyperparameter_search(
                data_module=data_module,
                output_dir=run_dir,
                hidden_dims=args.hidden_dims,
                activations=args.activations,
                learning_rates=args.learning_rates,
                lr_decays=args.lr_decays,
                weight_decays=args.weight_decays,
                batch_size=args.batch_size,
                epochs=args.search_epochs,
                seed=args.seed,
                mode=args.search_mode,
                max_trials=args.max_trials,
                grad_clip=args.grad_clip,
            )
            best_config = replace(search_config, epochs=args.final_epochs)
            summary["search_enabled"] = True

        model, training_info = train_model(
            data_module=data_module,
            config=best_config,
            output_dir=run_dir,
            run_name="final_train",
        )

    test_metrics = evaluate_model(model, data_module, "test", best_config.batch_size)

    assets_dir = run_dir / "artifacts"
    assets_dir.mkdir(parents=True, exist_ok=True)

    if training_info.get("history"):
        plot_training_curves(training_info["history"], assets_dir / "training_curves.png")
    plot_confusion_matrix(test_metrics["confusion_matrix"], data_module.class_names, assets_dir / "confusion_matrix.png")
    visualize_first_layer_weights(model, data_module.image_shape, assets_dir / "first_layer_weights.png")
    visualize_class_specific_weights(model, data_module.class_names, data_module.image_shape, assets_dir / "class_specific_weights.png")
    plot_misclassified_examples(
        data_module=data_module,
        labels=test_metrics["labels"],
        predictions=test_metrics["predictions"],
        indices=test_metrics["indices"],
        save_path=assets_dir / "misclassified_examples.png",
    )
    plot_misclassified_by_pair(
        data_module=data_module,
        labels=test_metrics["labels"],
        predictions=test_metrics["predictions"],
        indices=test_metrics["indices"],
        save_path=assets_dir / "misclassified_by_pair.png",
    )
    save_error_analysis(
        data_module=data_module,
        labels=test_metrics["labels"],
        predictions=test_metrics["predictions"],
        indices=test_metrics["indices"],
        save_path=assets_dir / "error_analysis.json",
    )

    print("\nConfusion Matrix:")
    print_confusion_matrix(test_metrics["confusion_matrix"], data_module.class_names)

    summary.update(
        {
            "best_config": asdict(best_config),
            "search_results": search_results,
            "training": training_info,
            "test": {
                "accuracy": float(test_metrics["accuracy"]),
                "loss": float(test_metrics["loss"]),
                "confusion_matrix": test_metrics["confusion_matrix"].tolist(),
            },
            "artifacts_dir": str(assets_dir),
        }
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nRun directory: {run_dir}")
    print(f"Best config: {asdict(best_config)}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test loss: {test_metrics['loss']:.4f}")


if __name__ == "__main__":
    main()
