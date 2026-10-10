"""Train Keras model #14: one-class platelet reference autoencoder."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    from .keras_training_common import (
        KERAS_CHECKPOINT_ROOT,
        KERAS_EVALUATION_ROOT,
        PROJECT_ROOT,
        SPLITS,
        build_tf_dataset,
        collect_reference_records,
        configure_tensorflow,
        import_tensorflow,
        prepare_output_directories,
        sha256_file,
        write_json,
    )
except ImportError:
    from keras_training_common import (
        KERAS_CHECKPOINT_ROOT,
        KERAS_EVALUATION_ROOT,
        PROJECT_ROOT,
        SPLITS,
        build_tf_dataset,
        collect_reference_records,
        configure_tensorflow,
        import_tensorflow,
        prepare_output_directories,
        sha256_file,
        write_json,
    )


DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "platelets_anomaly"
DEFAULT_CHECKPOINT = KERAS_CHECKPOINT_ROOT / "14_platelet_autoencoder"
DEFAULT_EVALUATION = KERAS_EVALUATION_ROOT / "14_platelet_autoencoder"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a convolutional Keras autoencoder on BCCD platelet reference "
            "crops and calibrate an outlier threshold from validation MSE."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--evaluation-dir", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--threshold-percentile", type=float, default=99.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", choices=("disk", "memory", "off"), default="disk")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--shuffle-buffer", type=int, default=512)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise SystemExit("--epochs, --batch-size and --patience must be positive.")
    if args.image_size < 16 or args.image_size % 16:
        raise SystemExit("--image-size must be at least 16 and divisible by 16.")
    if args.learning_rate <= 0:
        raise SystemExit("--learning-rate must be positive.")
    if not 50.0 <= args.threshold_percentile < 100.0:
        raise SystemExit("--threshold-percentile must be in [50, 100).")
    if args.gpu_index < 0 or args.shuffle_buffer < 1:
        raise SystemExit("--gpu-index cannot be negative; --shuffle-buffer must be positive.")


def build_autoencoder(tf: Any, keras: Any, image_size: int) -> Any:
    inputs = keras.Input(
        shape=(image_size, image_size, 3), dtype=tf.float32, name="platelet_image"
    )
    x = keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu")(inputs)
    x = keras.layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(x)
    x = keras.layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    latent = keras.layers.Conv2D(
        96,
        3,
        strides=2,
        padding="same",
        activation="relu",
        name="latent",
    )(x)
    x = keras.layers.Conv2DTranspose(
        64, 3, strides=2, padding="same", activation="relu"
    )(latent)
    x = keras.layers.Conv2DTranspose(
        32, 3, strides=2, padding="same", activation="relu"
    )(x)
    x = keras.layers.Conv2DTranspose(
        16, 3, strides=2, padding="same", activation="relu"
    )(x)
    outputs = keras.layers.Conv2DTranspose(
        3,
        3,
        strides=2,
        padding="same",
        activation="sigmoid",
        dtype="float32",
        name="reconstruction",
    )(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="14_platelet_autoencoder")


def reconstruction_errors(model: Any, dataset: Any) -> np.ndarray:
    values: list[np.ndarray] = []
    for inputs, _targets in dataset:
        reconstructed = model(inputs, training=False)
        batch_errors = np.asarray(
            ((reconstructed - inputs) ** 2).numpy().mean(axis=(1, 2, 3)),
            dtype=np.float64,
        )
        values.append(batch_errors)
    if not values:
        raise RuntimeError("Cannot calculate reconstruction error for an empty dataset.")
    return np.concatenate(values)


def distribution(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
    }


def validate_reference_contract(
    data_root: Path, records_by_split: dict[str, list[Any]]
) -> None:
    """Reject exact duplicate content and a manifest-reported group leak."""
    hashes: dict[str, tuple[str, Path]] = {}
    for split in SPLITS:
        for record in records_by_split[split]:
            digest = sha256_file(record.path)
            previous = hashes.get(digest)
            if previous is not None:
                raise SystemExit(
                    "Duplicate platelet image content crosses or repeats prepared data: "
                    f"{previous[0]}:{previous[1]} and {split}:{record.path}"
                )
            hashes[digest] = (split, record.path)
    manifest_path = data_root / "dataset_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise SystemExit(f"Cannot read platelet manifest {manifest_path}: {error}") from error
        overlap = manifest.get("source_group_overlap_across_splits")
        if overlap not in (None, 0):
            raise SystemExit(
                f"Platelet manifest reports source-group leakage: {overlap}"
            )


def write_reconstruction_errors(
    path: Path,
    records: Sequence[Any],
    errors: Sequence[float],
    threshold: float,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "reconstruction_mse", "above_threshold"])
        for record, error in zip(records, errors, strict=True):
            writer.writerow([str(record.path), float(error), bool(error > threshold)])


def main() -> int:
    args = build_parser().parse_args()
    validate_args(args)
    data_root = args.data.expanduser().resolve()
    records_by_split = collect_reference_records(data_root)
    validate_reference_contract(data_root, records_by_split)
    tf, keras = import_tensorflow(force_cpu=args.cpu)
    runtime = configure_tensorflow(
        tf,
        keras,
        force_cpu=args.cpu,
        gpu_index=args.gpu_index,
        mixed_precision=args.mixed_precision,
        seed=args.seed,
    )
    checkpoint_dir, evaluation_dir = prepare_output_directories(
        args.checkpoint_dir,
        args.evaluation_dir,
        overwrite=args.overwrite,
    )
    cache_dir = (
        args.cache_dir.expanduser().resolve()
        if args.cache_dir is not None
        else PROJECT_ROOT / ".cache" / "keras" / "14_platelet_autoencoder"
    )
    datasets: dict[str, Any] = {}
    cache_references: dict[str, str | None] = {}
    for split in SPLITS:
        datasets[split], cache_references[split] = build_tf_dataset(
            tf,
            records_by_split[split],
            split=split,
            image_size=args.image_size,
            batch_size=args.batch_size,
            training=split == "train",
            seed=args.seed,
            cache_mode=args.cache,
            cache_dir=cache_dir,
            shuffle_buffer=args.shuffle_buffer,
            target_mode="autoencoder",
        )
    model = build_autoencoder(tf, keras, args.image_size)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=keras.losses.MeanSquaredError(name="mse"),
        metrics=[keras.metrics.MeanSquaredError(name="reconstruction_mse")],
    )
    best_path = checkpoint_dir / "best.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            best_path,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.3,
            patience=max(2, args.patience // 2),
            min_lr=1e-7,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(evaluation_dir / "history.csv", append=False),
        keras.callbacks.TerminateOnNaN(),
    ]
    print(f"TensorFlow runtime: {runtime}", flush=True)
    print(
        "Reference crops: "
        + ", ".join(
            f"{split}={len(records_by_split[split])}" for split in SPLITS
        ),
        flush=True,
    )
    history = model.fit(
        datasets["train"],
        validation_data=datasets["val"],
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )
    if not best_path.is_file():
        raise RuntimeError(f"ModelCheckpoint did not create {best_path}")
    best_model = keras.models.load_model(best_path)
    validation_errors = reconstruction_errors(best_model, datasets["val"])
    test_errors = reconstruction_errors(best_model, datasets["test"])
    threshold = float(
        np.percentile(validation_errors, args.threshold_percentile)
    )
    test_outlier_count = int(np.sum(test_errors > threshold))
    manifest_path = data_root / "dataset_manifest.json"
    reference = "BCCD"
    if manifest_path.is_file():
        reference = json.loads(manifest_path.read_text(encoding="utf-8")).get("reference", reference)
    threshold_report = {
        "schema_version": "1.0.0",
        "score": "per-image mean squared reconstruction error over H,W,C",
        "higher_is_more_outlying": True,
        "value": threshold,
        "percentile": args.threshold_percentile,
        "calibration_count": int(validation_errors.size),
        "calibration_split": "validation reference only",
        "calibration_limitations": (
            "The same validation split selects the checkpoint and estimates the "
            f"threshold ({validation_errors.size} crops); p99 of a single split is "
            "unstable. Use a separate group-wise calibration cohort before deployment."
        ),
        "preprocessing": {
            "image_size": args.image_size,
            "channels": 3,
            "input_range": [0.0, 1.0],
        },
        "interpretation": (
            f"Outlier relative to the platelet reference distribution ({reference}); "
            "not a probability of aggregation and not a clinical abnormality label."
        ),
    }
    val_losses = [float(value) for value in history.history.get("val_loss", [])]
    metadata = {
        "schema_version": "1.0.0",
        "research_only": True,
        "model_number": 14,
        "run_name": "14_platelet_autoencoder",
        "architecture": "convolutional_autoencoder_64x64_v1",
        "data_root": str(data_root),
        "label_semantics": (
            "BCCD supplies only Platelets object labels. 'reference' does not prove "
            "that every crop is clinically normal and contains no aggregate labels."
        ),
        "dataset_manifest_sha256": (
            sha256_file(manifest_path) if manifest_path.is_file() else None
        ),
        "split_counts": {
            split: len(records_by_split[split]) for split in SPLITS
        },
        "runtime": runtime,
        "training": {
            "epochs_requested": args.epochs,
            "epochs_completed": len(history.history.get("loss", [])),
            "best_epoch_by_val_loss": (
                int(np.argmin(val_losses) + 1) if val_losses else None
            ),
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "patience": args.patience,
            "seed": args.seed,
            "cache_mode": args.cache,
            "cache_references": cache_references,
        },
        "checkpoint": {
            "path": str(best_path),
            "sha256": sha256_file(best_path),
            "selection_metric": "val_loss",
        },
        "threshold": threshold_report,
        "validation_reference_errors": distribution(validation_errors),
        "test_reference_errors": distribution(test_errors),
        "test_reference_above_threshold": {
            "count": test_outlier_count,
            "percent": 100.0 * test_outlier_count / len(test_errors),
        },
    }
    write_json(checkpoint_dir / "threshold.json", threshold_report)
    write_json(checkpoint_dir / "metadata.json", metadata)
    write_json(evaluation_dir / "threshold.json", threshold_report)
    write_json(evaluation_dir / "evaluation.json", metadata)
    write_json(evaluation_dir / "history.json", history.history)
    write_reconstruction_errors(
        evaluation_dir / "validation_reconstruction_errors.csv",
        records_by_split["val"],
        validation_errors,
        threshold,
    )
    write_reconstruction_errors(
        evaluation_dir / "test_reconstruction_errors.csv",
        records_by_split["test"],
        test_errors,
        threshold,
    )
    summary_lines: list[str] = []
    best_model.summary(print_fn=summary_lines.append)
    (evaluation_dir / "model_summary.txt").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )
    print(f"Best model: {best_path}", flush=True)
    print(f"Validation p{args.threshold_percentile:g} MSE threshold: {threshold:.8f}")
    print(f"Evaluation report: {evaluation_dir / 'evaluation.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
