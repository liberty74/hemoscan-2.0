"""Shared TensorFlow/Keras training infrastructure for HemoScan classifiers.

The public entry points are intentionally small.  This module owns the
repeatable data contract, disk-backed tf.data cache, transfer-learning model,
callbacks, class weighting, final test evaluation and auditable metadata.

TensorFlow is imported lazily so every training script can show ``--help`` and
validate its directory contract before the heavyweight runtime is loaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KERAS_CHECKPOINT_ROOT = PROJECT_ROOT / "models" / "checkpoints_keras"
KERAS_EVALUATION_ROOT = PROJECT_ROOT / "reports" / "evaluation_keras"
SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png"}
CacheMode = Literal["disk", "memory", "off"]
TargetMode = Literal["classification", "binary_one_hot", "autoencoder"]


@dataclass(frozen=True)
class ClassifierSpec:
    model_number: int
    run_name: str
    data_root: Path
    class_names: tuple[str, ...]
    architecture: Literal[
        "mobilenet_v3_small",
        "mobilenet_v3_large",
        "efficientnet_b0",
        "densenet121",
    ]
    loss_name: Literal[
        "sparse_categorical_crossentropy", "binary_crossentropy"
    ] = "sparse_categorical_crossentropy"
    default_cpu: bool = False
    image_size: int = 128
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-4
    fine_tune_layers: int = 20
    dropout: float = 0.30
    clinical_note: str = "Research use only; predictions require clinical validation."
    data_contract_note: str = ""

    @property
    def checkpoint_dir(self) -> Path:
        return KERAS_CHECKPOINT_ROOT / self.run_name

    @property
    def evaluation_dir(self) -> Path:
        return KERAS_EVALUATION_ROOT / self.run_name


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: int


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def build_classifier_parser(spec: ClassifierSpec) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            f"Train HemoScan Keras model #{spec.model_number}: {spec.run_name}. "
            "The test split is evaluated only after best.keras is selected by val_loss."
        )
    )
    parser.add_argument("--data", type=Path, default=spec.data_root)
    parser.add_argument("--checkpoint-dir", type=Path, default=spec.checkpoint_dir)
    parser.add_argument("--evaluation-dir", type=Path, default=spec.evaluation_dir)
    parser.add_argument("--epochs", type=int, default=spec.epochs)
    parser.add_argument("--batch-size", type=int, default=spec.batch_size)
    parser.add_argument("--image-size", type=int, default=spec.image_size)
    parser.add_argument("--learning-rate", type=float, default=spec.learning_rate)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--fine-tune-layers", type=int, default=spec.fine_tune_layers)
    parser.add_argument("--dropout", type=float, default=spec.dropout)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cache",
        choices=("disk", "memory", "off"),
        default="disk",
        help="Cache decoded uint8 images. Disk is safe for the large WBC dataset.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Disk-cache directory; defaults to .cache/keras/<model_name>.",
    )
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=1024,
        help="Bounded uint8-image shuffle buffer; avoids multi-GB RAM use.",
    )
    parser.add_argument(
        "--initial-weights",
        choices=("imagenet", "none"),
        default="imagenet",
    )
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument(
        "--cpu",
        action=argparse.BooleanOptionalAction,
        default=spec.default_cpu,
        help=(
            "Force CPU execution. Use --no-cpu to require GPU when a model defaults "
            "to CPU."
        ),
    )
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def validate_classifier_args(args: argparse.Namespace) -> None:
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise SystemExit("--epochs, --batch-size and --patience must be positive.")
    if args.image_size < 32:
        raise SystemExit("--image-size must be at least 32 for Keras Applications.")
    if args.learning_rate <= 0:
        raise SystemExit("--learning-rate must be positive.")
    if args.fine_tune_layers < 0:
        raise SystemExit("--fine-tune-layers cannot be negative.")
    if not 0 <= args.dropout < 1:
        raise SystemExit("--dropout must be in [0, 1).")
    if args.gpu_index < 0 or args.shuffle_buffer < 1:
        raise SystemExit("--gpu-index cannot be negative; --shuffle-buffer must be positive.")


def import_tensorflow(force_cpu: bool = False) -> tuple[Any, Any]:
    if force_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
    try:
        import tensorflow as tf  # type: ignore
    except (ImportError, OSError) as error:
        raise SystemExit(
            "TensorFlow could not be imported. For GPU training on Windows use WSL2 "
            "and install tensorflow[and-cuda]; native Windows CUDA support ended at "
            "TensorFlow 2.10. Original error: "
            f"{error}"
        ) from error
    return tf, tf.keras


def configure_tensorflow(
    tf: Any,
    keras: Any,
    *,
    force_cpu: bool,
    gpu_index: int,
    mixed_precision: bool,
    seed: int,
) -> dict[str, Any]:
    physical_gpus = tf.config.list_physical_devices("GPU")
    selected_gpu = None
    if not force_cpu:
        if not physical_gpus:
            raise SystemExit(
                "No TensorFlow GPU is visible. Use WSL2, verify the NVIDIA driver, "
                "and run tf.config.list_physical_devices('GPU'); use --cpu only "
                "when CPU training is intentional."
            )
        if gpu_index >= len(physical_gpus):
            raise SystemExit(
                f"--gpu-index {gpu_index} is unavailable; detected {len(physical_gpus)} GPU(s)."
            )
        selected_gpu = physical_gpus[gpu_index]
        tf.config.set_visible_devices(selected_gpu, "GPU")
        tf.config.experimental.set_memory_growth(selected_gpu, True)
    if mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")
    else:
        keras.mixed_precision.set_global_policy("float32")
    keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
        deterministic_ops = True
    except (AttributeError, RuntimeError):
        deterministic_ops = False
    return {
        "tensorflow_version": str(tf.__version__),
        "keras_version": str(getattr(keras, "__version__", "bundled-with-tensorflow")),
        "physical_gpus": [device.name for device in physical_gpus],
        "selected_gpu": selected_gpu.name if selected_gpu is not None else None,
        "mixed_precision_policy": str(keras.mixed_precision.global_policy().name),
        "deterministic_ops": deterministic_ops,
    }


def collect_classification_records(
    data_root: Path,
    class_names: Sequence[str],
    data_contract_note: str = "",
) -> dict[str, list[ImageRecord]]:
    data_root = data_root.expanduser().resolve()
    if not data_root.is_dir():
        note = f"\n{data_contract_note}" if data_contract_note else ""
        raise SystemExit(f"Prepared dataset directory was not found: {data_root}{note}")
    expected = set(class_names)
    records_by_split: dict[str, list[ImageRecord]] = {}
    all_paths: set[Path] = set()
    for split in SPLITS:
        split_dir = data_root / split
        if not split_dir.is_dir():
            raise SystemExit(f"Prepared split directory was not found: {split_dir}")
        present = {path.name for path in split_dir.iterdir() if path.is_dir()}
        if present != expected:
            note = f"\n{data_contract_note}" if data_contract_note else ""
            raise SystemExit(
                f"Class contract mismatch in {split_dir}. Present={sorted(present)}, "
                f"expected in fixed order={list(class_names)}.{note}"
            )
        split_records: list[ImageRecord] = []
        for label, class_name in enumerate(class_names):
            class_dir = split_dir / class_name
            paths = sorted(
                (
                    path.resolve()
                    for path in class_dir.rglob("*")
                    if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
                ),
                key=lambda path: path.as_posix().casefold(),
            )
            if not paths:
                raise SystemExit(f"No supported images found in {class_dir}")
            for path in paths:
                if path in all_paths:
                    raise SystemExit(f"The same file path appears in multiple splits: {path}")
                all_paths.add(path)
                split_records.append(ImageRecord(path=path, label=label))
        records_by_split[split] = split_records
    return records_by_split


def collect_reference_records(data_root: Path) -> dict[str, list[ImageRecord]]:
    data_root = data_root.expanduser().resolve()
    records: dict[str, list[ImageRecord]] = {}
    for split in SPLITS:
        class_dir = data_root / split / "reference"
        if not class_dir.is_dir():
            raise SystemExit(
                "Prepared one-class platelet directory was not found: "
                f"{class_dir}. Expected train/val/test/reference."
            )
        paths = sorted(
            (
                path.resolve()
                for path in class_dir.rglob("*")
                if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
            ),
            key=lambda path: path.as_posix().casefold(),
        )
        if not paths:
            raise SystemExit(f"No supported images found in {class_dir}")
        records[split] = [ImageRecord(path=path, label=0) for path in paths]
    return records


def class_counts(
    records: Sequence[ImageRecord], class_names: Sequence[str]
) -> dict[str, int]:
    counts = Counter(record.label for record in records)
    return {name: int(counts[index]) for index, name in enumerate(class_names)}


def balanced_class_weights(
    records: Sequence[ImageRecord], class_names: Sequence[str]
) -> tuple[dict[int, float], dict[str, float]]:
    counts = Counter(record.label for record in records)
    total = len(records)
    number_of_classes = len(class_names)
    if set(counts) != set(range(number_of_classes)):
        raise SystemExit(f"Training records do not cover all class indices: {counts}")
    by_index = {
        index: total / (number_of_classes * counts[index])
        for index in range(number_of_classes)
    }
    by_name = {name: by_index[index] for index, name in enumerate(class_names)}
    return by_index, by_name


def prepare_output_directories(
    checkpoint_dir: Path,
    evaluation_dir: Path,
    *,
    overwrite: bool,
) -> tuple[Path, Path]:
    requested = (
        (checkpoint_dir.expanduser().resolve(), KERAS_CHECKPOINT_ROOT.resolve()),
        (evaluation_dir.expanduser().resolve(), KERAS_EVALUATION_ROOT.resolve()),
    )
    for path, root in requested:
        root.mkdir(parents=True, exist_ok=True)
        if path == root or not path.is_relative_to(root):
            raise SystemExit(f"Managed output must be a child of {root}: {path}")
        if path.exists() and any(path.iterdir()) and not overwrite:
            raise SystemExit(f"Output directory is not empty: {path}\nUse --overwrite to replace it.")
    for path, _ in requested:
        if path.exists() and overwrite:
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    return requested[0][0], requested[1][0]


def _cache_fingerprint(
    records: Sequence[ImageRecord], image_size: int, split: str
) -> str:
    digest = hashlib.sha256(f"{split}|{image_size}|rgb-uint8-v1".encode("utf-8"))
    for record in records:
        stat = record.path.stat()
        digest.update(str(record.path).encode("utf-8"))
        digest.update(f"|{record.label}|{stat.st_size}|{stat.st_mtime_ns}".encode("ascii"))
    return digest.hexdigest()[:16]


def build_tf_dataset(
    tf: Any,
    records: Sequence[ImageRecord],
    *,
    split: str,
    image_size: int,
    batch_size: int,
    training: bool,
    seed: int,
    cache_mode: CacheMode,
    cache_dir: Path,
    shuffle_buffer: int,
    target_mode: TargetMode,
) -> tuple[Any, str | None]:
    if not records:
        raise SystemExit(f"Cannot build an empty tf.data dataset for split {split!r}.")
    paths = [str(record.path) for record in records]
    labels = [record.label for record in records]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    options = tf.data.Options()
    options.experimental_deterministic = True
    dataset = dataset.with_options(options)

    def decode_and_resize(path: Any, label: Any) -> tuple[Any, Any]:
        encoded = tf.io.read_file(path)
        image = tf.io.decode_image(encoded, channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(
            image,
            (image_size, image_size),
            method="bilinear",
            antialias=True,
        )
        image = tf.cast(tf.clip_by_value(tf.round(image), 0.0, 255.0), tf.uint8)
        return image, tf.cast(label, tf.int32)

    dataset = dataset.map(
        decode_and_resize,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    cache_reference: str | None = None
    if cache_mode == "memory":
        dataset = dataset.cache()
        cache_reference = "memory"
    elif cache_mode == "disk":
        cache_dir.mkdir(parents=True, exist_ok=True)
        fingerprint = _cache_fingerprint(records, image_size, split)
        cache_path = cache_dir / f"{split}_{fingerprint}.cache"
        dataset = dataset.cache(str(cache_path))
        cache_reference = str(cache_path)
    if training:
        bounded_buffer = min(len(records), max(batch_size * 4, shuffle_buffer))
        dataset = dataset.shuffle(
            bounded_buffer,
            seed=seed,
            reshuffle_each_iteration=True,
        )
    dataset = dataset.batch(batch_size, drop_remainder=False)

    if target_mode == "classification":
        dataset = dataset.map(
            lambda images, labels_: (tf.cast(images, tf.float32), labels_),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=True,
        )
    elif target_mode == "binary_one_hot":
        dataset = dataset.map(
            lambda images, labels_: (
                tf.cast(images, tf.float32),
                tf.one_hot(labels_, depth=2, dtype=tf.float32),
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=True,
        )
    else:
        def autoencoder_pair(images: Any, _labels: Any) -> tuple[Any, Any]:
            scaled = tf.cast(images, tf.float32) / 255.0
            return scaled, scaled

        dataset = dataset.map(
            autoencoder_pair,
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=True,
        )
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset, cache_reference


def build_classifier_model(
    tf: Any,
    keras: Any,
    spec: ClassifierSpec,
    *,
    image_size: int,
    dropout: float,
    fine_tune_layers: int,
    initial_weights: str,
    seed: int,
) -> tuple[Any, Any, dict[str, Any]]:
    weights = "imagenet" if initial_weights == "imagenet" else None
    augmentation = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal_and_vertical", seed=seed),
            keras.layers.RandomRotation(
                0.08,
                fill_mode="reflect",
                seed=seed + 1,
            ),
        ],
        name="training_augmentation",
    )
    input_shape = (image_size, image_size, 3)
    preprocessing_contract: dict[str, Any]
    if spec.architecture in ("mobilenet_v3_small", "mobilenet_v3_large"):
        mobilenet_factory = (
            keras.applications.MobileNetV3Small
            if spec.architecture == "mobilenet_v3_small"
            else keras.applications.MobileNetV3Large
        )
        backbone = mobilenet_factory(
            include_top=False,
            weights=weights,
            input_shape=input_shape,
            pooling="avg",
            include_preprocessing=True,
        )
        preprocessor = None
        preprocessing_contract = {
            "input_dtype": "float32",
            "input_range": [0.0, 255.0],
            "implementation": (
                f"{spec.architecture} include_preprocessing=True"
            ),
        }
    elif spec.architecture == "efficientnet_b0":
        backbone = keras.applications.EfficientNetB0(
            include_top=False,
            weights=weights,
            input_shape=input_shape,
            pooling="avg",
        )
        preprocessor = None
        preprocessing_contract = {
            "input_dtype": "float32",
            "input_range": [0.0, 255.0],
            "implementation": "EfficientNetB0 built-in Rescaling",
        }
    elif spec.architecture == "densenet121":
        backbone = keras.applications.DenseNet121(
            include_top=False,
            weights=weights,
            input_shape=input_shape,
            pooling="avg",
        )
        preprocessor = keras.Sequential(
            [
                keras.layers.Rescaling(1.0 / 255.0),
                keras.layers.Normalization(
                    axis=-1,
                    mean=[0.485, 0.456, 0.406],
                    variance=[0.229**2, 0.224**2, 0.225**2],
                ),
            ],
            name="densenet_imagenet_preprocessing",
        )
        preprocessing_contract = {
            "input_dtype": "float32",
            "input_range": [0.0, 255.0],
            "implementation": "Rescaling(1/255)+ImageNet RGB mean/std",
        }
    else:  # pragma: no cover - protected by ClassifierSpec typing
        raise ValueError(f"Unsupported architecture: {spec.architecture}")

    if weights is None:
        backbone.trainable = True
        trainable_policy = "all backbone layers trainable (random initialization)"
    elif fine_tune_layers == 0:
        backbone.trainable = False
        trainable_policy = "ImageNet backbone frozen"
    else:
        backbone.trainable = True
        boundary = max(0, len(backbone.layers) - fine_tune_layers)
        for index, layer in enumerate(backbone.layers):
            layer.trainable = index >= boundary and not isinstance(
                layer, keras.layers.BatchNormalization
            )
        trainable_policy = (
            f"last {fine_tune_layers} backbone layers eligible; BatchNormalization frozen"
        )

    inputs = keras.Input(shape=input_shape, dtype=tf.float32, name="image")
    x = augmentation(inputs)
    if preprocessor is not None:
        x = preprocessor(x)
    x = backbone(x) if weights is None else backbone(x, training=False)
    x = keras.layers.Dropout(dropout, seed=seed + 2, name="head_dropout")(x)
    outputs = keras.layers.Dense(
        len(spec.class_names),
        activation="softmax",
        dtype="float32",
        name="probabilities",
    )(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name=spec.run_name)
    model_metadata = {
        "architecture": spec.architecture,
        "initial_weights": initial_weights,
        "trainable_policy": trainable_policy,
        "backbone_layer_count": len(backbone.layers),
        "trainable_parameter_count": int(
            sum(np.prod(variable.shape) for variable in model.trainable_weights)
        ),
        "non_trainable_parameter_count": int(
            sum(np.prod(variable.shape) for variable in model.non_trainable_weights)
        ),
        "preprocessing": preprocessing_contract,
    }
    return model, backbone, model_metadata


def classification_metrics(
    true_labels: Sequence[int],
    predicted_labels: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    truth = np.asarray(true_labels, dtype=np.int64)
    predictions = np.asarray(predicted_labels, dtype=np.int64)
    number_of_classes = len(class_names)
    matrix = np.zeros((number_of_classes, number_of_classes), dtype=np.int64)
    np.add.at(matrix, (truth, predictions), 1)
    per_class: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(class_names):
        true_positive = int(matrix[index, index])
        false_positive = int(matrix[:, index].sum() - true_positive)
        false_negative = int(matrix[index, :].sum() - true_positive)
        support = int(matrix[index, :].sum())
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    accuracy = float(np.trace(matrix) / matrix.sum()) if matrix.sum() else 0.0
    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(
            np.mean([metrics["recall"] for metrics in per_class.values()])
        ),
        "macro_precision": float(
            np.mean([metrics["precision"] for metrics in per_class.values()])
        ),
        "macro_recall": float(
            np.mean([metrics["recall"] for metrics in per_class.values()])
        ),
        "macro_f1": float(np.mean([metrics["f1"] for metrics in per_class.values()])),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def validation_macro_f1_callback(
    keras: Any,
    validation_dataset: Any,
    validation_labels: Sequence[int],
    class_names: Sequence[str],
) -> Any:
    class ValidationMacroF1(keras.callbacks.Callback):
        def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
            probabilities = self.model.predict(validation_dataset, verbose=0)
            predicted = np.argmax(probabilities, axis=1)
            score = classification_metrics(
                validation_labels, predicted, class_names
            )["macro_f1"]
            if logs is not None:
                logs["val_macro_f1"] = score
            print(f" — val_macro_f1: {score:.4f}", flush=True)

    return ValidationMacroF1()


def write_confusion_matrix(
    path: Path, matrix: np.ndarray, class_names: Sequence[str]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true\\predicted", *class_names])
        for name, row in zip(class_names, matrix.tolist(), strict=True):
            writer.writerow([name, *row])


def write_predictions(
    path: Path,
    records: Sequence[ImageRecord],
    probabilities: np.ndarray,
    class_names: Sequence[str],
) -> None:
    predicted = np.argmax(probabilities, axis=1)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "path",
                "true_index",
                "true_class",
                "predicted_index",
                "predicted_class",
                "confidence",
                *[f"p_{name}" for name in class_names],
            ]
        )
        for record, predicted_index, row in zip(
            records, predicted.tolist(), probabilities.tolist(), strict=True
        ):
            writer.writerow(
                [
                    str(record.path),
                    record.label,
                    class_names[record.label],
                    predicted_index,
                    class_names[predicted_index],
                    max(row),
                    *row,
                ]
            )


def run_classifier_cli(spec: ClassifierSpec) -> int:
    parser = build_classifier_parser(spec)
    args = parser.parse_args()
    validate_classifier_args(args)
    if spec.loss_name == "binary_crossentropy" and len(spec.class_names) != 2:
        raise SystemExit(
            "binary_crossentropy mode requires exactly two ordered class names."
        )
    data_root = args.data.expanduser().resolve()
    records_by_split = collect_classification_records(
        data_root,
        spec.class_names,
        spec.data_contract_note,
    )
    class_weight_by_index, class_weight_by_name = balanced_class_weights(
        records_by_split["train"], spec.class_names
    )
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
        else PROJECT_ROOT / ".cache" / "keras" / spec.run_name
    )
    datasets: dict[str, Any] = {}
    cache_references: dict[str, str | None] = {}
    target_mode: TargetMode = (
        "binary_one_hot"
        if spec.loss_name == "binary_crossentropy"
        else "classification"
    )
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
            target_mode=target_mode,
        )
    model, _backbone, model_metadata = build_classifier_model(
        tf,
        keras,
        spec,
        image_size=args.image_size,
        dropout=args.dropout,
        fine_tune_layers=args.fine_tune_layers,
        initial_weights=args.initial_weights,
        seed=args.seed,
    )
    if spec.loss_name == "binary_crossentropy":
        loss = keras.losses.BinaryCrossentropy()
        metrics = [keras.metrics.CategoricalAccuracy(name="accuracy")]
    else:
        loss = keras.losses.SparseCategoricalCrossentropy()
        metrics = [keras.metrics.SparseCategoricalAccuracy(name="accuracy")]
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=loss,
        metrics=metrics,
    )
    best_path = checkpoint_dir / "best.keras"
    history_csv = evaluation_dir / "history.csv"
    validation_labels = [record.label for record in records_by_split["val"]]
    callbacks = [
        validation_macro_f1_callback(
            keras,
            datasets["val"],
            validation_labels,
            spec.class_names,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=best_path,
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
        keras.callbacks.CSVLogger(history_csv, append=False),
        keras.callbacks.TerminateOnNaN(),
    ]
    split_counts = {
        split: class_counts(records_by_split[split], spec.class_names)
        for split in SPLITS
    }
    print(f"TensorFlow runtime: {runtime}", flush=True)
    print(f"Data: {data_root}", flush=True)
    print(f"Classes: {list(spec.class_names)}", flush=True)
    print(f"Split class counts: {split_counts}", flush=True)
    print(f"Class weights: {class_weight_by_name}", flush=True)
    history = model.fit(
        datasets["train"],
        validation_data=datasets["val"],
        epochs=args.epochs,
        class_weight=class_weight_by_index,
        callbacks=callbacks,
        verbose=1,
    )
    if not best_path.is_file():
        raise RuntimeError(f"ModelCheckpoint did not create {best_path}")
    best_model = keras.models.load_model(best_path)
    test_evaluation = best_model.evaluate(
        datasets["test"], verbose=1, return_dict=True
    )
    test_probabilities = np.asarray(
        best_model.predict(datasets["test"], verbose=1), dtype=np.float64
    )
    test_truth = [record.label for record in records_by_split["test"]]
    test_predictions = np.argmax(test_probabilities, axis=1)
    test_metrics = classification_metrics(
        test_truth,
        test_predictions,
        spec.class_names,
    )
    val_losses = [float(value) for value in history.history.get("val_loss", [])]
    best_epoch = int(np.argmin(val_losses) + 1) if val_losses else None
    manifest_path = data_root / "dataset_manifest.json"
    manifest_sha256 = sha256_file(manifest_path) if manifest_path.is_file() else None
    metadata = {
        "schema_version": "1.0.0",
        "research_only": True,
        "model_number": spec.model_number,
        "run_name": spec.run_name,
        "architecture": model_metadata,
        "class_names": list(spec.class_names),
        "class_to_index": {
            name: index for index, name in enumerate(spec.class_names)
        },
        "output_contract": {
            "units": len(spec.class_names),
            "activation": "softmax",
            "loss": spec.loss_name,
            "label_encoding": (
                "one_hot" if spec.loss_name == "binary_crossentropy" else "integer"
            ),
        },
        "image_size": args.image_size,
        "data_root": str(data_root),
        "dataset_manifest": str(manifest_path) if manifest_path.is_file() else None,
        "dataset_manifest_sha256": manifest_sha256,
        "split_class_counts": split_counts,
        "training_class_weights": class_weight_by_name,
        "runtime": runtime,
        "training": {
            "epochs_requested": args.epochs,
            "epochs_completed": len(history.history.get("loss", [])),
            "best_epoch_by_val_loss": best_epoch,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "patience": args.patience,
            "fine_tune_layers": args.fine_tune_layers,
            "dropout": args.dropout,
            "seed": args.seed,
            "cache_mode": args.cache,
            "cache_references": cache_references,
        },
        "checkpoint": {
            "path": str(best_path),
            "sha256": sha256_file(best_path),
            "selection_metric": "val_loss",
            "selection_mode": "min",
        },
        "test": {
            "keras_evaluate": test_evaluation,
            "classification": test_metrics,
        },
        "clinical_note": spec.clinical_note,
    }
    write_json(checkpoint_dir / "metadata.json", metadata)
    write_json(evaluation_dir / "evaluation.json", metadata)
    write_json(evaluation_dir / "history.json", history.history)
    write_confusion_matrix(
        evaluation_dir / "test_confusion_matrix.csv",
        np.asarray(test_metrics["confusion_matrix"]),
        spec.class_names,
    )
    write_predictions(
        evaluation_dir / "test_predictions.csv",
        records_by_split["test"],
        test_probabilities,
        spec.class_names,
    )
    summary_lines: list[str] = []
    best_model.summary(print_fn=summary_lines.append)
    (evaluation_dir / "model_summary.txt").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )
    print(f"Best model: {best_path}", flush=True)
    print(
        f"Test accuracy={test_metrics['accuracy']:.4f}; "
        f"macro-F1={test_metrics['macro_f1']:.4f}",
        flush=True,
    )
    print(f"Evaluation report: {evaluation_dir / 'evaluation.json'}", flush=True)
    return 0


__all__ = [
    "ClassifierSpec",
    "ImageRecord",
    "KERAS_CHECKPOINT_ROOT",
    "KERAS_EVALUATION_ROOT",
    "PROJECT_ROOT",
    "SPLITS",
    "build_tf_dataset",
    "collect_reference_records",
    "configure_tensorflow",
    "import_tensorflow",
    "prepare_output_directories",
    "run_classifier_cli",
    "sha256_file",
    "write_json",
]


if __name__ == "__main__":
    print(
        "keras_training_common.py is a library; run train_*_keras.py instead.",
        file=sys.stderr,
    )
    raise SystemExit(2)
