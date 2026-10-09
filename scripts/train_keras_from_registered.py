"""Train a Keras twin from a registered Keras model's backbone (no weight downloads).

    python scripts/train_keras_from_registered.py \
        --source models/checkpoints_keras/13_wbc_formula_mobilenetv3_large/best.keras \
        --data data/processed/wbc_crops/ku --out models/checkpoints_keras/candidates/13_formula_crops \
        --classes Basophil,Eosinophil,Lymphocyte,Monocyte,Neutrophil

The Twin Brain needs its second opinion from another framework. The registered
Keras models already hold an ImageNet-initialised MobileNetV3-Large trained on
blood cells; this script keeps that backbone, puts a new head on it and trains
on the new data. Nothing is fetched from the internet.

Data layout and regrouping are the same as scripts/train_cell_classifier.py:
<data>/{train,val,test}/<folder>/*.jpg, --classes / --group NAME=A,B / --rest NAME.
Training: class-balanced weights, stain/flip/rotation augmentation, a fixed
cosine schedule and the last epoch kept (no split chooses the epoch).
Writes <out>/best.keras, <out>/metadata.json in the contract
scripts/keras_supervisor_pipeline.py reads, and <out>/metrics.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def layout_from_args(args, folders: list[str]) -> dict[str, list[str]]:
    if args.classes:
        folders = [c for c in args.classes.split(",") if c]
    layout: dict[str, list[str]] = {}
    for spec in args.group:
        name, members = spec.split("=", 1)
        layout[name] = members.split(",")
    if args.rest:
        named = {c for members in layout.values() for c in members}
        layout[args.rest] = [c for c in folders if c not in named]
    return layout or {c: [c] for c in folders}


def records(root: Path, layout: dict[str, list[str]], cap: int = 0, seed: int = 0) -> tuple[list[str], list[int]]:
    import random

    paths, labels = [], []
    for index, folders in enumerate(layout.values()):
        for folder in folders:
            if (root / folder).is_dir():
                files = [p for p in sorted((root / folder).iterdir()) if p.suffix.lower() in EXTS]
                if cap and len(files) > cap:
                    files = sorted(random.Random(seed).sample(files, cap))
                paths += [str(p) for p in files]
                labels += [index] * len(files)
    return paths, labels


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, required=True, help="registered Keras model whose backbone is reused")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--classes")
    ap.add_argument("--group", action="append", default=[])
    ap.add_argument("--rest")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--fine-tune-layers", type=int, default=60)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-number", type=int, required=True)
    ap.add_argument("--threads", type=int, default=0, help="TensorFlow threads (0 = all cores)")
    ap.add_argument("--resolution", type=int, default=0,
                    help="inside the model, scale the input down to this many px and back up, so every camera "
                         "reaches the backbone at the same effective resolution (0 = off)")
    ap.add_argument("--extra-train", type=Path, action="append", default=[],
                    help="another folder of <class folder>/*.jpg added to the training split only")
    ap.add_argument("--class-weight-power", type=float, default=1.0,
                    help="exponent on the inverse-frequency class weights (1 = fully balanced, 0.5 = square root)")
    ap.add_argument("--max-per-folder", type=int, default=0,
                    help="at most this many training pictures per source folder (fixed random sample)")
    args = ap.parse_args(argv)

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    keras = tf.keras
    tf.keras.utils.set_random_seed(args.seed)
    if args.threads:
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, args.threads // 2))

    folders = sorted(p.name for p in (args.data / "train").iterdir() if p.is_dir())
    layout = layout_from_args(args, folders)
    classes = list(layout)
    size = args.image_size
    split = {s: records(args.data / s, layout, args.max_per_folder if s == "train" else 0, args.seed)
             for s in ("train", "val", "test")}
    for extra in args.extra_train:
        more_paths, more_labels = records(extra, layout, args.max_per_folder, args.seed)
        split["train"] = (split["train"][0] + more_paths, split["train"][1] + more_labels)
    counts = Counter(split["train"][1])
    total = sum(counts.values())
    # power 1: weights inversely proportional to class frequency; below 1 the
    # rare class is weighted less (0.5: the square root of those weights)
    class_weight = {k: (total / (len(classes) * v)) ** args.class_weight_power for k, v in counts.items()}

    def load(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image = tf.image.resize(tf.cast(image, tf.float32), (size, size))
        return image, label

    def stain(image, label):
        # brightness/contrast/saturation/hue jitter in [0, 255] space, as the PyTorch twin does
        x = image / 255.0
        x = tf.image.random_brightness(x, 0.2)
        x = tf.image.random_contrast(x, 0.8, 1.2)
        x = tf.image.random_saturation(x, 0.8, 1.2)
        x = tf.image.random_hue(x, 0.04)
        return tf.clip_by_value(x, 0.0, 1.0) * 255.0, label

    def dataset(name: str, training: bool):
        paths, labels = split[name]
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if training:
            ds = ds.shuffle(len(paths), seed=args.seed, reshuffle_each_iteration=True)
        ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            ds = ds.map(stain, num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    source = keras.models.load_model(str(args.source), compile=False)
    backbone = next(layer for layer in source.layers if isinstance(layer, keras.Model) and len(layer.layers) > 20)
    backbone.trainable = True
    boundary = max(0, len(backbone.layers) - args.fine_tune_layers)
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= boundary and not isinstance(layer, keras.layers.BatchNormalization)

    inputs = keras.Input(shape=(size, size, 3), dtype=tf.float32, name="image")
    x = inputs
    if args.resolution:
        x = keras.layers.Resizing(args.resolution, args.resolution, interpolation="area", name="resolution_down")(x)
        x = keras.layers.Resizing(size, size, interpolation="bilinear", name="resolution_up")(x)
    x = keras.Sequential([keras.layers.RandomFlip("horizontal_and_vertical", seed=args.seed),
                          keras.layers.RandomRotation(0.25, fill_mode="reflect", seed=args.seed + 1)],
                         name="training_augmentation")(x)
    x = backbone(x, training=False)
    x = keras.layers.Dropout(0.35, seed=args.seed + 2, name="head_dropout")(x)
    outputs = keras.layers.Dense(len(classes), activation="softmax", dtype="float32", name="probabilities")(x)
    model = keras.Model(inputs, outputs, name=args.out.name)

    steps = int(np.ceil(len(split["train"][0]) / args.batch_size)) * args.epochs
    schedule = keras.optimizers.schedules.CosineDecay(args.lr, steps)
    model.compile(optimizer=keras.optimizers.Adam(schedule),
                  loss=keras.losses.SparseCategoricalCrossentropy(),
                  metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    print(f"classes {classes}\ntrain counts {dict((classes[k], v) for k, v in sorted(counts.items()))}", flush=True)
    history = model.fit(dataset("train", True), validation_data=dataset("val", False), epochs=args.epochs,
                        class_weight=class_weight, verbose=2)

    args.out.mkdir(parents=True, exist_ok=True)
    model.save(args.out / "best.keras")
    probs = model.predict(dataset("test", False), verbose=0)
    y = np.array(split["test"][1])
    pred = probs.argmax(1)
    per = {}
    for i, name in enumerate(classes):
        tp = int(np.sum((pred == i) & (y == i)))
        support = int(np.sum(y == i))
        precision = tp / max(int(np.sum(pred == i)), 1)
        recall = tp / max(support, 1)
        per[name] = {"precision": round(precision, 4), "recall": round(recall, 4), "support": support}
    source_meta_path = args.source.parent / "metadata.json"
    source_meta = json.loads(source_meta_path.read_text(encoding="utf-8")) if source_meta_path.exists() else {}
    metadata = {
        "schema_version": "1.0.0",
        "research_only": True,
        "model_number": args.model_number,
        "run_name": args.out.name,
        "architecture": {
            "architecture": source_meta.get("architecture", {}).get("architecture", backbone.name),
            "initial_weights": f"backbone of {args.source.as_posix()}",
            "trainable_policy": f"last {args.fine_tune_layers} backbone layers eligible; BatchNormalization frozen",
            "preprocessing": source_meta.get("architecture", {}).get("preprocessing",
                                                                     {"input_dtype": "float32", "input_range": [0.0, 255.0]}),
        },
        "class_names": classes,
        "class_to_index": {c: i for i, c in enumerate(classes)},
        "class_folders": layout,
        "output_contract": {"units": len(classes), "activation": "softmax",
                            "loss": "sparse_categorical_crossentropy", "label_encoding": "integer"},
        "image_size": size,
        "data_root": str(args.data.resolve()),
        "train_counts": {classes[k]: v for k, v in sorted(counts.items())},
        "epochs": args.epochs,
        "max_per_folder": args.max_per_folder,
        "effective_resolution": args.resolution or size,
        "extra_training_data": [str(p) for p in args.extra_train],
        "selection": "last epoch of a fixed cosine schedule",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    import hashlib

    metadata["checkpoint"] = {"path": (args.out / "best.keras").as_posix(),
                              "sha256": hashlib.sha256((args.out / "best.keras").read_bytes()).hexdigest()}
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report = {"created_at_utc": metadata["created_at_utc"], "classes": classes,
              "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
              "test": {"accuracy": float(np.mean(pred == y)), "per_class": per}}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"test accuracy {report['test']['accuracy']:.4f}")
    for name, row in per.items():
        print(f"  {name:20s} recall {row['recall']:.3f} precision {row['precision']:.3f} n={row['support']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
