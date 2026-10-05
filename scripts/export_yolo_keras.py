"""Export HemoScan YOLOv8 detector (#8) to TensorFlow SavedModel.

Ultralytics' TensorFlow target is a SavedModel directory.  It is deliberately
not renamed to ``best.keras``: a SavedModel and a native Keras v3 archive have
different loading and output contracts.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

try:
    from .keras_training_common import (
        KERAS_CHECKPOINT_ROOT,
        KERAS_EVALUATION_ROOT,
        PROJECT_ROOT,
        prepare_output_directories,
        sha256_file,
        write_json,
    )
except ImportError:
    from keras_training_common import (
        KERAS_CHECKPOINT_ROOT,
        KERAS_EVALUATION_ROOT,
        PROJECT_ROOT,
        prepare_output_directories,
        sha256_file,
        write_json,
    )


REQUESTED_WEIGHTS = PROJECT_ROOT / "models" / "checkpoints" / "0 yolo_detector" / "best.pt"
ACTUAL_BASELINE_WEIGHTS = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "bccd_yolov8n_baseline"
    / "weights"
    / "best.pt"
)
DEFAULT_OUTPUT = KERAS_CHECKPOINT_ROOT / "8_yolo_detector"
DEFAULT_REPORT = KERAS_EVALUATION_ROOT / "8_yolo_detector"
EXPECTED_CLASSES = {0: "RBC", 1: "WBC", 2: "Platelets"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export the trained HemoScan YOLOv8 checkpoint to a TensorFlow "
            "SavedModel directory through Ultralytics."
        )
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Explicit .pt checkpoint; otherwise known project candidates are checked.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument(
        "--device",
        choices=("cpu", "0"),
        default="cpu",
        help="CPU is recommended during conversion to avoid PyTorch/TensorFlow VRAM contention.",
    )
    parser.add_argument(
        "--nms",
        action="store_true",
        help="Embed NMS in the graph. Default raw outputs require runtime NMS.",
    )
    parser.add_argument("--skip-tensorflow-validation", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def resolve_weights(explicit: Path | None) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"Explicit YOLO checkpoint was not found: {path}")
        return path
    candidates = (REQUESTED_WEIGHTS, ACTUAL_BASELINE_WEIGHTS)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise SystemExit(
        "YOLO checkpoint was not found. Checked:\n  - "
        + "\n  - ".join(str(path) for path in candidates)
    )


def saved_model_inventory(saved_model_dir: Path) -> list[dict[str, Any]]:
    return [
        {
            "path": path.relative_to(saved_model_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(
            (candidate for candidate in saved_model_dir.rglob("*") if candidate.is_file()),
            key=lambda candidate: candidate.as_posix().casefold(),
        )
    ]


def validate_saved_model(saved_model_dir: Path, image_size: int) -> dict[str, Any]:
    try:
        import tensorflow as tf  # type: ignore
    except (ImportError, OSError) as error:
        raise SystemExit(
            "Export was copied, but TensorFlow cannot validate it. Install the WSL2 "
            f"GPU environment or use --skip-tensorflow-validation. Error: {error}"
        ) from error
    module = tf.saved_model.load(str(saved_model_dir))
    if "serving_default" not in module.signatures:
        raise RuntimeError(
            "SavedModel does not expose the documented serving_default endpoint."
        )
    signatures = {
        name: {
            "structured_input_signature": str(function.structured_input_signature),
            "structured_outputs": str(function.structured_outputs),
        }
        for name, function in module.signatures.items()
    }
    if not signatures:
        raise RuntimeError("TensorFlow loaded the SavedModel but exposed no signatures.")
    serving = module.signatures["serving_default"]
    positional_specs, keyword_specs = serving.structured_input_signature
    flat_specs = tf.nest.flatten((positional_specs, keyword_specs))
    tensor_specs = [spec for spec in flat_specs if isinstance(spec, tf.TensorSpec)]
    if len(tensor_specs) != 1:
        raise RuntimeError(
            "Expected one SavedModel image input, found "
            f"{len(tensor_specs)}: {serving.structured_input_signature}"
        )
    input_spec = tensor_specs[0]
    shape = input_spec.shape.as_list()
    if len(shape) != 4:
        raise RuntimeError(f"Expected a rank-4 detector input, got {shape}")
    if shape[-1] == 3:  # BHWC, the standard Ultralytics TensorFlow export layout.
        replacement = [1, image_size, image_size, 3]
        input_layout = "BHWC"
    elif shape[1] == 3:  # Defensive fallback if an exporter returns BCHW.
        replacement = [1, 3, image_size, image_size]
        input_layout = "BCHW"
    else:
        raise RuntimeError(f"Cannot identify the RGB channel dimension in input {shape}")
    concrete_shape = [
        replacement[index] if dimension is None else int(dimension)
        for index, dimension in enumerate(shape)
    ]
    smoke_input = tf.zeros(concrete_shape, dtype=input_spec.dtype)
    if keyword_specs:
        input_name = next(iter(keyword_specs))
        outputs = serving(**{input_name: smoke_input})
    else:
        input_name = input_spec.name or "positional_input"
        outputs = serving(smoke_input)
    output_tensors = tf.nest.flatten(outputs)
    if not output_tensors:
        raise RuntimeError("serving_default returned no tensors during smoke inference.")
    output_metadata = []
    for tensor in output_tensors:
        if tensor.dtype.is_floating and not bool(
            tf.reduce_all(tf.math.is_finite(tensor)).numpy()
        ):
            raise RuntimeError("SavedModel smoke inference returned NaN or Inf values.")
        output_metadata.append(
            {
                "name": str(getattr(tensor, "name", "")),
                "shape": [
                    int(value) if value is not None else None for value in tensor.shape
                ],
                "dtype": str(tensor.dtype.name),
            }
        )
    return {
        "tensorflow_version": str(tf.__version__),
        "signatures": signatures,
        "smoke_inference": {
            "endpoint": "serving_default",
            "input_name": input_name,
            "input_layout": input_layout,
            "input_shape": concrete_shape,
            "input_dtype": str(input_spec.dtype.name),
            "input_value": 0.0,
            "outputs": output_metadata,
            "finite_outputs": True,
        },
    }


def main() -> int:
    args = build_parser().parse_args()
    if args.imgsz < 32 or args.batch < 1:
        raise SystemExit("--imgsz must be at least 32 and --batch must be positive.")
    weights = resolve_weights(args.weights)
    try:
        import ultralytics
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit(
            "Ultralytics is not installed in this environment. Install it beside "
            "TensorFlow before exporting."
        ) from error

    source_model = YOLO(str(weights))
    if str(getattr(source_model, "task", "")) != "detect":
        raise SystemExit(
            f"Expected a YOLO detection checkpoint, got task={source_model.task!r}: {weights}"
        )
    source_names_raw = source_model.names
    source_names = {
        int(index): str(name)
        for index, name in (
            source_names_raw.items()
            if isinstance(source_names_raw, dict)
            else enumerate(source_names_raw)
        )
    }
    if source_names != EXPECTED_CLASSES:
        raise SystemExit(
            f"YOLO classes {source_names} do not match HemoScan {EXPECTED_CLASSES}."
        )
    stride = int(source_model.model.stride.max().item())
    if args.imgsz % stride:
        raise SystemExit(
            f"--imgsz {args.imgsz} must be divisible by detector stride {stride}; "
            "refusing to publish metadata with an implicitly rounded size."
        )
    checkpoint_dir, report_dir = prepare_output_directories(
        args.output_dir,
        args.report_dir,
        overwrite=args.overwrite,
    )

    source_sha256 = sha256_file(weights)
    with tempfile.TemporaryDirectory(
        prefix="_yolo_saved_model_stage_", dir=checkpoint_dir
    ) as temporary:
        stage_dir = Path(temporary)
        staged_weights = stage_dir / "best.pt"
        shutil.copy2(weights, staged_weights)
        model = YOLO(str(staged_weights))
        class_names = {str(index): name for index, name in source_names.items()}
        print(f"Source checkpoint: {weights}", flush=True)
        print(
            "Exporting through Ultralytics: format=saved_model, keras=True, "
            f"imgsz={args.imgsz}, batch={args.batch}, device={args.device}, nms={args.nms}",
            flush=True,
        )
        exported = Path(
            model.export(
                format="saved_model",
                keras=True,
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                nms=args.nms,
            )
        ).resolve()
        if not exported.is_dir() or not (exported / "saved_model.pb").is_file():
            raise RuntimeError(
                f"Ultralytics returned an invalid SavedModel directory: {exported}"
            )
        destination = checkpoint_dir / "saved_model"
        shutil.copytree(exported, destination)

    if not (destination / "saved_model.pb").is_file():
        raise RuntimeError(f"SavedModel protobuf is missing after copy: {destination}")
    if not (destination / "variables").is_dir():
        raise RuntimeError(f"SavedModel variables directory is missing: {destination}")
    tensorflow_validation = (
        None
        if args.skip_tensorflow_validation
        else validate_saved_model(destination, args.imgsz)
    )
    inventory = saved_model_inventory(destination)
    manifest = {
        "schema_version": "1.0.0",
        "research_only": True,
        "model_number": 8,
        "format": "TensorFlow SavedModel",
        "native_keras_archive": False,
        "load_contract": (
            "Use tf.saved_model.load or a Keras TFSMLayer. Keras 3 load_model does "
            "not load a SavedModel directory as a native .keras archive."
        ),
        "source_checkpoint": str(weights),
        "source_checkpoint_sha256": source_sha256,
        "ultralytics_version": str(ultralytics.__version__),
        "class_names": class_names,
        "export_arguments": {
            "format": "saved_model",
            "keras": True,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            "nms": args.nms,
            "detector_stride": stride,
        },
        "input_contract": {
            "semantic_layout": "Use the validated SavedModel signature (normally BHWC).",
            "dtype": "float32",
            "range": [0.0, 1.0],
            "color_order": "RGB",
            "resize": f"Ultralytics letterbox to {args.imgsz}x{args.imgsz}",
        },
        "output_contract": (
            "Graph NMS is enabled; consume the exact serving_default signature and "
            "Ultralytics metadata."
            if args.nms
            else "Raw YOLO detector tensor; use Ultralytics TensorFlow postprocessing "
            "for decoding and NMS rather than assuming a tensor column convention."
        ),
        "saved_model_dir": str(destination),
        "tensorflow_validation": tensorflow_validation,
        "files": inventory,
    }
    write_json(checkpoint_dir / "metadata.json", manifest)
    write_json(report_dir / "export_manifest.json", manifest)
    (report_dir / "README.txt").write_text(
        "YOLO was exported as TensorFlow SavedModel, not as best.keras.\n"
        "Load with tf.saved_model.load(path) or keras.layers.TFSMLayer(path, "
        "call_endpoint='serving_default').\n"
        "Input: float32 RGB, Ultralytics letterbox preprocessing, normalized to [0,1].\n"
        + ("NMS is embedded in the graph.\n" if args.nms else "Apply NMS after raw model output.\n"),
        encoding="utf-8",
    )
    print(f"TensorFlow SavedModel: {destination}", flush=True)
    print(f"Export report: {report_dir / 'export_manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
