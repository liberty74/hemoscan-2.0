"""Run PyTorch and Keras together and publish one Twin Brain consensus report."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (SRC_ROOT, Path(__file__).resolve().parent):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from hemoscan.inference_contracts import (  # noqa: E402
    analysis_fingerprint,
    validate_twin_brain_report,
)
from hemoscan.model_registry import (  # noqa: E402
    ModelRegistryError,
    load_json,
    registry_sha256,
    require_valid_registry,
    sha256_file,
    validate_deployment_policy,
)
from hemoscan.twin_brain import (  # noqa: E402
    TwinBrainConfig,
    TwinBrainConsensusEngine,
)
from keras_supervisor_pipeline import (  # noqa: E402
    Detection as KerasDetection,
    KerasPipelineConfig,
    KerasSupervisorPipeline,
)
from pipeline_supervisor import (  # noqa: E402
    PipelineConfig,
    imread_unicode,
    run_pipeline as run_pytorch_pipeline,
)


DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports" / "twin_brain"
DEFAULT_REGISTRY = PROJECT_ROOT / "configs" / "model_registry.json"
DEFAULT_POLICY = PROJECT_ROOT / "configs" / "ml_deployment_policy.json"
CLASS_IDS = {"RBC": 0, "WBC": 1, "Platelets": 2}


def _safe_stem(path: Path) -> str:
    cleaned = re.sub(r"[^\w-]+", "_", path.stem, flags=re.UNICODE).strip("_")
    return cleaned[:80] or "smear"


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _load_governance(
    registry_path: Path,
    policy_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    registry = load_json(registry_path)
    require_valid_registry(
        registry,
        project_root=PROJECT_ROOT,
        verify_artifacts=True,
    )
    if registry.get("registry_sha256") != registry_sha256(registry):
        raise ModelRegistryError("Model Registry self-hash mismatch")
    policy = load_json(policy_path)
    policy_errors = validate_deployment_policy(policy)
    if policy_errors:
        raise ModelRegistryError(
            "Invalid Twin Brain policy:\n- " + "\n- ".join(policy_errors)
        )
    return registry, policy


def _keras_canonical_detections(
    pytorch_report: Mapping[str, Any],
) -> list[KerasDetection]:
    cells = pytorch_report.get("detector", {}).get("cells", [])
    if not isinstance(cells, list):
        raise ValueError("PyTorch report detector.cells is missing")
    counters: Counter[str] = Counter()
    detections: list[KerasDetection] = []
    for cell in cells:
        class_name = str(cell["class_name"])
        if class_name not in CLASS_IDS:
            raise ValueError(f"Unexpected PyTorch detector class: {class_name}")
        counters[class_name] += 1
        bbox = tuple(int(value) for value in cell["bbox_xyxy"])
        detections.append(
            KerasDetection(
                cell_id=str(cell["cell_id"]),
                class_id=CLASS_IDS[class_name],
                class_name=class_name,
                class_index=counters[class_name],
                confidence=float(cell["confidence"]),
                bbox_xyxy=bbox,  # type: ignore[arg-type]
            )
        )
    return detections


def _release_pytorch_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except (ImportError, RuntimeError):
        pass


def _brain_models(report: Mapping[str, Any] | None, brain: str) -> list[dict[str, Any]]:
    if report is None:
        return []
    if brain == "pytorch":
        models = report.get("models", {})
    else:
        models = report.get("metadata", {}).get("models", {})
    if not isinstance(models, Mapping):
        return []
    rows = []
    for role_name, metadata in models.items():
        if not isinstance(metadata, Mapping):
            continue
        rows.append(
            {
                "role": str(role_name),
                "model_id": metadata.get("model_id"),
                "model_number": metadata.get("model_number"),
                "version": metadata.get("version"),
                "sha256": metadata.get("sha256"),
                "brain_id": metadata.get("brain_id"),
                "execution_role": metadata.get("execution_role"),
            }
        )
    return sorted(rows, key=lambda row: int(row.get("model_number") or -1))


def _summary_text(report: Mapping[str, Any]) -> str:
    fusion = report["fusion"]
    runs = report["brain_runs"]
    detector = report.get("detector_reconciliation") or {}
    disagreements = report.get("disagreements", [])
    lines = [
        "=" * 76,
        "HEMOSCAN AI — TWIN BRAIN / ИССЛЕДОВАТЕЛЬСКИЙ КОНСЕНСУС",
        "=" * 76,
        f"Финальный статус: {fusion['status']}",
        f"Качество решения: {fusion['decision_quality']}",
        f"Техническое согласие: {fusion['technical_agreement']}",
        "",
        "Два мозга:",
        (
            f"  PyTorch: state={runs['pytorch']['state']}, "
            f"status={runs['pytorch']['status']}"
        ),
        (
            f"  Keras:   state={runs['keras']['state']}, "
            f"status={runs['keras']['status']}"
        ),
        "",
        "Сверка детектора:",
        (
            f"  Совпавших клеток: {detector.get('matched_same_class_count', 0)} | "
            f"PT-only: {detector.get('pytorch_only_count', 0)} | "
            f"Keras-only: {detector.get('keras_only_count', 0)} | "
            f"class conflicts: {detector.get('class_conflict_count', 0)}"
        ),
        (
            f"  Coverage PT/Keras: "
            f"{100.0 * float(detector.get('pytorch_coverage', 0.0)):.1f}% / "
            f"{100.0 * float(detector.get('keras_coverage', 0.0)):.1f}%"
        ),
        "",
        f"Расхождений: {len(disagreements)}",
    ]
    for disagreement in disagreements[:20]:
        lines.append(
            f"  - [{disagreement.get('severity', 'warning')}] "
            f"{disagreement.get('code')}: "
            f"{disagreement.get('message', disagreement.get('details', ''))}"
        )
    lines.extend(
        [
            "",
            "Правило fusion: максимум тяжести, без усреднения вероятностей.",
            "Любой валидный Red сохраняется; Green возможен только при полном",
            "согласованном выполнении обоих стеков.",
            "",
            "Research use only. Совпадение стеков является техническим,",
            "а не независимым клиническим подтверждением.",
            "=" * 76,
            "",
        ]
    )
    return "\n".join(lines)


def _reference_similarity(
    image_path: Path,
    pytorch_report: Mapping[str, Any] | None,
    errors: dict[str, str],
) -> dict[str, Any] | None:
    """HemoAtlas: the white cells compared with the atlas of confirmed cells (plan 15.1).

    Runs only when configs/hemoatlas.json enables a part that passed its
    gate. A failure here is recorded and the analysis goes on without it: the
    comparison only adds hints for the reviewer.
    """
    if pytorch_report is None:
        return None
    try:
        from hemoscan.atlas.service import get_service, white_cells

        service = get_service()
        if service is None:
            return None
        print("HemoAtlas: сравнение лейкоцитов с атласом эталонных клеток...")
        image = imread_unicode(image_path)
        if image is None:
            raise ValueError(f"cannot read {image_path}")
        return service.assess(image, white_cells(pytorch_report))
    except Exception as error:  # noqa: BLE001 - a hint must never stop an analysis
        errors["reference_similarity"] = f"{type(error).__name__}: {error}"
        print(f"[HemoAtlas skipped] {error}", file=sys.stderr)
        return None


def run_twin_brain(
    *,
    image_path: Path,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    pytorch_device: str = "cuda:0",
    keras_device: str = "cpu",
    batch_size: int = 32,
    detector_confidence: float = 0.25,
    match_iou: float = 0.50,
    registry_path: Path = DEFAULT_REGISTRY,
    policy_path: Path = DEFAULT_POLICY,
) -> tuple[dict[str, Any], dict[str, Path]]:
    image_path = image_path.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Smear image was not found: {image_path}")
    registry, policy = _load_governance(
        registry_path.resolve(),
        policy_path.resolve(),
    )
    created_at = datetime.now(timezone.utc)
    run_id = (
        f"run_{_safe_stem(image_path)}_"
        f"{created_at.strftime('%Y%m%dT%H%M%S_%fZ')}"
    )
    session_dir = output_root.expanduser().resolve() / run_id
    session_dir.mkdir(parents=True, exist_ok=False)

    pytorch_report: dict[str, Any] | None = None
    keras_report: dict[str, Any] | None = None
    pytorch_artifacts: dict[str, Path] | None = None
    keras_result: Any | None = None
    errors: dict[str, str] = {}
    pytorch_state = "failed"
    keras_state = "failed"

    print("Шаг 1/4: PyTorch brain №0–№6...")
    try:
        pytorch_report, pytorch_artifacts = run_pytorch_pipeline(
            PipelineConfig(
                image_path=image_path,
                output_root=session_dir / "pytorch",
                run_name="pytorch_brain",
                device=pytorch_device,
                detector_confidence=detector_confidence,
                batch_size=batch_size,
            )
        )
        pytorch_state = "completed"
    except (Exception, SystemExit) as error:
        errors["pytorch"] = f"{type(error).__name__}: {error}"
        print(f"[PyTorch brain failed] {error}", file=sys.stderr)
    finally:
        _release_pytorch_cuda_cache()

    print("Шаг 2/4: Keras brain №8–№14...")
    try:
        canonical = (
            _keras_canonical_detections(pytorch_report)
            if pytorch_report is not None
            else None
        )
        keras_pipeline = KerasSupervisorPipeline(
            KerasPipelineConfig(
                image_path=image_path,
                output_root=session_dir / "keras",
                device=keras_device,
                detector_confidence=detector_confidence,
                canonical_match_iou=match_iou,
                batch_size=batch_size,
                model_registry_path=registry_path,
            )
        )
        keras_result = keras_pipeline.run(canonical_detections=canonical)
        keras_report = keras_result.report
        keras_state = "completed"
    except (Exception, SystemExit) as error:
        errors["keras"] = f"{type(error).__name__}: {error}"
        print(f"[Keras brain failed] {error}", file=sys.stderr)

    reference = _reference_similarity(image_path, pytorch_report, errors)

    print("Шаг 3/4: deterministic Twin Brain reconciliation...")
    consensus_config = TwinBrainConfig(detector_match_iou=match_iou)
    engine = TwinBrainConsensusEngine(consensus_config)
    core = engine.reconcile(
        image_path=image_path,
        pytorch_report=pytorch_report,
        keras_report=keras_report,
        pytorch_state=pytorch_state,
        keras_state=keras_state,
        reference_similarity=reference,
    )

    input_hash = sha256_file(image_path)
    report_path = session_dir / "twin_brain_report.json"
    summary_path = session_dir / "summary.txt"
    report: dict[str, Any] = {
        "schema_version": "2.0.0",
        "research_only": True,
        "metadata": {
            "case_id": run_id,
            "created_at_utc": created_at.isoformat(),
            "input": {
                "path": str(image_path),
                "sha256": input_hash,
            },
            "model_registry_path": str(registry_path.resolve()),
            "model_registry_sha256": registry["registry_sha256"],
            "deployment_policy_path": str(policy_path.resolve()),
            "deployment_policy_sha256": sha256_file(policy_path.resolve()),
            "execution_order": ["pytorch", "keras", "consensus"],
            "errors": errors,
        },
        "governance": {
            "architecture": "twin_brain",
            "decision_authority": "twin_brain_consensus",
            "fusion_engine": "deterministic_safety_union_v1",
            "llm_may_change_status": False,
            "human_adjudication_separate": True,
            "clinical_confirmation": False,
            "agreement_interpretation": (
                "cross-framework technical corroboration; not independent "
                "clinical confirmation"
            ),
            "dependency": {
                "detector_pair": "derived_export_same_parameters",
                "expert_pairs": "distinct_architectures_shared_training_data",
            },
            "consensus_config": core["consensus_config"],
            "consensus_rules": core["consensus_rules"],
        },
        "brain_runs": {
            "pytorch": {
                "state": pytorch_state,
                "status": core.get("brain_statuses", {})
                .get("pytorch", {})
                .get("status"),
                "report_path": (
                    str(pytorch_artifacts["report_json"])
                    if pytorch_artifacts
                    else None
                ),
                "report_sha256": (
                    sha256_file(pytorch_artifacts["report_json"])
                    if pytorch_artifacts
                    else None
                ),
                "analysis_fingerprint_sha256": (
                    pytorch_report.get("analysis_fingerprint_sha256")
                    if pytorch_report
                    else None
                ),
                "models": _brain_models(pytorch_report, "pytorch"),
            },
            "keras": {
                "state": keras_state,
                "status": core.get("brain_statuses", {})
                .get("keras", {})
                .get("status"),
                "report_path": (
                    str(keras_result.report_path) if keras_result else None
                ),
                "report_sha256": (
                    sha256_file(keras_result.report_path)
                    if keras_result
                    else None
                ),
                "analysis_fingerprint_sha256": (
                    keras_report.get("analysis_fingerprint_sha256")
                    if keras_report
                    else None
                ),
                "models": _brain_models(keras_report, "keras"),
            },
        },
        "detector_reconciliation": core.get("detector_reconciliation"),
        "cells_analysis": core.get("cells_analysis", []),
        "patches_analysis": core.get("patches_analysis", []),
        "module_consensus": core.get("module_consensus", {}),
        "disagreements": core.get("disagreements", []),
        "fusion": core["fusion"],
        "limitations": [
            "Research-only decision support; this report is not a diagnosis.",
            "No probabilities or platelet MSE values are averaged across frameworks.",
            "Keras detector #8 is an export of PyTorch detector #0 and is not an independent clinical observer.",
            "Expert pairs use shared training datasets; agreement can share the same dataset bias or leakage.",
            "Current C-NMC split has probable UID-group leakage and must be rebuilt before a pilot.",
            "Green means both configured model stacks remained below current thresholds; it does not rule out disease.",
        ],
        "artifacts": {
            "session_dir": str(session_dir),
            "report_json": str(report_path),
            "summary_txt": str(summary_path),
            "pytorch_annotated": (
                str(pytorch_artifacts["annotated_image"])
                if pytorch_artifacts
                else None
            ),
            "keras_annotated": (
                str(keras_result.annotated_image_path)
                if keras_result and keras_result.annotated_image_path
                else None
            ),
        },
    }
    report["analysis_fingerprint_sha256"] = analysis_fingerprint(report)
    contract_errors = validate_twin_brain_report(report)
    if contract_errors:
        raise RuntimeError(
            "Twin Brain report contract failed:\n- "
            + "\n- ".join(contract_errors)
        )

    print("Шаг 4/4: сохранение consensus report...")
    _atomic_text(summary_path, _summary_text(report))
    _atomic_json(report_path, report)
    artifacts = {
        "session_dir": session_dir,
        "report_json": report_path,
        "summary_txt": summary_path,
    }
    return report, artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run both HemoScan inference brains and deterministic consensus."
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--pytorch-device",
        choices=("cuda:0", "cpu"),
        default="cuda:0",
    )
    parser.add_argument(
        "--keras-device",
        choices=("cpu", "cuda:0", "gpu:0"),
        default="cpu",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--detector-confidence", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        report, artifacts = run_twin_brain(
            image_path=args.image,
            output_root=args.output_root,
            pytorch_device=args.pytorch_device,
            keras_device=args.keras_device,
            batch_size=args.batch_size,
            detector_confidence=args.detector_confidence,
            match_iou=args.match_iou,
            registry_path=args.registry,
            policy_path=args.policy,
        )
    except KeyboardInterrupt:
        print("Twin Brain interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"[TWIN BRAIN ERROR] {error}", file=sys.stderr)
        return 1
    print(_summary_text(report), end="")
    print(f"JSON: {artifacts['report_json']}")
    print(f"Summary: {artifacts['summary_txt']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
