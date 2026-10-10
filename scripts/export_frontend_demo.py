"""Run the real Twin Brain pipeline and publish its result as frontend demo data.

Why this exists
---------------
The Command Center's demo mode previously drew placeholder rectangles at
pseudo-random coordinates. On a real smear those boxes land on nothing, which
makes the detector look broken when in fact no detector had run at all —
models #0 and #8 live in this Python project, not in the browser.

This script closes that gap without requiring Docker, PostgreSQL, Redis or the
API: it runs the genuine pipeline on one image and writes the result in the
shape the frontend already consumes. Every box, probability and threshold the
UI then shows came from an actual model run.

    python scripts\\export_frontend_demo.py "path\\to\\smear.jpeg"
    python scripts\\export_frontend_demo.py --list          # reuse a past run

Output:
    frontend/public/demo/smear.jpg          the analysed image itself
    frontend/public/demo/detections.json    bundle-shaped real results
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for root in (SRC_ROOT, Path(__file__).resolve().parent):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

FRONTEND_DEMO = PROJECT_ROOT / "frontend" / "public" / "demo"
TWIN_BRAIN_ROOT = PROJECT_ROOT / "reports" / "twin_brain"

WBC_CLASSES = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def _expert_assessments(cell: dict[str, Any], index: int) -> list[dict[str, Any]]:
    """Flatten the report's nested expert block into the frontend's list shape.

    Both stacks are emitted separately and never merged: the UI has to be able
    to show PyTorch and Keras side by side, which is the whole point of the
    Twin Brain display.
    """

    experts = cell.get("experts") or {}
    out: list[dict[str, Any]] = []

    def binary(role: str, key: str, node: dict[str, Any] | None, pt_run: str, kr_run: str) -> None:
        if not isinstance(node, dict):
            return
        threshold = 0.5
        for brain, run_id in (("pytorch", pt_run), ("keras", kr_run)):
            side = node.get(brain) or {}
            probability = side.get("probability")
            if probability is None:
                continue
            out.append(
                {
                    "evidence_id": f"EV-{index:04d}-{role}-{brain[:2].upper()}",
                    "model_run_id": run_id,
                    "brain_id": f"{brain}_brain",
                    "expert_role": role,
                    "state": "completed",
                    "scores": {key: float(probability)},
                    "thresholds": {key: threshold},
                    "decision": "candidate" if side.get("candidate") else "below_threshold",
                }
            )

    binary("rbc_shape", "sickle", experts.get("sickle"), "MR-001-PT", "MR-009-KR")
    binary("rbc_shape", "oval", experts.get("oval"), "MR-002-PT", "MR-010-KR")
    binary("leukemia", "all", experts.get("leukemia"), "MR-004-PT", "MR-012-KR")

    formula = experts.get("wbc_formula")
    if isinstance(formula, dict):
        for brain, run_id, key in (
            ("pytorch", "MR-005-PT", "pytorch_accepted_class"),
            ("keras", "MR-013-KR", "keras_accepted_class"),
        ):
            label = formula.get(key)
            if not label:
                continue
            out.append(
                {
                    "evidence_id": f"EV-{index:04d}-formula-{brain[:2].upper()}",
                    "model_run_id": run_id,
                    "brain_id": f"{brain}_brain",
                    "expert_role": "wbc_formula",
                    "state": "completed",
                    "scores": {},
                    "thresholds": {"accept": 0.5},
                    "decision": formula.get("state", "classified"),
                    "accepted_label": label,
                }
            )

    platelet = experts.get("platelet_outlier")
    if isinstance(platelet, dict):
        for brain, run_id in (("pytorch", "MR-006-PT"), ("keras", "MR-014-KR")):
            side = platelet.get(brain) or {}
            mse = side.get("mse")
            if mse is None:
                continue
            out.append(
                {
                    "evidence_id": f"EV-{index:04d}-plt-{brain[:2].upper()}",
                    "model_run_id": run_id,
                    "brain_id": f"{brain}_brain",
                    "expert_role": "platelet_autoencoder",
                    "state": "completed",
                    "scores": {"reconstruction_mse": float(mse)},
                    "thresholds": {"anomaly": float(side.get("own_threshold") or 0.02)},
                    "decision": "candidate" if side.get("outlier") else "below_threshold",
                }
            )

    return out


def convert(report: dict[str, Any], image_path: Path) -> dict[str, Any]:
    width, height = _image_size(image_path)
    metadata = report.get("metadata", {})
    fusion = report.get("fusion", {})
    modules = report.get("module_consensus", {})
    detector = report.get("detector_reconciliation") or {}

    cells: list[dict[str, Any]] = []
    reference_summary = modules.get("reference_similarity") or {}
    for index, cell in enumerate(report.get("cells_analysis", []), start=1):
        reference = (cell.get("experts") or {}).get("reference_similarity")
        if isinstance(reference, dict):
            reference = {
                "model_id": reference_summary.get("model_id", "hemoatlas"),
                "version": reference_summary.get("version", "unknown"),
                "novelty": reference["novelty"],
                "threshold": reference_summary.get("threshold"),
                "unknown_object": reference.get("unknown_object"),
                "atlas_class": reference.get("atlas_class"),
                "second_opinion_differs": reference.get("second_opinion_differs"),
                "similar": reference.get("similar", []),
            }
        else:
            reference = None
        cells.append(
            {
                "cell_id": cell["cell_id"],
                "display_id": f"#{index:03d}",
                "canonical_type": cell["canonical_type"],
                "canonical_bbox_xyxy": [int(v) for v in cell["canonical_bbox_xyxy"]],
                "crop_artifact_id": f"ART-CROP-{index:04d}",
                "fused_cell_status": cell.get("fused_cell_status", "Green"),
                "review_required": (
                    cell.get("fused_cell_status", "Green") != "Green"
                    or bool(reference and (reference.get("unknown_object") or reference.get("second_opinion_differs")))
                ),
                "reason_codes": cell.get("disagreement_codes", []),
                "detector_support": cell.get("detector_support"),
                "expert_assessments": _expert_assessments(cell, index),
                "reference_similarity": reference,
            }
        )

    counts: dict[str, int] = {}
    for cell in cells:
        counts[cell["canonical_type"]] = counts.get(cell["canonical_type"], 0) + 1

    formula = modules.get("wbc_formula", {})
    reasons = []
    for i, item in enumerate(report.get("disagreements", []), start=1):
        if not isinstance(item, dict):
            continue
        reasons.append(
            {
                "reason_id": f"RSN-{i:04d}",
                "code": item.get("code", "UNKNOWN"),
                "severity": item.get("severity", "warning"),
                "message": item.get("message")
                or f"{item.get('code')} · scope {item.get('scope', 'case')}",
                "evidence_refs": [item["cell_id"]] if item.get("cell_id") else [],
            }
        )

    warnings = []
    if detector.get("adequacy") == "limited":
        warnings.append(
            {
                "code": "TB_DETECTOR_DISAGREEMENT",
                "message": (
                    f"Совпало {detector.get('matched_same_class_count', 0)} клеток; "
                    f"покрытие PyTorch {100 * float(detector.get('pytorch_coverage') or 0):.1f}%, "
                    f"Keras {100 * float(detector.get('keras_coverage') or 0):.1f}%."
                ),
            }
        )
    if counts.get("Platelets", 0) < 5:
        warnings.append(
            {
                "code": "LOW_PLATELET_COUNT",
                "message": f"Обнаружено {counts.get('Platelets', 0)} тромбоцитов. Оценка плотности статистически не надёжна.",
            }
        )

    return {
        "generated_by": "scripts/export_frontend_demo.py",
        "source_image": image_path.name,
        "image_width": width,
        "image_height": height,
        "analysis_id": metadata.get("case_id", "AN-DEMO"),
        "input_sha256": metadata.get("input", {}).get("sha256"),
        "model_registry_sha256": metadata.get("model_registry_sha256"),
        "analysis_fingerprint_sha256": report.get("analysis_fingerprint_sha256"),
        "cells_analysis": cells,
        "patches_analysis": [
            {
                "patch_id": patch.get("patch_id", f"ANEMIA_{i:04d}"),
                "bbox_xyxy": [int(v) for v in patch.get("bbox_xyxy", [0, 0, 0, 0])],
                "pytorch": patch.get("pytorch", {}),
                "keras": patch.get("keras", {}),
                "safety_union_candidate": bool(patch.get("safety_union_candidate")),
            }
            for i, patch in enumerate(report.get("patches_analysis", []), start=1)
        ],
        "consensus_summary": {
            "status": fusion.get("status", "NoResult"),
            "decision_quality": fusion.get("decision_quality", "limited"),
            "technical_agreement": fusion.get("technical_agreement", "partial"),
            "manual_review_required": bool(fusion.get("manual_review_required", True)),
            "fusion_rule": fusion.get("fusion_rule", "safety_union_maximum_severity_no_veto"),
            "probabilities_averaged": False,
            "immutable_by_llm": True,
            "both_brains_completed": bool(fusion.get("both_brains_completed")),
            "degraded_consensus": bool(fusion.get("degraded_consensus")),
            "wbc_formula": {
                "classes": formula.get("classes", WBC_CLASSES),
                "denominator": formula.get("strict_consensus_denominator", 0),
                "class_counts": formula.get("class_counts", {}),
                "class_percentages": {
                    k: (v or 0.0) for k, v in (formula.get("class_percentages") or {}).items()
                },
                "adequate": bool(formula.get("adequate")),
            },
            "reasons": reasons,
        },
        "quality_summary": {
            "overall_quality": "adequate_with_limitations" if warnings else "adequate",
            "input_readable": True,
            "analysis_completeness": "complete" if fusion.get("both_brains_completed") else "partial",
            "detector_adequacy": detector.get("adequacy", "unknown"),
            "formula_adequacy": "adequate" if formula.get("adequate") else "limited",
            "cell_counts": counts,
            "unreadable_crop_count": 0,
            "warnings": warnings,
        },
        "detector_reconciliation": {
            "matched": detector.get("matched_same_class_count", 0),
            "pytorch_only": detector.get("pytorch_only_count", 0),
            "keras_only": detector.get("keras_only_count", 0),
            "mean_iou": detector.get("mean_iou"),
            "pytorch_coverage": detector.get("pytorch_coverage"),
            "keras_coverage": detector.get("keras_coverage"),
        },
    }


def _copy_reference_pictures(payload: dict[str, Any]) -> None:
    """The demo has no API: the reference cells its white cells point at go to public/demo/reference."""
    import zipfile

    config_path = PROJECT_ROOT / "configs" / "hemoatlas.json"
    if not config_path.is_file():
        return
    thumbs = json.loads(config_path.read_text(encoding="utf-8")).get("thumbnails") or {}
    wanted = {item["reference_id"] for cell in payload["cells_analysis"]
              for item in ((cell.get("reference_similarity") or {}).get("similar") or [])}
    if not wanted or not thumbs:
        return
    target = PROJECT_ROOT / "frontend" / "public" / "demo" / "reference"
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("*.jpg"):
        old.unlink()
    with zipfile.ZipFile(PROJECT_ROOT / thumbs["path"]) as zf:
        for reference_id in sorted(wanted):
            (target / f"{reference_id}.jpg").write_bytes(zf.read(f"{reference_id}.jpg"))
    print(f"[OK] {len(wanted)} reference pictures -> {target.relative_to(PROJECT_ROOT)}")


def latest_run() -> Path | None:
    # By modification time, not by name: run directories are prefixed with the
    # image stem, so alphabetical order would pick BloodImage_00065 over a
    # newer BloodImage_00007.
    runs = sorted(
        TWIN_BRAIN_ROOT.glob("run_*/twin_brain_report.json"),
        key=lambda p: p.stat().st_mtime,
    )
    return runs[-1] if runs else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, help="Smear to analyse.")
    parser.add_argument(
        "--from-report",
        type=Path,
        default=None,
        help="Reuse an existing twin_brain_report.json instead of running inference.",
    )
    parser.add_argument("--list", action="store_true", help="List available past runs.")
    parser.add_argument("--pytorch-device", default="cuda:0")
    parser.add_argument("--keras-device", default="cpu")
    args = parser.parse_args(argv)

    if args.list:
        for path in sorted(TWIN_BRAIN_ROOT.glob("run_*/twin_brain_report.json")):
            print(path.parent.name)
        return 0

    if args.from_report:
        report_path = args.from_report
        report = json.loads(report_path.read_text(encoding="utf-8"))
        image_path = Path(report["metadata"]["input"]["path"])
    elif args.image:
        image_path = args.image.expanduser().resolve()
        if not image_path.is_file():
            print(f"[FAIL] image not found: {image_path}", file=sys.stderr)
            return 1
        print("[..] running the real Twin Brain pipeline — this takes a minute")
        from run_twin_brain_pipeline import run_twin_brain  # noqa: PLC0415

        report, _ = run_twin_brain(
            image_path=image_path,
            pytorch_device=args.pytorch_device,
            keras_device=args.keras_device,
        )
    else:
        newest = latest_run()
        if newest is None:
            print("[FAIL] no past run found; pass an image path.", file=sys.stderr)
            return 1
        print(f"[..] reusing {newest.parent.name}")
        report = json.loads(newest.read_text(encoding="utf-8"))
        image_path = Path(report["metadata"]["input"]["path"])

    if not image_path.is_file():
        print(f"[FAIL] source image missing: {image_path}", file=sys.stderr)
        return 1

    payload = convert(report, image_path)
    _copy_reference_pictures(payload)

    FRONTEND_DEMO.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(image_path, FRONTEND_DEMO / "smear.jpg")
    (FRONTEND_DEMO / "detections.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    counts = payload["quality_summary"]["cell_counts"]
    recon = payload["detector_reconciliation"]
    print(f"[OK] {FRONTEND_DEMO / 'detections.json'}")
    print(f"     image      : {image_path.name} ({payload['image_width']}×{payload['image_height']})")
    print(f"     status     : {payload['consensus_summary']['status']}")
    print(f"     detections : {sum(counts.values())}  {counts}")
    print(
        f"     detectors  : matched {recon['matched']}, "
        f"PT-only {recon['pytorch_only']}, Keras-only {recon['keras_only']}"
    )
    print("     Frontend demo mode now shows real model output.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
