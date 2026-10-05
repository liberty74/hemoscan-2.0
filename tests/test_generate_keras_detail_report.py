"""Contract and security tests for the self-contained Keras HTML generator."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from generate_keras_detail_report import (  # noqa: E402
    KerasReportError,
    KerasReportGenerator,
)


class ImageCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.images: list[dict[str, str]] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag == "img":
            self.images.append(
                {name: value or "" for name, value in attrs}
            )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_fixture(tmp_path: Path, *, malicious: bool = False) -> tuple[Path, Path]:
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    image[:, :5] = (25, 60, 220)
    image[:, 5:] = (40, 190, 60)
    image_path = tmp_path / "smear.jpg"
    success, encoded = cv2.imencode(".jpg", image)
    assert success
    encoded.tofile(str(image_path))
    payload = '<script>alert("x")</script>' if malicious else "fixture"
    report: dict[str, Any] = {
        "metadata": {
            "created_at_utc": "2026-07-14T00:00:00+00:00",
            "input": {
                "path": str(image_path),
                "sha256": _sha256(image_path),
                "width_px": 10,
                "height_px": 8,
            },
        },
        "cells_analysis": [
            {
                "cell_id": "CELL_0001",
                "yolo": {
                    "type": "RBC",
                    "class_id": 0,
                    "confidence": 0.9,
                    "bbox_xyxy": [1, 1, 5, 5],
                },
                "expert_predictions": {
                    "sickle_model_9": {
                        "probabilities": {"normal": 0.9, "sickle": 0.1},
                        "candidate": False,
                    },
                    "oval_model_10": {
                        "probabilities": {"normal": 0.4, "oval": 0.6},
                        "candidate": True,
                    },
                    "anemia_model_11": {
                        "probabilities": {"Anemic": 0.55, "Healthy": 0.45},
                        "candidate": True,
                    },
                },
                "alerts": [payload],
                "final_status": "Yellow",
            },
            {
                "cell_id": "CELL_0002",
                "yolo": {
                    "type": "WBC",
                    "class_id": 1,
                    "confidence": 0.8,
                    "bbox_xyxy": [-2, 4, 4, 10],
                },
                "expert_predictions": {
                    "leukemia_model_12": {
                        "probabilities": {"all": 0.7, "hem": 0.3},
                        "red_candidate": True,
                    },
                    "wbc_formula_model_13": {
                        "status": "excluded_all_like",
                        "gate_threshold": 0.5,
                    },
                },
                "alerts": ["ALL_LIKE_CRITICAL_SIGNAL"],
                "final_status": "Red",
            },
            {
                "cell_id": "CELL_0003",
                "yolo": {
                    "type": "Platelets",
                    "class_id": 2,
                    "confidence": 0.7,
                    "bbox_xyxy": [8, 7, 2, 1],
                },
                "expert_predictions": {
                    "platelet_autoencoder_14": {
                        "reconstruction_mse": 0.00629,
                        "threshold": 0.00629,
                        "anomaly_candidate": False,
                    }
                },
                "alerts": [],
                "final_status": "Green",
            },
        ],
        "summary": {
            "status": "Red",
            "status_ru": "Красный",
            "detected_cells": {"total": 3, "RBC": 1, "WBC": 1, "Platelets": 1},
            "rbc_shape": {},
            "anemia_patches": {
                "anemic_candidate_percent": 50.0,
                "selected_patch_count": 2,
            },
            "wbc_leukemia": {},
            "wbc_formula": {
                "classified_count": 0,
                "blast_gate_excluded_count": 1,
                "low_confidence_unclassified_count": 0,
                "class_percentages": {
                    "Basophil": None,
                    "Eosinophil": None,
                    "Lymphocyte": None,
                    "Monocyte": None,
                    "Neutrophil": None,
                },
            },
            "platelets": {},
            "adequacy": {},
            "reasons": [
                {
                    "code": "FIXTURE",
                    "severity": "Red",
                    "message_ru": payload,
                }
            ],
            "clinical_conclusion": "Research only",
        },
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8"
    )
    return report_path, image_path


def _generate(tmp_path: Path, *, malicious: bool = False) -> tuple[str, KerasReportGenerator]:
    report_path, _image_path = _write_fixture(tmp_path, malicious=malicious)
    output = tmp_path / "detail.html"
    generator = KerasReportGenerator(
        report_path,
        output_path=output,
        save_annotated_image=False,
    )
    generator.generate()
    return output.read_text(encoding="utf-8"), generator


def test_report_is_self_contained_and_has_one_row_per_cell(tmp_path: Path) -> None:
    rendered, _generator = _generate(tmp_path)

    assert rendered.count('class="cell-row ') == 3
    assert "cdn.tailwindcss.com" not in rendered
    assert "<link" not in rendered
    assert "@import" not in rendered
    assert not re.search(r'<img[^>]+src=["\'](?:https?:|file:|[^d])', rendered)
    collector = ImageCollector()
    collector.feed(rendered)
    assert len(collector.images) == 5  # overview + three crops + modal placeholder
    assert all(
        image["src"].startswith("data:image/") and ";base64," in image["src"]
        for image in collector.images
    )
    assert "RED — Критическая модельная тревога" in rendered
    assert "Формула: знаменатель" in rendered


def test_exact_and_clamped_bbox_crops_are_decodable(tmp_path: Path) -> None:
    rendered, _generator = _generate(tmp_path)
    collector = ImageCollector()
    collector.feed(rendered)
    crop_images = [
        image for image in collector.images if "crop-thumb" in image.get("class", "")
    ]
    decoded_sizes: list[tuple[int, int]] = []
    for image in crop_images[:2]:
        payload = image["src"].split(",", 1)[1]
        binary = base64.b64decode(payload, validate=True)
        decoded = cv2.imdecode(np.frombuffer(binary, np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        decoded_sizes.append((decoded.shape[1], decoded.shape[0]))

    assert decoded_sizes == [(4, 4), (4, 4)]


def test_invalid_bbox_yields_placeholder_without_stopping_report(tmp_path: Path) -> None:
    rendered, generator = _generate(tmp_path)

    assert len(generator.warnings) == 1
    assert "нулевую площадь" in generator.warnings[0]
    assert "CROP" not in rendered  # placeholder pixels, no unsafe inline SVG/text
    assert "bbox после clipping" in rendered
    assert "#003" in rendered


def test_report_strings_are_html_escaped(tmp_path: Path) -> None:
    rendered, _generator = _generate(tmp_path, malicious=True)

    assert '<script>alert("x")</script>' not in rendered
    assert "&lt;script&gt;alert" in rendered
    assert rendered.count("<script nonce=") == 1


def test_image_hash_mismatch_is_fail_closed_by_default(tmp_path: Path) -> None:
    report_path, image_path = _write_fixture(tmp_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["metadata"]["input"]["sha256"] = "0" * 64
    report_path.write_text(json.dumps(report), encoding="utf-8")

    generator = KerasReportGenerator(report_path, image_path=image_path)

    with pytest.raises(KerasReportError, match="SHA-256"):
        generator.generate()


def test_banner_uses_canonical_smear_summary_not_single_red_cell(
    tmp_path: Path,
) -> None:
    report_path, _image_path = _write_fixture(tmp_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["summary"]["status"] = "Yellow"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8"
    )
    output = tmp_path / "summary-yellow.html"

    KerasReportGenerator(
        report_path, output_path=output, save_annotated_image=False
    ).generate()
    rendered = output.read_text(encoding="utf-8")

    assert "YELLOW — Требуется ручная проверка" in rendered
    assert "RED — Критическая модельная тревога" not in rendered
    assert "row-red" in rendered  # the individual WBC remains visibly critical


def test_low_confidence_wbc_is_not_presented_as_accepted_class(
    tmp_path: Path,
) -> None:
    report_path, _image_path = _write_fixture(tmp_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    formula = report["cells_analysis"][1]["expert_predictions"][
        "wbc_formula_model_13"
    ]
    formula.update(
        {
            "status": "unclassified_low_confidence",
            "accepted_class": None,
            "predicted_class": "Monocyte",
            "predicted_probability": 0.307,
        }
    )
    output = tmp_path / "low-confidence.html"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8"
    )

    KerasReportGenerator(
        report_path, output_path=output, save_annotated_image=False
    ).generate()
    rendered = output.read_text(encoding="utf-8")

    assert "Не классифицировано (low confidence; top-1: Monocyte" in rendered


def test_platelet_threshold_has_contract_fallback(tmp_path: Path) -> None:
    report_path, _image_path = _write_fixture(tmp_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    platelet = report["cells_analysis"][2]["expert_predictions"][
        "platelet_autoencoder_14"
    ]
    platelet.pop("threshold")
    platelet.pop("anomaly_candidate")
    platelet["reconstruction_mse"] = 0.00630
    report_path.write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8"
    )
    output = tmp_path / "platelet-fallback.html"

    KerasReportGenerator(
        report_path, output_path=output, save_annotated_image=False
    ).generate()
    rendered = output.read_text(encoding="utf-8")

    assert "row-orange" in rendered
    assert "0.00629000" in rendered


def test_output_path_cannot_overwrite_inputs(tmp_path: Path) -> None:
    report_path, image_path = _write_fixture(tmp_path)

    with pytest.raises(KerasReportError, match="расширение .html"):
        KerasReportGenerator(report_path, output_path=report_path)
    with pytest.raises(KerasReportError, match="расширение .html"):
        KerasReportGenerator(
            report_path,
            image_path=image_path,
            output_path=image_path,
        )
