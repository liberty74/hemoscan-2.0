"""Consensus Engine scenario suite (PRODUCT_PLAN.md §4).

Each scenario in ``configs/consensus_scenarios.json`` describes a smear in a
few lines — which cells, what each brain said about them, which brain failed —
together with the status a person decided is correct. ``build_reports`` turns
the description into the two full brain reports the engine reads, and
``run_scenario`` compares what the engine says with what was expected.

The point is that a rule change is checked against every case someone already
thought through, not only against the case it was written for.

Description format (every key optional):

    background      true: 6 normal RBC, 5 WBC with an agreed subtype, 2 normal platelets
    rbc             [{"sickle": [pt, keras], "oval": [pt, keras], "detector": mode}]
    wbc             [{"all": [pt, keras], "formula": [pt, keras], "detector": mode}]
    platelets       [{"outlier": [pt, keras], "detector": mode}]
    keras_native_only  [{"type": "WBC", "all": p} | {"type": "RBC", "sickle": p} | {"type": "Platelets", "outlier": b}]
    keras_extra_detections  N cells Keras' detector found that nobody analysed
    anemia          {"percent": [pt, keras], "patches": [[pt, keras], ...]}
    routing_same_boxes  false: Keras experts did not use PyTorch's boxes
    states          [pytorch_state, keras_state]   completed / failed / unavailable
    status          [pytorch_status, keras_status] override the status a brain reports
    hash_mismatch   true: the two reports describe different images
    config          TwinBrainConfig overrides

``null`` for a probability means that brain's expert gave no result.
``detector`` mode: both (default), pt_only, conflict (Keras saw another class
in the same box), shifted (same object, poorer localisation).
A probability ≥ 0.5 is that brain's candidate. Unless ``status`` overrides it,
a brain reports Red if any of its WBC is ALL-like, Yellow if any sickle, oval
or platelet candidate, otherwise Green — what a consistent brain would say.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .inference_contracts import InferenceContractError, STATUS_ORDER
from .twin_brain import TwinBrainConfig, TwinBrainConsensusEngine

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCENARIOS_PATH = PROJECT_ROOT / "configs" / "consensus_scenarios.json"
IMAGE_SIZE = 400
CELL = 20
STEP = 25
CANDIDATE = 0.5
FORMULA_BACKGROUND = ("Neutrophil", "Neutrophil", "Neutrophil", "Lymphocyte", "Lymphocyte")
CONFLICT_CLASS = {"RBC": "WBC", "WBC": "RBC", "Platelets": "RBC"}


def _candidate(p: float | None) -> bool | None:
    return None if p is None else p >= CANDIDATE


def _worst(*statuses: str) -> str:
    return max(statuses, key=STATUS_ORDER.__getitem__)


@dataclass
class _Builder:
    image_sha: str
    pt_cells: list[dict] = field(default_factory=list)
    keras_native: list[dict] = field(default_factory=list)
    rbc_rows: list[dict] = field(default_factory=list)
    leukemia_rows: list[dict] = field(default_factory=list)
    formula_rows: list[dict] = field(default_factory=list)
    platelet_rows: list[dict] = field(default_factory=list)
    keras_cells: list[dict] = field(default_factory=list)
    pt_status: str = "Green"
    keras_status: str = "Green"
    slot: int = 0

    def _bbox(self) -> list[int]:
        per_row = (IMAGE_SIZE - CELL) // STEP
        x, y = (self.slot % per_row) * STEP + 2, (self.slot // per_row) * STEP + 2
        self.slot += 1
        return [x, y, x + CELL, y + CELL]

    def _detect(self, class_name: str, mode: str) -> tuple[str, list[int]]:
        bbox = self._bbox()
        cell_id = f"{class_name}_{len(self.pt_cells) + 1:04d}"
        self.pt_cells.append({"cell_id": cell_id, "class_name": class_name, "bbox_xyxy": bbox, "confidence": 0.9})
        native_id = f"K{len(self.keras_native) + 1:04d}"
        if mode == "both":
            self.keras_native.append({"cell_id": native_id, "class_name": class_name, "bbox_xyxy": bbox, "confidence": 0.9})
        elif mode == "conflict":
            self.keras_native.append(
                {"cell_id": native_id, "class_name": CONFLICT_CLASS[class_name], "bbox_xyxy": bbox, "confidence": 0.9}
            )
        elif mode == "shifted":
            # 20x20 boxes 4 px apart overlap at IoU ≈ 0.67: matched, but poorly localised
            moved = [bbox[0] + 4, bbox[1], bbox[2] + 4, bbox[3]]
            self.keras_native.append({"cell_id": native_id, "class_name": class_name, "bbox_xyxy": moved, "confidence": 0.9})
        elif mode != "pt_only":
            raise ValueError(f"unknown detector mode {mode!r}")
        return cell_id, bbox

    def add_rbc(self, sickle=(0.05, 0.06), oval=(0.05, 0.06), detector="both") -> None:
        cell_id, _ = self._detect("RBC", detector)
        (ps, ks), (po, ko) = sickle, oval
        self.rbc_rows.append(
            {"cell_id": cell_id, "sickle_probability": ps, "sickle_candidate": _candidate(ps),
             "oval_probability": po, "oval_candidate": _candidate(po)}
        )
        experts = {}
        if ks is not None:
            experts["sickle_model_9"] = {"probabilities": {"normal": 1 - ks, "sickle": ks}, "candidate": _candidate(ks)}
        if ko is not None:
            experts["oval_model_10"] = {"probabilities": {"normal": 1 - ko, "oval": ko}, "candidate": _candidate(ko)}
        self.keras_cells.append({"cell_id": cell_id, "expert_predictions": experts})
        if _candidate(ps) or _candidate(po):
            self.pt_status = _worst(self.pt_status, "Yellow")
        if _candidate(ks) or _candidate(ko):
            self.keras_status = _worst(self.keras_status, "Yellow")

    def add_wbc(self, all=(0.1, 0.1), formula=("Neutrophil", "Neutrophil"), detector="both") -> None:  # noqa: A002
        cell_id, _ = self._detect("WBC", detector)
        (pa, ka), (pf, kf) = all, formula
        self.leukemia_rows.append({"cell_id": cell_id, "all_probability": pa, "red_candidate": _candidate(pa)})
        self.formula_rows.append({"cell_id": cell_id, "accepted_class": pf})
        experts = {"wbc_formula_model_13": {"accepted_class": kf, "status": "classified" if kf else "rejected"}}
        if ka is not None:
            experts["leukemia_model_12"] = {"probabilities": {"all": ka, "hem": 1 - ka}, "red_candidate": _candidate(ka)}
        self.keras_cells.append({"cell_id": cell_id, "expert_predictions": experts})
        if _candidate(pa):
            self.pt_status = "Red"
        if _candidate(ka):
            self.keras_status = "Red"

    def add_platelet(self, outlier=(False, False), detector="both") -> None:
        cell_id, _ = self._detect("Platelets", detector)
        po, ko = outlier
        self.platelet_rows.append({"cell_id": cell_id, "reconstruction_mse": 0.008 if po else 0.001, "anomaly_candidate": po})
        expert = {"reconstruction_mse": 0.009 if ko else 0.002, "threshold": 0.006, "anomaly_candidate": ko}
        self.keras_cells.append({"cell_id": cell_id, "expert_predictions": {"platelet_autoencoder_14": expert}})
        if po:
            self.pt_status = _worst(self.pt_status, "Yellow")
        if ko:
            self.keras_status = _worst(self.keras_status, "Yellow")

    def add_keras_native_only(self, spec: dict) -> None:
        class_name = spec["type"]
        bbox = self._bbox()
        native_id = f"K{len(self.keras_native) + 1:04d}"
        self.keras_native.append({"cell_id": native_id, "class_name": class_name, "bbox_xyxy": bbox, "confidence": 0.8})
        experts: dict[str, Any] = {}
        red = False
        if class_name == "WBC":
            p = spec.get("all", 0.1)
            red = p >= CANDIDATE
            experts["leukemia_model_12"] = {"probabilities": {"all": p, "hem": 1 - p}, "red_candidate": red}
            experts["wbc_formula_model_13"] = {"accepted_class": None if red else "Lymphocyte"}
        elif class_name == "RBC":
            p = spec.get("sickle", 0.05)
            experts["sickle_model_9"] = {"probabilities": {"normal": 1 - p, "sickle": p}, "candidate": p >= CANDIDATE}
            experts["oval_model_10"] = {"probabilities": {"normal": 0.95, "oval": 0.05}, "candidate": False}
            if p >= CANDIDATE:
                self.keras_status = _worst(self.keras_status, "Yellow")
        else:
            outlier = bool(spec.get("outlier", False))
            experts["platelet_autoencoder_14"] = {"reconstruction_mse": 0.009 if outlier else 0.002, "threshold": 0.006, "anomaly_candidate": outlier}
            if outlier:
                self.keras_status = _worst(self.keras_status, "Yellow")
        if red:
            self.keras_status = "Red"
        self.keras_cells.append(
            {
                "cell_id": f"KERAS_ONLY_{class_name}_{len(self.keras_cells) + 1:04d}",
                "yolo": {"type": class_name, "bbox_xyxy": bbox, "routing_source": "keras_native_only", "native_cell_id": native_id},
                "final_status": "Red" if red else "Yellow",
                "expert_predictions": experts,
            }
        )


def _anemia_module(percent: float | None, patches: list[tuple[float | None, float | None]], brain: int) -> dict:
    rows = []
    for index, pair in enumerate(patches):
        p = pair[brain]
        if p is None:
            continue
        bbox = [index * 40, 300, index * 40 + 32, 332]
        if brain == 0:
            rows.append({"bbox_xyxy": bbox, "anemic_probability": p, "anemic_candidate": p >= CANDIDATE})
        else:
            rows.append({"bbox_xyxy": bbox, "prediction": {"probabilities": {"Anemic": p, "Normal": 1 - p}, "candidate": p >= CANDIDATE}})
    module: dict[str, Any] = {"patches": rows}
    if percent is not None:
        module["anemic_candidate_percent"] = percent
    return module


def build_reports(spec: dict, image_sha: str) -> tuple[dict, dict]:
    b = _Builder(image_sha)
    if spec.get("background", True):
        for _ in range(6):
            b.add_rbc()
        for subtype in FORMULA_BACKGROUND:
            b.add_wbc(formula=(subtype, subtype))
        for _ in range(2):
            b.add_platelet()
    for row in spec.get("rbc", []):
        b.add_rbc(**{k: tuple(v) if isinstance(v, list) else v for k, v in row.items()})
    for row in spec.get("wbc", []):
        b.add_wbc(**{k: tuple(v) if isinstance(v, list) else v for k, v in row.items()})
    for row in spec.get("platelets", []):
        b.add_platelet(**{k: tuple(v) if isinstance(v, list) else v for k, v in row.items()})
    for row in spec.get("keras_native_only", []):
        b.add_keras_native_only(row)
    for _ in range(int(spec.get("keras_extra_detections", 0))):
        bbox = b._bbox()
        b.keras_native.append({"cell_id": f"KX{b.slot:04d}", "class_name": "RBC", "bbox_xyxy": bbox, "confidence": 0.6})

    anemia = spec.get("anemia", {})
    pt_percent, keras_percent = anemia.get("percent", [0.0, 0.0])
    patches = [tuple(pair) for pair in anemia.get("patches", [])]

    pt_status, keras_status = b.pt_status, b.keras_status
    override = spec.get("status")
    if override:
        pt_status = override[0] or pt_status
        keras_status = override[1] or keras_status

    pytorch = {
        "input": {"sha256": image_sha},
        "verdict": {"status": {"code": pt_status}},
        "detector": {"cells": b.pt_cells},
        "modules": {
            "rbc_shape": {"cells": b.rbc_rows},
            "anemia_patches": _anemia_module(pt_percent, patches, 0),
            "wbc_leukemia": {"cells": b.leukemia_rows},
            "wbc_formula": {"cells": b.formula_rows},
            "platelets": {"anomaly_threshold": 0.004, "cells": b.platelet_rows},
        },
    }
    keras_hash = ("f" * 64) if spec.get("hash_mismatch") else image_sha
    keras = {
        "metadata": {"input": {"sha256": keras_hash}},
        "summary": {"status": keras_status, "anemia_patches": _anemia_module(keras_percent, patches, 1)},
        "expert_routing": {"same_bboxes_as_pytorch_experts": bool(spec.get("routing_same_boxes", True))},
        "native_detector": {"cells": b.keras_native},
        "cells_analysis": b.keras_cells,
    }
    return pytorch, keras


def write_blank_image(path: Path) -> str:
    """A plain grey PNG of the right size; returns its SHA-256."""

    import cv2
    import numpy as np

    image = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 150, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("cannot encode scenario image")
    encoded.tofile(str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scenarios(path: Path = SCENARIOS_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["scenarios"]


def codes_of(result: dict) -> set[str]:
    found: set[str] = set()
    for item in result.get("disagreements", []):
        found.add(str(item.get("code")))
        found.update(str(code) for code in item.get("details", []) or [])
    return found


def run_scenario(scenario: dict, image_path: Path, image_sha: str) -> tuple[dict | None, list[str]]:
    """Return (engine result, list of mismatches). An empty list is a pass."""

    spec, expect = scenario.get("spec", {}), scenario["expect"]
    states = spec.get("states", ["completed", "completed"])
    pytorch, keras = build_reports(spec, image_sha)
    reports = {
        "pytorch_report": None if states[0] != "completed" and not spec.get("keep_failed_report") else pytorch,
        "keras_report": None if states[1] != "completed" and not spec.get("keep_failed_report") else keras,
    }
    for brain in spec.get("drop_reports", []):
        reports[f"{brain}_report"] = None
    engine = TwinBrainConsensusEngine(TwinBrainConfig(**spec.get("config", {})))
    try:
        result = engine.reconcile(image_path=image_path, pytorch_state=states[0], keras_state=states[1], **reports)
    except InferenceContractError as error:
        if expect.get("error"):
            return None, []
        return None, [f"engine refused: {error}"]
    if expect.get("error"):
        return result, ["expected the engine to refuse these reports"]

    problems: list[str] = []
    fusion = result["fusion"]
    if fusion["status"] != expect["status"]:
        problems.append(f"status {fusion['status']} != expected {expect['status']}")
    if "decision_quality" in expect and fusion["decision_quality"] != expect["decision_quality"]:
        problems.append(f"decision_quality {fusion['decision_quality']} != {expect['decision_quality']}")
    if "agreement" in expect and fusion.get("technical_agreement") != expect["agreement"]:
        problems.append(f"technical_agreement {fusion.get('technical_agreement')} != {expect['agreement']}")
    if "degraded" in expect and fusion.get("degraded_consensus", False) != expect["degraded"]:
        problems.append(f"degraded {fusion.get('degraded_consensus')} != {expect['degraded']}")
    if fusion.get("probabilities_averaged", False) or not fusion.get("immutable_by_llm", False):
        problems.append("fusion must never average probabilities and must stay immutable by LLM")
    if fusion["status"] in {"Yellow", "Red", "NoResult"} and not fusion.get("manual_review_required"):
        problems.append("a non-Green case must require manual review")
    found = codes_of(result)
    for code in expect.get("codes", []):
        if code not in found:
            problems.append(f"missing reason {code}")
    for code in expect.get("no_codes", []):
        if code in found:
            problems.append(f"unexpected reason {code}")
    leukemia = result.get("module_consensus", {}).get("leukemia", {})
    if "all_like" in expect and leukemia.get("all_like_safety_union_count") != expect["all_like"]:
        problems.append(f"all_like {leukemia.get('all_like_safety_union_count')} != {expect['all_like']}")
    formula = result.get("module_consensus", {}).get("wbc_formula", {})
    if "formula_cells" in expect and formula.get("strict_consensus_denominator") != expect["formula_cells"]:
        problems.append(f"formula cells {formula.get('strict_consensus_denominator')} != {expect['formula_cells']}")
    return result, problems
