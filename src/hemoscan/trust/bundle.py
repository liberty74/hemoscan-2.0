"""Trust Layer applied to a sealed Case Bundle.

The server-side twin of ``frontend/src/lib/trust.ts``: the same thresholds,
the same membership rule, the same handling of stored two-class outputs. Used
by the case export so the archived report says what the case screen says.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

DEFAULT_CALIBRATION_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "trust_calibration.json"
)


def load_calibration(path: Path | None = None) -> dict:
    return json.loads((path or DEFAULT_CALIBRATION_PATH).read_text(encoding="utf-8"))


def probability_vector(classes: list[str], scores: dict[str, Any]) -> dict[str, float] | None:
    """Full vector over ``classes``; a two-class head stored with one class is completed as ``1 - p``."""

    def ok(v: Any) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

    present = [c for c in classes if ok(scores.get(c))]
    if len(present) == len(classes):
        return {c: float(scores[c]) for c in classes}
    if len(classes) == 2 and len(present) == 1:
        known = present[0]
        other = classes[1] if classes[0] == known else classes[0]
        return {known: float(scores[known]), other: 1.0 - float(scores[known])}
    return None


def conformal_set(calibration: dict, role: str, scores: dict[str, Any], alpha: str) -> dict | None:
    model = calibration["models"].get(role)
    level = model and model["conformal"].get(alpha)
    if not model or not level:
        return None
    p = probability_vector(model["classes"], scores)
    if p is None:
        return None
    top = model["classes"][0]
    for c in model["classes"]:
        if p[c] > p[top]:
            top = c
    labels = [c for c in model["classes"] if c == top or p[c] >= 1.0 - level["qhat"][c]]
    return {
        "role": role,
        "label": model["label"],
        "labels": labels,
        "top": top,
        "ambiguous": len(labels) > 1,
        "pooled": [c for c in labels if c in level["pooled_classes"]],
    }


def assessment_sets(calibration: dict, assessment: dict, alpha: str) -> list[dict]:
    if assessment.get("brain_id") != "keras_brain" or assessment.get("state") != "completed":
        return []
    role = assessment.get("expert_role")
    scores = assessment.get("scores") or {}
    if role == "rbc_shape":
        pairs = [(r, {r: scores[r]}) for r in ("sickle", "oval") if r in scores]
    else:
        pairs = [(role, scores)]
    out = []
    for r, s in pairs:
        found = conformal_set(calibration, str(r), s, alpha)
        if found:
            out.append(found)
    return out


def bundle_summary(bundle: dict, calibration: dict | None = None, alpha: str | None = None) -> dict:
    """Per module: Keras assessments in the case and how many are ambiguous at ``alpha``."""
    calibration = calibration or load_calibration()
    alpha = alpha or calibration["default_alpha"]
    units = [c.get("expert_assessments") or [] for c in bundle.get("cells_analysis") or []]
    units += [p.get("expert_assessments") or [] for p in bundle.get("patches_analysis") or []]
    rows: dict[str, dict] = {}
    for assessments in units:
        for a in assessments:
            for found in assessment_sets(calibration, a, alpha):
                row = rows.setdefault(
                    found["role"], {"role": found["role"], "label": found["label"], "total": 0, "ambiguous": 0}
                )
                row["total"] += 1
                row["ambiguous"] += int(found["ambiguous"])
    order = list(calibration["models"])
    return {
        "alpha": alpha,
        "level_percent": round((1.0 - float(alpha)) * 100),
        "modules": sorted(rows.values(), key=lambda r: order.index(r["role"])),
        "limitations": calibration["limitations"],
    }
