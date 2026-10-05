"""Precision report: how far each number in a sealed Case Bundle can be trusted.

The report is *derived* from a bundle that is already sealed. It reads cell
counts and per-cell model decisions and adds, for every share the product
displays, a confidence interval, the number of cells that would be needed for
a target precision and a plain statement of what the sample could have missed.

It never changes a model score, a threshold or the consensus status, and it
is not stored inside the bundle: recomputing it from the same bundle always
gives the same answer, so there is nothing to seal.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from .intervals import (
    DEFAULT_CONFIDENCE,
    detection_sample_size,
    half_width,
    max_undetected_prevalence,
    poisson_interval,
    required_sample_size,
    wilson_interval,
)

SCHEMA_VERSION = "hemoscan.precision/1.0.0"

DEFAULT_TARGET_HALF_WIDTH = 0.05
# The customary manual differential. Rümke et al. showed that at this size
# sampling error alone is comparable to published "normal ranges"; it is shown
# as a familiar reference point, not as a sufficient one.
MANUAL_DIFFERENTIAL_CELLS = 100

STATUS_INSUFFICIENT = "insufficient"
STATUS_WIDE = "wide"
STATUS_ADEQUATE = "adequate"
_STATUS_RANK = {STATUS_ADEQUATE: 0, STATUS_WIDE: 1, STATUS_INSUFFICIENT: 2}

RBC_SIGNALS = (
    ("sickle", "rbc_shape", "Sickle-like модельный сигнал"),
    ("oval", "rbc_shape", "Oval-like модельный сигнал"),
)
WBC_SIGNALS = (("all", "leukemia", "ALL-like модельный сигнал"),)

BRAINS = ("pytorch_brain", "keras_brain")

LIMITATIONS = (
    {
        "code": "SAMPLING_ONLY",
        "message": (
            "Интервалы описывают только выборочную погрешность подсчёта. "
            "Ошибки классификатора они не учитывают: узкий интервал вокруг "
            "смещённой модели остаётся смещённым."
        ),
    },
    {
        "code": "FIELD_NOT_RANDOM_SAMPLE",
        "message": (
            "Клетки одного поля зрения не являются случайной выборкой со всего "
            "стекла: распределение клеток по мазку неоднородно, поэтому "
            "реальная неопределённость по одному полю больше расчётной."
        ),
    },
    {
        "code": "NOT_A_DIAGNOSIS",
        "message": (
            "Отчёт о точности — техническая характеристика выборки, а не "
            "клиническое заключение и не изменение статуса консенсуса."
        ),
    },
)


def _status_for(n: int, interval: tuple[float, float], target: float) -> str:
    if n == 0:
        return STATUS_INSUFFICIENT
    return STATUS_ADEQUATE if half_width(interval) <= target else STATUS_WIDE


def _worst(statuses: Iterable[str]) -> str:
    ranked = sorted(statuses, key=lambda item: _STATUS_RANK[item], reverse=True)
    return ranked[0] if ranked else STATUS_INSUFFICIENT


def _proportion_entry(
    k: int, n: int, *, confidence: float, target: float
) -> dict[str, Any]:
    interval = wilson_interval(k, n, confidence)
    share = k / n if n else None
    # With nothing counted the planning share is the worst case, 50 %.
    planning_share = share if share is not None else 0.5
    needed = required_sample_size(planning_share, target, confidence)
    return {
        "count": k,
        "denominator": n,
        "share": share,
        "interval": [interval[0], interval[1]],
        "half_width": half_width(interval),
        "cells_needed_for_target": needed,
        "additional_cells_needed": max(0, needed - n),
        "status": _status_for(n, interval, target),
    }


def _assessment_flag(assessment: Mapping[str, Any], key: str) -> bool | None:
    """Did this one assessment flag `key`? None when it did not score it."""

    scores = assessment.get("scores") or {}
    if key not in scores:
        return None
    if str(assessment.get("state", "completed")) not in {"completed", "ok", "success"}:
        return None
    score = scores.get(key)
    threshold = (assessment.get("thresholds") or {}).get(key)
    if isinstance(score, (int, float)) and isinstance(threshold, (int, float)):
        if math.isfinite(score) and math.isfinite(threshold):
            return float(score) >= float(threshold)
    decision = str(assessment.get("decision", ""))
    return decision in {"candidate", "positive", "above_threshold", "flagged"}


def _cell_signal(cell: Mapping[str, Any], key: str, role: str) -> dict[str, bool | None]:
    """Per-brain flags for one signal on one cell. Never averaged."""

    flags: dict[str, bool | None] = {brain: None for brain in BRAINS}
    for assessment in cell.get("expert_assessments") or []:
        if assessment.get("expert_role") != role:
            continue
        brain = assessment.get("brain_id")
        if brain not in flags:
            continue
        flag = _assessment_flag(assessment, key)
        if flag is None:
            continue
        # Two assessments from one brain for one key would be a malformed
        # bundle; the safer reading keeps a positive rather than dropping it.
        flags[brain] = bool(flags[brain]) or flag
    return flags


def _signal_summary(
    cells: list[Mapping[str, Any]],
    *,
    key: str,
    role: str,
    label: str,
    confidence: float,
    target: float,
) -> dict[str, Any]:
    assessed_any = flagged_any = assessed_both = flagged_both = 0
    per_brain = {brain: {"assessed": 0, "flagged": 0} for brain in BRAINS}
    for cell in cells:
        flags = _cell_signal(cell, key, role)
        present = [brain for brain, flag in flags.items() if flag is not None]
        for brain in present:
            per_brain[brain]["assessed"] += 1
            per_brain[brain]["flagged"] += int(bool(flags[brain]))
        if present:
            assessed_any += 1
            # Safety union: one brain's positive is enough to count the cell.
            flagged_any += int(any(flags[brain] for brain in present))
        if len(present) == len(BRAINS):
            assessed_both += 1
            flagged_both += int(all(flags[brain] for brain in BRAINS))

    union = _proportion_entry(
        flagged_any, assessed_any, confidence=confidence, target=target
    )
    return {
        "signal": key,
        "expert_role": role,
        "label": label,
        "union": union,
        "both_brains": _proportion_entry(
            flagged_both, assessed_both, confidence=confidence, target=target
        ),
        "per_brain": {
            brain: _proportion_entry(
                values["flagged"],
                values["assessed"],
                confidence=confidence,
                target=target,
            )
            for brain, values in per_brain.items()
        },
        "status": union["status"],
    }


def _wbc_formula(
    formula: Mapping[str, Any],
    *,
    wbc_seen: int,
    confidence: float,
    target: float,
) -> dict[str, Any]:
    classes = [str(name) for name in formula.get("classes") or []]
    counts = {str(k): int(v) for k, v in (formula.get("class_counts") or {}).items()}
    denominator = int(formula.get("denominator") or sum(counts.values()))

    rows = []
    for name in classes or sorted(counts):
        entry = _proportion_entry(
            counts.get(name, 0), denominator, confidence=confidence, target=target
        )
        rows.append({"class": name, **entry})

    needed = max((row["cells_needed_for_target"] for row in rows), default=0)
    status = _worst(row["status"] for row in rows) if rows else STATUS_INSUFFICIENT

    # One image is one field of view, so the WBC it holds is the only honest
    # basis for "how many more fields like this one".
    per_field = wbc_seen if wbc_seen > 0 else None

    def fields_for(cells: int) -> int | None:
        if per_field is None:
            return None
        return max(0, math.ceil(max(0, cells - denominator) / per_field))

    return {
        "denominator": denominator,
        "classes": rows,
        "status": status,
        "cells_needed_for_target": needed,
        "manual_differential_cells": MANUAL_DIFFERENTIAL_CELLS,
        "wbc_in_this_field": wbc_seen,
        "additional_fields_for_manual_standard": fields_for(MANUAL_DIFFERENTIAL_CELLS),
        "additional_fields_for_target": fields_for(needed),
    }


def _headline(
    *, counts: Mapping[str, int], formula: Mapping[str, Any], target: float
) -> str:
    wbc = counts.get("WBC", 0)
    denominator = formula["denominator"]
    target_pp = round(target * 100)
    if denominator == 0:
        if wbc == 0:
            return (
                "В этом поле нет лейкоцитов, пригодных для формулы: оценить "
                "лейкоцитарную формулу по нему нельзя."
            )
        return (
            f"В поле {wbc} лейкоцит(ов), но ни один не вошёл в строгий "
            "знаменатель формулы: формула по этому полю не определена."
        )
    fields = formula["additional_fields_for_manual_standard"]
    if formula["status"] == STATUS_ADEQUATE:
        return (
            f"Формула посчитана по {denominator} клеткам; все доли известны "
            f"с точностью не хуже ±{target_pp} п.п."
        )
    tail = (
        f" До классического подсчёта {MANUAL_DIFFERENTIAL_CELLS} клеток нужно "
        f"≈{fields} таких полей." if fields else ""
    )
    return (
        f"Формула опирается на {denominator} клеток — это грубая оценка, "
        f"интервалы шире ±{target_pp} п.п.{tail}"
    )


def precision_report(
    bundle: Mapping[str, Any],
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    target_half_width: float = DEFAULT_TARGET_HALF_WIDTH,
) -> dict[str, Any]:
    """Build the precision report for one sealed Case Bundle."""

    if not 0.0 < target_half_width < 0.5:
        raise ValueError("target_half_width must lie in (0, 0.5).")

    cells = [cell for cell in bundle.get("cells_analysis") or [] if isinstance(cell, Mapping)]
    counts: dict[str, int] = {"RBC": 0, "WBC": 0, "Platelets": 0}
    for cell in cells:
        kind = str(cell.get("canonical_type", ""))
        counts[kind] = counts.get(kind, 0) + 1

    rbc = [cell for cell in cells if cell.get("canonical_type") == "RBC"]
    wbc = [cell for cell in cells if cell.get("canonical_type") == "WBC"]

    consensus = bundle.get("consensus_summary") or {}
    formula = _wbc_formula(
        consensus.get("wbc_formula") or {},
        wbc_seen=counts["WBC"],
        confidence=confidence,
        target=target_half_width,
    )

    rbc_signals = [
        _signal_summary(
            rbc, key=key, role=role, label=label,
            confidence=confidence, target=target_half_width,
        )
        for key, role, label in RBC_SIGNALS
    ]
    wbc_signals = [
        _signal_summary(
            wbc, key=key, role=role, label=label,
            confidence=confidence, target=target_half_width,
        )
        for key, role, label in WBC_SIGNALS
    ]

    platelets = counts["Platelets"]
    platelet_interval = poisson_interval(platelets, confidence)

    rbc_seen = counts["RBC"]
    rare_event = {
        "rbc_examined": rbc_seen,
        "max_undetected_share": max_undetected_prevalence(rbc_seen, confidence),
        "cells_needed_to_see_1_percent": detection_sample_size(0.01, confidence),
        "cells_needed_to_see_0_1_percent": detection_sample_size(0.001, confidence),
    }

    overall_status = _worst(
        [formula["status"], *(signal["status"] for signal in rbc_signals)]
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": bundle.get("case_id"),
        "bundle_content_sha256": (bundle.get("integrity") or {}).get(
            "bundle_content_sha256"
        ),
        "confidence": confidence,
        "target_half_width": target_half_width,
        "method": {
            "proportions": "wilson_score",
            "counts": "exact_poisson_garwood",
            "signal_fusion": "per_brain_and_safety_union_never_averaged",
            "planning": "smallest_n_with_wilson_half_width_at_or_below_target",
        },
        "cell_counts": counts,
        "wbc_formula": formula,
        "rbc_signals": rbc_signals,
        "wbc_signals": wbc_signals,
        "platelets": {
            "count": platelets,
            "interval": [platelet_interval[0], platelet_interval[1]],
            "relative_half_width": (
                half_width(platelet_interval) / platelets if platelets else None
            ),
        },
        "rare_event": rare_event,
        "overall": {
            "status": overall_status,
            "headline": _headline(counts=counts, formula=formula, target=target_half_width),
        },
        "limitations": [dict(item) for item in LIMITATIONS],
    }
