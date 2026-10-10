"""The facts an agent is allowed to talk about.

Everything the council says has to trace back to a number the Twin Brain
actually produced. Rather than handing an agent the whole Case Bundle and
hoping, this module flattens the bundle into an explicit table of facts, each
with a stable id. Agents receive only their slice, must cite ids, and the
Safety Agent checks every figure in their prose against the table.

That is the difference between a model that explains evidence and one that
writes plausible clinical prose. This file is the boundary.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

#: Roles whose per-cell scores are worth surfacing to an agent.
_EXPERT_LABELS = {
    "sickle": "серповидные эритроциты",
    "oval": "овалоциты",
    "anemia": "анемический паттерн",
    "leukemia": "ALL-подобный сигнал",
    "wbc_formula": "класс лейкоцита",
    "platelet_autoencoder": "аномалия тромбоцита",
    "detector": "детектор",
}


@dataclass(frozen=True)
class Fact:
    """One checkable statement drawn from the bundle."""

    id: str
    label: str
    value: str
    #: Where in the bundle this came from, for the Evidence Chain.
    source: str

    def render(self) -> str:
        return f"[{self.id}] {self.label}: {self.value}"


@dataclass
class FactSheet:
    """The facts one agent may cite, plus the numbers it may write."""

    topic: str
    facts: list[Fact] = field(default_factory=list)

    def add(self, fact_id: str, label: str, value: Any, source: str) -> None:
        self.facts.append(
            Fact(id=fact_id, label=label, value=_render(value), source=source)
        )

    def render(self) -> str:
        return "\n".join(fact.render() for fact in self.facts)

    def numbers(self) -> set[str]:
        """Every numeric token that appears in these facts.

        The Safety Agent uses this as the allowed vocabulary: a figure in the
        prose that is not in here was invented.
        """
        found: set[str] = set()
        for fact in self.facts:
            found.update(extract_numbers(fact.value))
        return found

    def ids(self) -> set[str]:
        return {fact.id for fact in self.facts}

    def by_id(self, fact_id: str) -> Fact | None:
        """The fact behind an id, for building an evidence row server-side.

        An agent cites an id and nothing more; the value and the bundle path
        are looked up here. That is what makes a rendered evidence row
        unforgeable — the model never supplies the figure it is quoting.
        """
        for fact in self.facts:
            if fact.id == fact_id:
                return fact
        return None


#: Matches integers and decimals, including percentages written as `12.5%`.
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def extract_numbers(text: str) -> set[str]:
    """Numeric tokens in a string, normalised so 7.0 and 7 compare equal."""

    out: set[str] = set()
    for raw in _NUMBER.findall(text):
        normalized = raw.replace(",", ".")
        try:
            number = float(normalized)
        except ValueError:  # pragma: no cover - the regex cannot produce this
            continue
        # Trailing zeros are noise: an agent writing "7" about a stored 7.0 is
        # accurate, and flagging it would train reviewers to ignore the check.
        out.add(f"{number:g}")
    return out


def _render(value: Any) -> str:
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, float):
        return f"{value:g}"
    if value is None:
        return "не измерено"
    if isinstance(value, (list, tuple)):
        return ", ".join(_render(item) for item in value) or "нет"
    return str(value)


def _assessments(cell: dict, role: str) -> list[dict]:
    return [
        a
        for a in (cell.get("expert_assessments") or [])
        if a.get("expert_role") == role
    ]


def _flagged(assessment: dict) -> bool:
    """Did this expert actually flag the object.

    `decision` is the Consensus Engine's own word for the outcome, so this
    reads the recorded decision rather than re-thresholding the score — the
    council must never disagree with the engine about what was decided.
    """
    decision = assessment.get("decision")
    if decision in (None, "", "negative", "not_candidate", "excluded"):
        return False
    if assessment.get("state") in ("excluded", "low_confidence"):
        return False
    return True


def _cells_of(bundle: dict, kind: str) -> list[dict]:
    return [
        c for c in (bundle.get("cells_analysis") or []) if c.get("canonical_type") == kind
    ]


def _brain_split(cells: Iterable[dict], role: str) -> tuple[int, int, int]:
    """How many cells each stack flagged for a role, and how many both did."""

    pytorch = keras = both = 0
    for cell in cells:
        pt = any(
            _flagged(a) for a in _assessments(cell, role) if a.get("brain_id") == "pytorch_brain"
        )
        kr = any(
            _flagged(a) for a in _assessments(cell, role) if a.get("brain_id") == "keras_brain"
        )
        pytorch += pt
        keras += kr
        both += pt and kr
    return pytorch, keras, both


# --------------------------------------------------------------- fact sheets


def quality_facts(bundle: dict) -> FactSheet:
    sheet = FactSheet("quality")
    quality = bundle.get("quality_summary") or {}
    counts = quality.get("cell_counts") or {}

    sheet.add("q.overall", "Общая оценка качества", quality.get("overall_quality"), "quality_summary.overall_quality")
    sheet.add("q.readable", "Снимок читается", quality.get("input_readable"), "quality_summary.input_readable")
    sheet.add("q.completeness", "Полнота анализа", quality.get("analysis_completeness"), "quality_summary.analysis_completeness")
    sheet.add("q.detector", "Адекватность детектора", quality.get("detector_adequacy"), "quality_summary.detector_adequacy")
    sheet.add("q.formula", "Адекватность лейкоформулы", quality.get("formula_adequacy"), "quality_summary.formula_adequacy")
    sheet.add("q.unreadable", "Нечитаемых кропов", quality.get("unreadable_crop_count"), "quality_summary.unreadable_crop_count")
    for kind in ("RBC", "WBC", "Platelets", "total"):
        if kind in counts:
            sheet.add(f"q.count.{kind}", f"Обнаружено объектов: {kind}", counts[kind], f"quality_summary.cell_counts.{kind}")
    for probe in ("focus", "exposure", "stain"):
        sheet.add(
            f"q.assess.{probe}",
            f"Оценка «{probe}» выполнялась",
            quality.get(f"{probe}_assessment_available"),
            f"quality_summary.{probe}_assessment_available",
        )
    for index, warning in enumerate(quality.get("warnings") or [], start=1):
        sheet.add(
            f"q.warn.{index}",
            f"Ограничение {warning.get('code')}",
            warning.get("message"),
            f"quality_summary.warnings[{index - 1}]",
        )
    return sheet


def rbc_facts(bundle: dict) -> FactSheet:
    sheet = FactSheet("rbc")
    rbc = _cells_of(bundle, "RBC")
    patches = bundle.get("patches_analysis") or []

    sheet.add("rbc.total", "Эритроцитов проанализировано", len(rbc), "cells_analysis[canonical_type=RBC]")
    for role in ("sickle", "oval"):
        pt, kr, both = _brain_split(rbc, role)
        label = _EXPERT_LABELS[role]
        sheet.add(f"rbc.{role}.pytorch", f"{label}: отметил PyTorch", pt, f"cells_analysis[].expert_assessments[{role}/pytorch_brain]")
        sheet.add(f"rbc.{role}.keras", f"{label}: отметил Keras", kr, f"cells_analysis[].expert_assessments[{role}/keras_brain]")
        sheet.add(f"rbc.{role}.both", f"{label}: отметили оба стека", both, f"cells_analysis[].expert_assessments[{role}]")

    anemia_pt = sum(
        1
        for p in patches
        if any(a.get("brain_id") == "pytorch_brain" and a.get("candidate") for a in p.get("expert_assessments") or [])
    )
    anemia_kr = sum(
        1
        for p in patches
        if any(a.get("brain_id") == "keras_brain" and a.get("candidate") for a in p.get("expert_assessments") or [])
    )
    sheet.add("rbc.patches.total", "Патчей для анемического паттерна", len(patches), "patches_analysis")
    sheet.add("rbc.patches.pytorch", "Патчей отметил PyTorch", anemia_pt, "patches_analysis[].expert_assessments[pytorch_brain]")
    sheet.add("rbc.patches.keras", "Патчей отметил Keras", anemia_kr, "patches_analysis[].expert_assessments[keras_brain]")
    sheet.add(
        "rbc.patches.union",
        "Патчей в safety-union",
        sum(1 for p in patches if p.get("safety_union_candidate")),
        "patches_analysis[].safety_union_candidate",
    )
    return sheet


def wbc_facts(bundle: dict) -> FactSheet:
    sheet = FactSheet("wbc")
    wbc = _cells_of(bundle, "WBC")
    formula = (bundle.get("consensus_summary") or {}).get("wbc_formula") or {}

    sheet.add("wbc.total", "Лейкоцитов обнаружено", len(wbc), "cells_analysis[canonical_type=WBC]")
    sheet.add("wbc.denominator", "Знаменатель строгого консенсуса", formula.get("denominator"), "consensus_summary.wbc_formula.denominator")
    sheet.add("wbc.adequate", "Формула достаточна для оценки", formula.get("adequate"), "consensus_summary.wbc_formula.adequate")
    sheet.add(
        "wbc.excluded_all_like",
        "Клеток исключено blast-gate",
        formula.get("excluded_all_like_count"),
        "consensus_summary.wbc_formula.excluded_all_like_count",
    )
    sheet.add(
        "wbc.unresolved",
        "Клеток с неснятым расхождением",
        formula.get("unresolved_disagreement_count"),
        "consensus_summary.wbc_formula.unresolved_disagreement_count",
    )
    counts = formula.get("class_counts") or {}
    percentages = formula.get("class_percentages") or {}
    for name in formula.get("classes") or []:
        sheet.add(f"wbc.count.{name}", f"{name}: клеток", counts.get(name, 0), f"consensus_summary.wbc_formula.class_counts.{name}")
        sheet.add(f"wbc.pct.{name}", f"{name}: доля, %", percentages.get(name), f"consensus_summary.wbc_formula.class_percentages.{name}")

    pt, kr, both = _brain_split(wbc, "leukemia")
    sheet.add("wbc.all_like.pytorch", "ALL-подобный сигнал: PyTorch", pt, "cells_analysis[].expert_assessments[leukemia/pytorch_brain]")
    sheet.add("wbc.all_like.keras", "ALL-подобный сигнал: Keras", kr, "cells_analysis[].expert_assessments[leukemia/keras_brain]")
    sheet.add("wbc.all_like.both", "ALL-подобный сигнал: оба стека", both, "cells_analysis[].expert_assessments[leukemia]")

    # HemoAtlas (plan 15.1): a comparison with confirmed reference cells — hints, never a status.
    atlas = [c["reference_similarity"] for c in wbc if isinstance(c.get("reference_similarity"), dict)]
    if atlas:
        source = "cells_analysis[].reference_similarity"
        sheet.add("wbc.atlas.assessed", "HemoAtlas: лейкоцитов сравнено с атласом", len(atlas), source)
        sheet.add("wbc.atlas.unknown", "HemoAtlas: не похожи на клетки атласа", sum(bool(a.get("unknown_object")) for a in atlas), f"{source}.unknown_object")
        sheet.add("wbc.atlas.differs", "HemoAtlas: тип по атласу расходится с формулой", sum(bool(a.get("second_opinion_differs")) for a in atlas), f"{source}.second_opinion_differs")
        classes = Counter(a.get("atlas_class") for a in atlas if a.get("atlas_class"))
        for name, count in sorted(classes.items()):
            sheet.add(f"wbc.atlas.class.{name}", f"HemoAtlas: ближе всего к классу {name}, клеток", count, f"{source}.atlas_class")
        similar = Counter(item["label"] for a in atlas for item in a.get("similar", []))
        for name, count in sorted(similar.items()):
            sheet.add(f"wbc.atlas.similar.{name}", f"HemoAtlas: среди 5 похожих эталонов — {name}", count, f"{source}.similar[].label")
    return sheet


def platelet_facts(bundle: dict) -> FactSheet:
    sheet = FactSheet("platelets")
    plt = _cells_of(bundle, "Platelets")
    pt, kr, both = _brain_split(plt, "platelet_autoencoder")

    sheet.add("plt.total", "Тромбоцитов обнаружено", len(plt), "cells_analysis[canonical_type=Platelets]")
    sheet.add("plt.outlier.pytorch", "Аномальных по PyTorch", pt, "cells_analysis[].expert_assessments[platelet_autoencoder/pytorch_brain]")
    sheet.add("plt.outlier.keras", "Аномальных по Keras", kr, "cells_analysis[].expert_assessments[platelet_autoencoder/keras_brain]")
    sheet.add("plt.outlier.both", "Аномальных по обоим стекам", both, "cells_analysis[].expert_assessments[platelet_autoencoder]")
    sheet.add(
        "plt.compared",
        "MSE стеков сравнивались напрямую",
        (bundle.get("consensus_summary") or {}).get("platelet_mse_directly_compared"),
        "consensus_summary.platelet_mse_directly_compared",
    )
    return sheet


def consensus_facts(bundle: dict) -> FactSheet:
    """Facts every agent gets, because no opinion is valid without them."""

    sheet = FactSheet("consensus")
    consensus = bundle.get("consensus_summary") or {}

    sheet.add("c.status", "Статус консенсуса", consensus.get("status"), "consensus_summary.status")
    sheet.add("c.quality", "Качество решения", consensus.get("decision_quality"), "consensus_summary.decision_quality")
    sheet.add("c.agreement", "Техническое согласие стеков", consensus.get("technical_agreement"), "consensus_summary.technical_agreement")
    sheet.add("c.both_completed", "Оба стека завершились", consensus.get("both_brains_completed"), "consensus_summary.both_brains_completed")
    sheet.add("c.degraded", "Консенсус деградирован", consensus.get("degraded_consensus"), "consensus_summary.degraded_consensus")
    sheet.add("c.review_required", "Требуется ручная проверка", consensus.get("manual_review_required"), "consensus_summary.manual_review_required")
    for index, reason in enumerate(consensus.get("reasons") or [], start=1):
        sheet.add(
            f"c.reason.{index}",
            f"Причина {reason.get('code')} ({reason.get('severity')})",
            reason.get("message"),
            f"consensus_summary.reasons[{index - 1}]",
        )
    return sheet


#: How a history point is described to the agent. An imported result and an
#: analysed smear are not the same evidence, and an agent that could not tell
#: them apart would report a trend in examinations that never happened.
_HISTORY_KIND = {
    "case": "мазок проанализирован HemoScan",
    "prior_study": "результат импортирован из лаборатории, мазок не анализировался",
}


def history_facts(bundle: dict, history: list[dict]) -> FactSheet:
    """Prior studies for the same patient, oldest first."""

    sheet = FactSheet("history")
    sheet.add("h.count", "Предыдущих исследований", len(history), "analytics.patient_timeline")
    for index, point in enumerate(history, start=1):
        sheet.add(
            f"h.{index}.kind",
            f"Исследование {index}: происхождение",
            _HISTORY_KIND.get(str(point.get("kind") or "case"), "неизвестно"),
            "prior_studies.source / cases",
        )
        sheet.add(f"h.{index}.case", f"Исследование {index}: кейс", point.get("case_id"), "cases.case_id")
        sheet.add(f"h.{index}.status", f"Исследование {index}: статус", point.get("status"), "cases.consensus_status")
        for key, label in (("hb", "Hb"), ("mcv", "MCV"), ("wbc", "WBC"), ("plt", "PLT")):
            sheet.add(f"h.{index}.{key}", f"Исследование {index}: {label}", point.get(key), f"cases.cbc_{key}")
        sheet.add(f"h.{index}.oval", f"Исследование {index}: доля овалоцитов, %", point.get("oval_pct"), "bundle.cells_analysis[oval]")
        sheet.add(f"h.{index}.all_like", f"Исследование {index}: ALL-подобных клеток", point.get("all_like"), "bundle.cells_analysis[leukemia]")
    return sheet


def model_facts(bundle: dict) -> FactSheet:
    """Which checkpoints produced the evidence — the provenance an auditor needs."""

    sheet = FactSheet("models")
    for run in bundle.get("model_runs") or []:
        role = run.get("expert_role")
        sheet.add(
            f"m.{run.get('model_run_id')}",
            f"Модель №{run.get('model_number')} ({role}, {run.get('brain_id')})",
            f"{run.get('model_id')} v{run.get('model_version')}, {run.get('framework')}, {run.get('device')}, состояние {run.get('state')}",
            f"model_runs[{run.get('model_run_id')}]",
        )
    return sheet


def merge(*sheets: FactSheet) -> FactSheet:
    """One sheet covering several topics, for the safety and report passes."""

    combined = FactSheet("all")
    seen: set[str] = set()
    for sheet in sheets:
        for fact in sheet.facts:
            if fact.id in seen:
                continue
            seen.add(fact.id)
            combined.facts.append(fact)
    return combined
