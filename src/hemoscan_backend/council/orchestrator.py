"""Decides which agents run, from the bundle alone.

Deliberately contains no LLM call. Which specialists a case needs is a
function of what the Twin Brain found, and that question has a right answer
the Consensus Engine already computed — asking a model to guess it would add
a failure mode without adding information, and would make two runs over the
same bundle able to disagree about what was even examined.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Plan:
    """Which agents to run over one bundle, and why."""

    case_id: str
    run_quality_agent: bool
    run_rbc_agent: bool
    run_wbc_agent: bool
    run_platelet_agent: bool
    run_history_agent: bool
    run_protocol_agent: bool
    requires_safety_validation: bool
    #: One line per decision, so the plan can be shown rather than trusted.
    rationale: dict[str, str] = field(default_factory=dict)

    def agents(self) -> list[str]:
        return [
            name
            for name, enabled in (
                ("quality", self.run_quality_agent),
                ("rbc", self.run_rbc_agent),
                ("wbc", self.run_wbc_agent),
                ("platelet", self.run_platelet_agent),
                ("history", self.run_history_agent),
                ("protocol", self.run_protocol_agent),
            )
            if enabled
        ]

    def as_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "plan": {
                "run_quality_agent": self.run_quality_agent,
                "run_rbc_agent": self.run_rbc_agent,
                "run_wbc_agent": self.run_wbc_agent,
                "run_platelet_agent": self.run_platelet_agent,
                "run_history_agent": self.run_history_agent,
                "run_protocol_agent": self.run_protocol_agent,
                "requires_safety_validation": self.requires_safety_validation,
            },
            "rationale": self.rationale,
        }


def _counts(bundle: dict) -> dict:
    return (bundle.get("quality_summary") or {}).get("cell_counts") or {}


def build_plan(bundle: dict, *, history_length: int = 0) -> Plan:
    """Choose the agents this case actually needs.

    An agent with nothing to read is not cheap neutrality — it produces a
    paragraph of hedged prose about zero objects, which is exactly the kind of
    confident emptiness this system exists to avoid. So each specialist is
    gated on there being evidence for it to read.
    """

    counts = _counts(bundle)
    quality = bundle.get("quality_summary") or {}
    consensus = bundle.get("consensus_summary") or {}
    rationale: dict[str, str] = {}

    rbc = int(counts.get("RBC") or 0)
    wbc = int(counts.get("WBC") or 0)
    platelets = int(counts.get("Platelets") or 0)
    patches = len(bundle.get("patches_analysis") or [])

    run_rbc = rbc > 0 or patches > 0
    rationale["rbc"] = (
        f"эритроцитов {rbc}, патчей {patches}" if run_rbc else "эритроцитов и патчей нет"
    )

    run_wbc = wbc > 0
    rationale["wbc"] = f"лейкоцитов {wbc}" if run_wbc else "лейкоцитов не обнаружено"

    run_platelet = platelets > 0
    rationale["platelet"] = (
        f"тромбоцитов {platelets}" if run_platelet else "тромбоцитов не обнаружено"
    )

    run_history = history_length > 0
    rationale["history"] = (
        f"предыдущих исследований {history_length}"
        if run_history
        else "предыдущих исследований у пациента нет"
    )

    # Quality always runs. If the material was unreadable that is the single
    # most important thing to say about the case, and it is exactly the case
    # where every other agent has nothing to work with.
    rationale["quality"] = "выполняется всегда: пригодность материала определяет вес остальных выводов"

    # The protocol agent looks up laboratory SOPs, which only matter once
    # there is something to act on.
    status = consensus.get("status")
    run_protocol = status in ("Red", "Yellow") or bool(consensus.get("manual_review_required"))
    rationale["protocol"] = (
        f"статус {status}, требуется ручная проверка" if run_protocol else f"статус {status}, регламент не задействован"
    )

    return Plan(
        case_id=str(bundle.get("case_id") or ""),
        run_quality_agent=True,
        run_rbc_agent=run_rbc,
        run_wbc_agent=run_wbc,
        run_platelet_agent=run_platelet,
        run_history_agent=run_history,
        run_protocol_agent=run_protocol,
        # Not conditional. A safety pass that only runs on cases someone
        # already suspected would miss precisely the ones worth catching.
        requires_safety_validation=True,
        rationale=rationale
        | {
            "safety": "выполняется всегда: проверка обязательна независимо от статуса",
            "input_readable": str(quality.get("input_readable")),
        },
    )
