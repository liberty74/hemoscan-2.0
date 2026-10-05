"""The Report Agent: one report for the technician, one for the doctor.

The two differ in what they are *for*, not in how much they hedge. The short
report answers "what do I do with this slide now"; the detailed one carries
the evidence and its limits so a clinician can weigh it. Neither is allowed to
be a softer version of the other — the same facts, the same caveats.
"""

from __future__ import annotations

from dataclasses import dataclass

from .client import AgentAnswer, CouncilClient
from .facts import FactSheet

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "short_report": {
            "type": "string",
            "description": "Для лаборанта: 3–5 предложений, что с этим мазком делать дальше.",
        },
        "detailed_report": {
            "type": "string",
            "description": "Для врача: развёрнутый разбор с ограничениями.",
        },
        "key_findings": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Ключевые наблюдения, каждое с идентификатором факта.",
        },
        "limitations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Что этот отчёт не позволяет утверждать.",
        },
        "recommended_next_steps": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Действия рабочего процесса — не назначения лечения.",
        },
    },
    "required": [
        "short_report",
        "detailed_report",
        "key_findings",
        "limitations",
        "recommended_next_steps",
    ],
    "additionalProperties": False,
}


@dataclass
class Report:
    short_report: str
    detailed_report: str
    key_findings: list[str]
    limitations: list[str]
    recommended_next_steps: list[str]
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""

    def text(self) -> str:
        return "\n".join(
            [
                self.short_report,
                self.detailed_report,
                *self.key_findings,
                *self.limitations,
                *self.recommended_next_steps,
            ]
        )


def build(
    client: CouncilClient,
    answers: list[AgentAnswer],
    merged: FactSheet,
    bundle: dict,
) -> Report:
    status = (bundle.get("consensus_summary") or {}).get("status")
    transcript = "\n\n".join(a.render() for a in answers)

    task = f"""\
Собери два отчёта по кейсу со статусом консенсуса «{status}».

short_report — для лаборанта. 3–5 предложений: пригоден ли материал, что
показал модельный сигнал, и что делать с этим мазком дальше по рабочему
процессу. Без разбора отдельных клеток.

detailed_report — для врача. Разбор по звеньям (эритроциты, лейкоциты,
тромбоциты), где стеки разошлись, насколько представителен знаменатель
формулы, и чего эти данные не позволяют утверждать.

recommended_next_steps — только шаги рабочего процесса: повторный мазок,
приоритетная ручная оценка, сопоставление с ОАК, привлечение второго врача.
Никаких назначений лечения и никаких диагнозов.

Короткий отчёт не должен быть «мягче» подробного: если находка критическая,
это видно в обоих. Ограничения переносятся в оба отчёта, а не только в
подробный.

Мнения агентов:
{transcript}"""

    parsed, input_tokens, output_tokens, model, _provider = client.ask(
        role="Report Agent",
        task=task,
        fact_table=merged.render(),
        schema=REPORT_SCHEMA,
        # This is the text a clinician reads. It is grounded-checked like any
        # other, but "safe" and "clear enough to act on" are different bars.
        tier="critical",
    )
    return Report(
        short_report=str(parsed.get("short_report") or ""),
        detailed_report=str(parsed.get("detailed_report") or ""),
        key_findings=[str(x) for x in parsed.get("key_findings") or []],
        limitations=[str(x) for x in parsed.get("limitations") or []],
        recommended_next_steps=[str(x) for x in parsed.get("recommended_next_steps") or []],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=model,
    )
