"""Ask Your Smear: one question about one sealed bundle.

The same machinery as the council, narrowed to a single turn. That is
deliberate — a chat is where a grounded system is most likely to drift, because
each answer sounds like it inherits the authority of the one before it. So
every answer is re-grounded against the fact table from scratch and re-checked
by the same deterministic rules; nothing carries over except the words on
screen.

"I do not have that fact" is a first-class answer. Forcing prose out of a
question the bundle cannot answer is precisely how invention starts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import agents as agents_mod
from . import facts as facts_mod
from . import safety as safety_mod
from .client import AgentAnswer, CouncilClient, CouncilUnavailable
from .facts import FactSheet

ASK_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {
            "type": "boolean",
            "description": "Есть ли в таблице фактов всё нужное для ответа.",
        },
        "answer": {
            "type": "string",
            "description": (
                "Ответ по фактам, каждое утверждение с идентификатором факта. "
                "Если answerable=false — объясни, каких данных не хватает."
            ),
        },
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fact_id": {
                        "type": "string",
                        "description": "Идентификатор факта из таблицы.",
                    },
                    "note": {
                        "type": "string",
                        "description": "Чем этот факт отвечает на вопрос.",
                    },
                },
                "required": ["fact_id", "note"],
                "additionalProperties": False,
            },
            "description": (
                "Факты, на которых стоит ответ. Только идентификатор — "
                "значение и путь подставит система."
            ),
        },
        "cited_facts": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Идентификаторы использованных фактов.",
        },
        "limitations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Что этот ответ не позволяет утверждать.",
        },
    },
    "required": ["answerable", "answer", "evidence", "cited_facts", "limitations"],
    "additionalProperties": False,
}

TASK = """\
Ответь на вопрос врача по этому кейсу, опираясь только на таблицу фактов.

Если в таблице нет данных для ответа — поставь answerable=false и прямо
напиши, каких фактов не хватает. Это правильный ответ, а не неудача: лучше
сказать «этого нет в бандле», чем оценить.

Отвечай коротко и по делу. Каждое утверждение — с идентификатором факта
в квадратных скобках."""


@dataclass
class Answer:
    question: str
    answerable: bool
    answer: str
    cited_facts: list[str] = field(default_factory=list)
    #: Evidence rows built from the fact sheet, not from the model's prose.
    evidence: list[dict] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    #: Blocking findings. A non-empty list means the answer is withheld.
    findings: list[dict] = field(default_factory=list)
    blocked: bool = False
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0

    def as_dict(self) -> dict:
        return {
            "question": self.question,
            "answerable": self.answerable,
            # A blocked answer is never returned as text. Showing it with a
            # warning attached would put the unvalidated claim in front of the
            # reader anyway, which is the thing the check exists to prevent.
            "answer": "" if self.blocked else self.answer,
            "cited_facts": [] if self.blocked else self.cited_facts,
            "evidence": [] if self.blocked else self.evidence,
            "limitations": [] if self.blocked else self.limitations,
            "blocked": self.blocked,
            "findings": self.findings,
            "model": self.model,
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
            },
            "research_only_notice": (
                "Ответ — интерпретация модельного сигнала по запечатанному "
                "Case Bundle, а не диагноз."
            ),
        }


def full_sheet(bundle: dict, history: list[dict]) -> FactSheet:
    """Everything about this case a question may draw on.

    Wider than any single agent's slice, because a clinician's question does
    not respect the council's division of labour — but still only the fact
    table, never the bundle itself.
    """
    return facts_mod.merge(
        facts_mod.consensus_facts(bundle),
        facts_mod.quality_facts(bundle),
        facts_mod.rbc_facts(bundle),
        facts_mod.wbc_facts(bundle),
        facts_mod.platelet_facts(bundle),
        facts_mod.history_facts(bundle, history),
        facts_mod.model_facts(bundle),
    )


def ask(
    client: CouncilClient,
    bundle: dict,
    question: str,
    *,
    history: list[dict] | None = None,
    previous: list[dict] | None = None,
) -> Answer:
    """Answer one question, or refuse to."""

    sheet = full_sheet(bundle, history or [])

    # Earlier turns are context for what is being asked, never a source of
    # facts: the model is told plainly that only the table counts.
    conversation = ""
    if previous:
        recent = previous[-4:]
        conversation = "\n\nПредыдущие вопросы и ответы (только для контекста, "
        conversation += "фактами не являются):\n" + "\n".join(
            f"В: {t.get('question', '')}\nО: {t.get('answer', '')}" for t in recent
        )

    parsed, input_tokens, output_tokens, model, _provider = client.ask(
        role="Ask Your Smear",
        task=f"{TASK}{conversation}\n\nВопрос врача:\n{question}",
        fact_table=sheet.render(),
        schema=ASK_SCHEMA,
        # A clinician reads this directly, with no council around it to catch
        # a weak answer, so it runs on the same tier as the report.
        tier="critical",
    )

    refs = agents_mod.parse_evidence_refs(parsed)
    result = Answer(
        question=question,
        answerable=bool(parsed.get("answerable")),
        answer=str(parsed.get("answer") or ""),
        cited_facts=[fact_id for fact_id, _ in refs],
        evidence=[
            item.as_dict() for item in agents_mod.materialise_evidence(refs, sheet)
        ],
        limitations=[str(x) for x in parsed.get("limitations") or []],
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    # The same rules as the council. An answer in a chat window is not held to
    # a lower standard than one in a report — if anything the opposite, since
    # nothing else is on screen to qualify it.
    as_answer = AgentAnswer(
        role="ask",
        summary=result.answer,
        findings=[],
        limitations=result.limitations,
        cited_facts=result.cited_facts,
    )
    checks = (
        safety_mod.check_grounding(as_answer, sheet)
        + safety_mod.check_citations(as_answer, sheet)
        + safety_mod.check_language(as_answer)
    )
    result.findings = [
        {"code": f.code, "severity": f.severity, "message": f.message} for f in checks
    ]
    result.blocked = any(f.severity == "blocking" for f in checks)
    return result


__all__ = ["Answer", "ask", "full_sheet", "CouncilUnavailable"]
