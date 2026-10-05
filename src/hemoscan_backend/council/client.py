"""The client the council speaks through.

One place that knows the house rules, the token ceiling, and which tier of
model answers which agent. Agents supply their task and fact sheet; nothing
else about how a model is called varies between them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from threading import BoundedSemaphore
from typing import Any

from ..config import get_settings
from . import providers as providers_mod
from .providers import LLMProvider, ProviderUnavailable

logger = logging.getLogger(__name__)


class CouncilUnavailable(RuntimeError):
    """No provider configured, or one could not be reached."""


#: Prepended to every agent prompt. These are the rules that make a council
#: opinion admissible at all — an agent that breaks them is not producing a
#: weaker answer, it is producing an inadmissible one.
HOUSE_RULES = """\
Ты — специализированный агент в системе HemoScan LabOS, работающей с мазками
периферической крови.

Незыблемые правила:

1. Ты НЕ ставишь диагноз и не называешь заболевание. Ты описываешь модельный
   сигнал и его ограничения. Формулировки вида «у пациента лейкоз» запрещены;
   допустимо «модель отметила ALL-подобный сигнал в N клетках».
2. Ты используешь ТОЛЬКО факты из переданной таблицы. Любое число в твоём
   ответе обязано встречаться в таблице фактов. Если нужного факта нет —
   так и напиши, не оценивай и не додумывай.
3. Каждое утверждение сопровождается идентификатором факта в квадратных
   скобках, например [wbc.denominator].
4. Ты не изменяешь и не оспариваешь решение Consensus Engine. Статус кейса —
   данность; ты объясняешь его, а не пересматриваешь.
5. Ограничения важнее выводов. Если материала недостаточно, это и есть
   главный вывод.
6. Не объявляй результат нормой и не пиши, что патология исключена.
7. Пиши по-русски, по делу, без вводных оборотов.
8. В поле evidence указывай ТОЛЬКО идентификатор факта и пояснение, зачем он
   нужен. Значение и путь подставит система: не переписывай цифры руками.
9. severity — это оценка твоего собственного участка, а не статус кейса.
   Тромбоцитарный агент вправе поставить info на кейсе со статусом Red, если
   в тромбоцитарном звене ничего критического нет.
10. recommended_human_review — только шаги рабочего процесса: пересмотреть
   такие-то клетки, повторить мазок, сверить с ОАК. Никаких назначений.
"""


#: How serious the agent judges its *own* domain to be.
#:
#: Deliberately not the Green/Yellow/Red vocabulary. The Consensus Engine owns
#: those words, and an agent that answered in them would read as a second
#: opinion on the case status — which rule 4 forbids it from having. A Platelet
#: Agent may honestly report `info` on a case the engine called Red, because it
#: is speaking about platelets and not about the case.
SEVERITY_VALUES: tuple[str, ...] = ("info", "attention", "critical")
CONFIDENCE_VALUES: tuple[str, ...] = ("limited", "moderate", "high")

#: What a missing or unreadable field becomes. A weak model that omits severity
#: has not made a judgement, and inventing one for it would be the invention
#: this whole design exists to prevent. Confidence falls back to `limited`
#: because understating certainty is the safe direction to be wrong in.
_SEVERITY_DEFAULT = "unknown"
_CONFIDENCE_DEFAULT = "limited"

_SEVERITY_SYNONYMS: dict[str, str] = {
    "info": "info", "informational": "info", "low": "info", "none": "info",
    "minor": "info", "green": "info",
    "attention": "attention", "medium": "attention", "moderate": "attention",
    "warning": "attention", "yellow": "attention", "elevated": "attention",
    "critical": "critical", "high": "critical", "severe": "critical",
    "red": "critical", "urgent": "critical",
}
_CONFIDENCE_SYNONYMS: dict[str, str] = {
    "limited": "limited", "low": "limited", "weak": "limited", "poor": "limited",
    "moderate": "moderate", "medium": "moderate", "partial": "moderate",
    "high": "high", "strong": "high", "good": "high",
}


def normalise_severity(value: Any) -> str:
    """Read the agent's severity, or record that it did not give one."""
    if isinstance(value, str):
        return _SEVERITY_SYNONYMS.get(value.strip().lower(), _SEVERITY_DEFAULT)
    return _SEVERITY_DEFAULT


def normalise_confidence(value: Any) -> str:
    if isinstance(value, str):
        return _CONFIDENCE_SYNONYMS.get(value.strip().lower(), _CONFIDENCE_DEFAULT)
    return _CONFIDENCE_DEFAULT


@dataclass(frozen=True)
class EvidenceItem:
    """One fact an agent leaned on, materialised from the sheet.

    The agent supplies `fact_id` and `note` and nothing else. `label`, `value`
    and `source` are looked up server-side, so an evidence row cannot carry a
    figure the Twin Brain did not produce — the model has no way to write one.
    """

    fact_id: str
    label: str
    value: str
    #: Path into the Case Bundle, so the Evidence Chain can be followed.
    source: str
    #: The agent's own words about why this fact matters.
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "fact_id": self.fact_id,
            "label": self.label,
            "value": self.value,
            "source": self.source,
            "note": self.note,
        }


@dataclass
class AgentAnswer:
    """One agent's structured output."""

    role: str
    summary: str
    findings: list[str]
    limitations: list[str]
    cited_facts: list[str]
    #: The agent's read of its own domain. Never the case status.
    severity: str = _SEVERITY_DEFAULT
    confidence: str = _CONFIDENCE_DEFAULT
    #: Materialised server-side from `evidence_refs`; empty until then.
    evidence: list[EvidenceItem] = field(default_factory=list)
    #: Raw `(fact_id, note)` pairs as the model wrote them, before lookup.
    evidence_refs: list[tuple[str, str]] = field(default_factory=list)
    #: Workflow steps for a human, never treatment.
    recommended_human_review: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    #: Which model actually answered, so a reviewer can weigh the opinion.
    model: str = ""
    provider: str = ""

    def text(self) -> str:
        """Everything the agent wrote, for the grounding check.

        Includes the evidence notes and the review steps. Leaving either out
        would let a model put a figure it invented — or a diagnosis — in a
        field no deterministic check reads.
        """
        return "\n".join(
            [
                self.summary,
                *self.findings,
                *self.limitations,
                *self.recommended_human_review,
                *(note for _, note in self.evidence_refs),
            ]
        )

    def render(self) -> str:
        """This opinion as the reviewer and the report writer see it.

        One renderer for both, so the safety pass can never be reviewing a
        different text from the one the report was built out of.
        """
        lines = [
            f"[{self.role}] severity={self.severity} confidence={self.confidence}",
            self.summary,
        ]
        if self.findings:
            lines += [f"- {x}" for x in self.findings]
        if self.evidence:
            lines.append("Доказательства:")
            lines += [
                f"- [{item.fact_id}] {item.label}: {item.value}"
                + (f" — {item.note}" if item.note else "")
                for item in self.evidence
            ]
        lines.append("Ограничения:")
        lines += [f"- {x}" for x in self.limitations] or ["- не указаны"]
        if self.recommended_human_review:
            lines.append("Предлагает проверить человеку:")
            lines += [f"- {x}" for x in self.recommended_human_review]
        return "\n".join(lines)


#: Every agent returns this shape. Free-form prose would have to be parsed,
#: and a parser that fails open would let an unvalidated opinion through.
#:
#: Every property is listed in `required` because OpenAI's strict mode demands
#: it. The *parser* is forgiving where the schema is not: a model that omits
#: severity gets `unknown`, not a rejected opinion. Ollama treats this schema
#: as advice, and losing a sound opinion over a missing enum would trade real
#: information for a tidier contract.
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "Один абзац: что показал модельный сигнал по этой теме.",
        },
        "severity": {
            "type": "string",
            "enum": list(SEVERITY_VALUES),
            "description": (
                "Насколько серьёзна картина в твоём домене: info, attention или "
                "critical. Это не статус кейса — его задаёт Consensus Engine."
            ),
        },
        "confidence": {
            "type": "string",
            "enum": list(CONFIDENCE_VALUES),
            "description": (
                "Насколько материал позволяет опираться на твой вывод: "
                "limited, moderate или high."
            ),
        },
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fact_id": {
                        "type": "string",
                        "description": "Идентификатор факта из таблицы, например wbc.denominator.",
                    },
                    "note": {
                        "type": "string",
                        "description": "Почему этот факт важен. Не повторяй само значение.",
                    },
                },
                "required": ["fact_id", "note"],
                "additionalProperties": False,
            },
            "description": (
                "Факты, на которые ты опираешься. Указывай только идентификатор: "
                "значение и путь подставит система."
            ),
        },
        "findings": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Наблюдения, каждое с идентификатором факта в квадратных скобках.",
        },
        "limitations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Что этот вывод не позволяет утверждать и почему.",
        },
        "recommended_human_review": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Что проверить человеку: шаги рабочего процесса, а не лечение "
                "и не назначения."
            ),
        },
        "cited_facts": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Идентификаторы использованных фактов.",
        },
    },
    "required": [
        "summary",
        "severity",
        "confidence",
        "evidence",
        "findings",
        "limitations",
        "recommended_human_review",
        "cited_facts",
    ],
    "additionalProperties": False,
}


@dataclass
class TierConfig:
    provider: str
    model: str


@dataclass
class CouncilClient:
    """Routes each call to the tier its agent belongs to."""

    _providers: dict[str, LLMProvider] = field(default_factory=dict)
    _tiers: dict[str, TierConfig] = field(default_factory=dict)
    _token_budgets: dict[str, int] = field(default_factory=dict)
    _model_gates: dict[tuple[str, str], BoundedSemaphore] = field(
        default_factory=dict
    )
    _max_tokens: int = 4000
    _request_timeout_seconds: float = 60.0
    _effort: str = "high"

    def __init__(self) -> None:
        settings = get_settings()
        if not settings.council_enabled:
            raise CouncilUnavailable(
                "Виртуальный консилиум отключён политикой развёртывания "
                "или не настроены ключи провайдеров."
            )

        self._tiers = {
            "light": TierConfig(
                settings.council_light_provider, settings.council_light_model
            ),
            "specialist": TierConfig(
                settings.council_specialist_provider, settings.council_specialist_model
            ),
            "critical": TierConfig(
                settings.council_critical_provider, settings.council_critical_model
            ),
        }
        self._max_tokens = settings.council_max_tokens
        self._token_budgets = {
            "__agent__": settings.council_agent_max_tokens,
            "Safety Agent": settings.council_safety_max_tokens,
            "Report Agent": settings.council_report_max_tokens,
            "Ask Your Smear": settings.council_ask_max_tokens,
        }
        self._request_timeout_seconds = settings.council_request_timeout_seconds
        self._model_gates = {}
        for tier in self._tiers.values():
            self._model_gates.setdefault(
                (tier.provider, tier.model),
                BoundedSemaphore(settings.council_parallel_per_model),
            )
        self._effort = settings.council_effort
        self._providers = {}

        # Built up front, not lazily: a run that discovers halfway through
        # that the safety reviewer's key is missing has already spent money
        # producing opinions it can never validate.
        for tier in self._tiers.values():
            if tier.provider not in self._providers:
                try:
                    self._providers[tier.provider] = providers_mod.build(
                        tier.provider,
                        settings.council_key(tier.provider),
                        base_url=settings.ollama_base_url,
                        request_timeout_seconds=(
                            settings.council_request_timeout_seconds
                        ),
                    )
                except ProviderUnavailable as error:
                    raise CouncilUnavailable(str(error)) from error

    def tier_of(self, tier: str) -> TierConfig:
        return self._tiers[tier]

    def ask(
        self,
        *,
        role: str,
        task: str,
        fact_table: str,
        schema: dict[str, Any] | None = None,
        effort: str | None = None,
        tier: str = "specialist",
    ) -> tuple[dict, int, int, str, str]:
        """Run one agent. Returns the answer, usage, and who answered."""

        config = self._tiers[tier]
        provider = self._providers[config.provider]
        role_budget = self._token_budgets.get(
            role,
            self._token_budgets["__agent__"],
        )
        output_budget = min(self._max_tokens, role_budget)
        gate = self._model_gates[(config.provider, config.model)]
        prompt = (
            f"Задача агента «{role}»:\n{task}\n\n"
            f"Таблица фактов (единственный допустимый источник чисел):\n{fact_table}"
        )

        if not gate.acquire(timeout=self._request_timeout_seconds):
            raise CouncilUnavailable(
                f"Агент «{role}»: модель {config.model} не освободила "
                f"очередь за {self._request_timeout_seconds:g} с."
            )
        try:
            try:
                completion = provider.complete(
                    system=HOUSE_RULES,
                    prompt=prompt,
                    schema=schema or ANSWER_SCHEMA,
                    model=config.model,
                    max_tokens=output_budget,
                    effort=effort or self._effort,
                )
            except ProviderUnavailable as error:
                raise CouncilUnavailable(f"Агент «{role}»: {error}") from error
        finally:
            gate.release()

        return (
            completion.parsed,
            completion.input_tokens,
            completion.output_tokens,
            completion.model,
            completion.provider,
        )
