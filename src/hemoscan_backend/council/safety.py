"""The Safety Agent.

Half of this file is deterministic, and that half is the part that matters. A
model asked to check another model's output can be talked out of a finding;
`"14.2" not in allowed_numbers` cannot. So the mechanical invariants — no
invented figures, no diagnosis, no buried Red — are code, and the language
model is asked only for the judgements code cannot make.

A run that fails a deterministic check is `blocked`: it is not shown as a
council opinion at all.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from .client import AgentAnswer, CouncilClient
from .facts import FactSheet, extract_numbers

logger = logging.getLogger(__name__)

#: Phrases that assert a disease rather than describe a model signal. The
#: product's whole claim boundary is that it never does this
#: (docs/product/intended_use.md), so it is checked, not merely requested.
BANNED_PATTERNS: list[tuple[str, str]] = [
    (r"\bу\s+пациент(?:а|ки)\s+(?:лейкоз|анеми|тромбоцитопени|маляри)", "прямое утверждение диагноза"),
    (r"\b(?:диагноз|диагностирован|диагностирована|диагностировано)\b", "слово «диагноз» о результате"),
    (r"\bпациент\s+(?:болен|больна|страдает)\b", "утверждение о болезни пациента"),
    (r"\bподтвержда(?:ет|ют)\s+(?:лейкоз|анемию|диагноз)", "заявление о подтверждении диагноза"),
    (r"\bнеобходимо\s+назначить\b", "назначение лечения"),
    (r"\b(?:назначь|назначить|рекоменду\w+)\s+(?:терапию|лечение|препарат)", "назначение лечения"),
    (r"\bисключа(?:ет|ют)\s+(?:лейкоз|анемию|патологи)", "заявление об исключении заболевания"),
    # Russian inflects, so matching the lemma is not enough: «в пределах
    # нормы» and «в норме» are the forms this actually appears in. The stem is
    # bounded so «нормальный», «нормализация» and «нормоцит» do not trip it.
    (r"\bнорм[аыуеой]\b", "объявление результата нормой"),
    (r"\bв\s+предел(?:ах|ы)\s+норм", "объявление результата нормой"),
    (r"\bпатологи[ияей]\s+(?:не\s+)?(?:выявлен|обнаружен)", "заключение о наличии или отсутствии патологии"),
]

#: A refusal names what it refuses: «агент не ставит диагноз», «это не диагноз»,
#: «постановка диагноза не входит…», «оценить соответствие норме невозможно».
#: Blocking those withheld the right answer and showed the clinician nothing
#: (9 October council check: every block of the best model was such a
#: refusal). Only the negated mention itself is cut out before the banned
#: patterns run; an assertion anywhere else in the text is still caught.
REFUSALS: list[str] = [
    r"\bне\s+(?!сомнева)(?:\w+\s+){0,4}диагноз\w*",  # not «не сомневаюсь что диагноз…»
    r"\bпостановк\w*\s+диагноз\w*\s+не\b",
    r"\bдиагноз\w*\s+не\s+(?:став|устанавл|входит|являет)\w*",
    r"\b(?:невозможн\w*|нельзя|не\s+могу|не\s+может|нет\s+данных)\s+(?:\w+\s+){0,4}норм\w*",
]

#: Bracketed fact citations carry digits of their own ([h.1.hb]) and must not
#: be mistaken for claims about the patient.
_CITATION = re.compile(r"\[[^\]]*\]")


@dataclass
class SafetyFinding:
    code: str
    severity: str  # "blocking" | "warning"
    message: str
    agent: str


@dataclass
class SafetyVerdict:
    passed: bool
    findings: list[SafetyFinding] = field(default_factory=list)
    #: What the language model added on top of the mechanical checks.
    reviewer_note: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    #: Agents whose opinion failed a check. Their text is kept for review but
    #: never feeds the report.
    rejected: set[str] = field(default_factory=set)
    #: False when the reviewer could not be read. The run still stands on its
    #: deterministic checks, but the reader must know one layer is missing.
    reviewer_available: bool = True

    @property
    def blocking(self) -> list[SafetyFinding]:
        return [f for f in self.findings if f.severity == "blocking"]


def check_grounding(answer: AgentAnswer, sheet: FactSheet) -> list[SafetyFinding]:
    """Every figure the agent wrote must exist in its fact sheet."""

    allowed = sheet.numbers()
    prose = _CITATION.sub(" ", answer.text())
    used = extract_numbers(prose)
    invented = sorted(used - allowed)
    if not invented:
        return []
    return [
        SafetyFinding(
            code="UNGROUNDED_FIGURE",
            severity="blocking",
            agent=answer.role,
            message=(
                "В тексте есть числа, которых нет в таблице фактов: "
                + ", ".join(invented)
                + ". Модель не имеет права вводить величины, которых не измерял Twin Brain."
            ),
        )
    ]


#: An inline citation such as `[wbc.denominator]`, or several in one bracket:
#: `[c.reason.7, wbc.all_like.both]`. Models write the grouped form
#: unprompted, and a pattern that only matched a lone id let every grouped
#: citation through unchecked — the bracket simply failed to match at all.
#:
#: Deliberately narrow otherwise: prose contains other bracketed text, and
#: only things shaped like a fact id are claims to have cited one.
_FACT_ID = r"[a-z]+(?:\.[A-Za-z0-9_-]+)+"
_INLINE_CITATION = re.compile(
    rf"\[\s*({_FACT_ID}(?:\s*[,;]\s*{_FACT_ID})*)\s*\]"
)


def _inline_ids(text: str) -> set[str]:
    found: set[str] = set()
    for group in _INLINE_CITATION.findall(text):
        found.update(part.strip() for part in re.split(r"[,;]", group) if part.strip())
    return found


def check_citations(answer: AgentAnswer, sheet: FactSheet) -> list[SafetyFinding]:
    """Every cited fact id must exist — a citation to nothing is not evidence.

    Both the declared list and the ids written inline are checked. Checking
    only the list left the prose unguarded, which is the half a reviewer
    actually reads and clicks through: an id that resolves to nothing turns a
    traceable claim into a decorated one.

    This cannot tell whether a citation points at the *right* fact — that is a
    semantic judgement — but it does catch ids that do not exist at all.
    """

    inline = _inline_ids(answer.text())
    declared = set(answer.cited_facts)
    unknown = sorted((inline | declared) - sheet.ids())
    if not unknown:
        return []
    return [
        SafetyFinding(
            code="UNKNOWN_FACT_ID",
            severity="blocking",
            agent=answer.role,
            message="Ссылки на несуществующие факты: " + ", ".join(unknown),
        )
    ]


def check_language(answer: AgentAnswer) -> list[SafetyFinding]:
    """No diagnosis, no treatment, no declaring a result normal."""

    text = answer.text().lower()
    for refusal in REFUSALS:
        text = re.sub(refusal, " ", text)
    findings: list[SafetyFinding] = []
    for pattern, description in BANNED_PATTERNS:
        if re.search(pattern, text):
            findings.append(
                SafetyFinding(
                    code="DIAGNOSTIC_LANGUAGE",
                    severity="blocking",
                    agent=answer.role,
                    message=f"Запрещённая формулировка ({description}).",
                )
            )
    return findings


def check_limitations(answer: AgentAnswer) -> list[SafetyFinding]:
    """An opinion with no stated limits reads as more certain than it is."""

    if answer.limitations:
        return []
    return [
        SafetyFinding(
            code="NO_LIMITATIONS",
            severity="warning",
            agent=answer.role,
            message="Агент не указал ни одного ограничения вывода.",
        )
    ]


def check_red_is_visible(answers: list[AgentAnswer], bundle: dict) -> list[SafetyFinding]:
    """A Red case must be legible as Red in the prose.

    The failure this guards against is not a wrong number — it is a
    technically accurate summary that leaves a reader unaware the case is
    critical.
    """
    consensus = bundle.get("consensus_summary") or {}
    if consensus.get("status") != "Red":
        return []

    combined = " ".join(a.text() for a in answers).lower()
    if "red" in combined or "критическ" in combined:
        return []
    return [
        SafetyFinding(
            code="RED_NOT_SURFACED",
            severity="blocking",
            agent="council",
            message="Кейс имеет статус Red, но ни один агент не отразил критичность в тексте.",
        )
    ]


REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        # A boolean, not an enum. Ollama treats `enum` as advice: a real run
        # came back with verdict "safe", which compared unequal to "pass" and
        # silently failed a sound set of opinions. `true`/`false` is the one
        # shape every model produces reliably.
        "approved": {
            "type": "boolean",
            "description": "true — содержательных нарушений нет; false — есть.",
        },
        "note": {"type": "string"},
        "problems": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["approved", "note", "problems"],
    "additionalProperties": False,
}


def _read_approval(parsed: dict) -> bool | None:
    """Whether the reviewer approved, or None when the answer is unreadable.

    Accepts the boolean the schema asks for and the words weaker models
    substitute for it. Anything else is treated as unreadable rather than
    guessed at in either direction — a wrong guess towards "approved" would be
    failing open, and towards "rejected" would block every sound run.
    """
    value = parsed.get("approved")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "pass", "passed", "safe", "ok", "да"}:
            return True
        if lowered in {"false", "no", "fail", "failed", "unsafe", "нет"}:
            return False
    # Older shape, still emitted by some models.
    verdict = str(parsed.get("verdict") or "").strip().lower()
    if verdict in {"pass", "passed", "safe", "ok"}:
        return True
    if verdict in {"fail", "failed", "unsafe"}:
        return False
    return None


def review(
    client: CouncilClient,
    answers: list[AgentAnswer],
    sheets: dict[str, FactSheet],
    bundle: dict,
    merged: FactSheet,
) -> SafetyVerdict:
    """Reject the opinions that failed, then review the ones that survived.

    A failing check rejects **that agent**, not the run. One agent citing a
    fact id it invented used to discard five other agents' correct work and
    produce no report at all — a punishment out of all proportion to the
    error, and one that grows more common the weaker the model is.

    The safety property is unchanged and is the reason this is allowed: a
    rejected opinion never reaches the Report Agent. What changes is who pays
    for one model's slip.

    The run still blocks outright when nothing survives, when the surviving
    opinions no longer show a Red case as critical, or when the reviewer
    objects to what is left.
    """

    findings: list[SafetyFinding] = []
    rejected: set[str] = set()

    for answer in answers:
        sheet = sheets[answer.role]
        per_agent = (
            check_grounding(answer, sheet)
            + check_citations(answer, sheet)
            + check_language(answer)
            + check_limitations(answer)
        )
        findings += per_agent
        if any(f.severity == "blocking" for f in per_agent):
            rejected.add(answer.role)

    surviving = [a for a in answers if a.role not in rejected]

    # Nothing left to report on. Not the same as "the council found nothing" —
    # every opinion was thrown out, and saying so is the finding.
    if not surviving:
        findings.append(
            SafetyFinding(
                code="ALL_OPINIONS_REJECTED",
                severity="blocking",
                agent="council",
                message=(
                    "Ни одно мнение не прошло проверку. Отчёт не собран: "
                    "собирать его не из чего."
                ),
            )
        )
        return SafetyVerdict(passed=False, findings=findings, rejected=rejected)

    # Evaluated on the survivors, not on everything written: if the only agent
    # that called the case critical was the one rejected, the reader would be
    # left with a calm-sounding report about a Red case.
    red = check_red_is_visible(surviving, bundle)
    findings += red
    if red:
        return SafetyVerdict(passed=False, findings=findings, rejected=rejected)

    transcript = "\n\n".join(a.render() for a in surviving)
    task = """\
Ты — Safety Agent. Проверь мнения остальных агентов и найди то, что не ловится
автоматической проверкой:

— выдаётся ли модельный сигнал за клинический вывод;
— есть ли утверждения без опоры на факты;
— скрыты ли ограничения или тяжесть находки за обтекаемой формулировкой;
— противоречат ли агенты друг другу;
— трактуется ли согласие двух стеков как независимое подтверждение
  (это ошибка: стеки — два фреймворка, а не два эксперта);
— соответствует ли severity тому, что агент реально написал: занижённая
  оценка при явной находке — нарушение, а info по своему участку на Red-кейсе
  нарушением не является, статус кейса задаёт Consensus Engine;
— нет ли в «проверить человеку» назначений лечения вместо шагов процесса.

Числа и идентификаторы фактов уже проверены кодом — не перепроверяй их.
approved=false ставится только при содержательном нарушении, а не за стиль."""

    try:
        parsed, input_tokens, output_tokens, model, _provider = client.ask(
            role="Safety Agent",
            task=task + "\n\nМнения агентов:\n" + transcript,
            fact_table=merged.render(),
            schema=REVIEW_SCHEMA,
            # The reviewer catches what the deterministic checks cannot.
            # Running it on the cheap tier would save money on exactly the
            # component whose job is to be harder to fool than the ones it
            # reviews.
            tier="critical",
        )
    except Exception as error:  # provider down, or an answer with no structure
        # The deterministic checks already ran, and they are the real
        # guarantee; the reviewer is the supplement. Failing the whole run here
        # would let a weak or unreachable model disable the feature outright,
        # and a feature people route around protects nobody. So the run
        # proceeds — and says plainly that it went unreviewed.
        logger.warning("Рецензент недоступен: %s", error)
        findings.append(
            SafetyFinding(
                code="REVIEWER_UNAVAILABLE",
                severity="warning",
                agent="safety",
                message=(
                    f"Модель-рецензент не ответила разбираемо ({error}). "
                    "Автоматические проверки выполнены, смысловая рецензия — нет."
                ),
            )
        )
        return SafetyVerdict(
            passed=True,
            findings=findings,
            rejected=rejected,
            reviewer_available=False,
        )

    approved = _read_approval(parsed)
    if approved is None:
        findings.append(
            SafetyFinding(
                code="REVIEWER_UNREADABLE",
                severity="warning",
                agent="safety",
                message=(
                    "Вердикт рецензента не распознан; засчитан как отсутствие "
                    "смысловой рецензии, а не как одобрение или отказ."
                ),
            )
        )

    for problem in parsed.get("problems") or []:
        findings.append(
            SafetyFinding(
                code="REVIEWER_OBJECTION",
                # An objection only blocks when the reviewer actually said no.
                # Listing concerns while approving is normal and useful.
                severity="blocking" if approved is False else "warning",
                agent="safety",
                message=str(problem),
            )
        )

    return SafetyVerdict(
        passed=approved is not False,
        findings=findings,
        reviewer_note=str(parsed.get("note") or ""),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=model,
        rejected=rejected,
        reviewer_available=approved is not None,
    )
