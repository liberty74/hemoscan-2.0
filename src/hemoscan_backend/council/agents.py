"""The specialist agents.

Each is a task description plus the slice of the fact table it may read. The
narrowness is the point: an agent that can only see platelet facts cannot
write a sentence about blasts, so the fact sheet is the containment, not the
prompt's good manners.

Which slice each agent gets is declared in `permissions.py` and read from
there, never restated here.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import permissions as permissions_mod
from .client import (
    AgentAnswer,
    CouncilClient,
    EvidenceItem,
    normalise_confidence,
    normalise_severity,
)
from .facts import FactSheet


@dataclass(frozen=True)
class AgentSpec:
    name: str
    title: str
    task: str
    #: Mechanical agents run cheaper; judgement-heavy ones do not.
    effort: str = "high"
    #: Which model tier answers. Every specialist's prose is verified figure
    #: by figure against its fact table, which is what makes a cheaper model
    #: acceptable here and nowhere else. `light` is for the agents whose work
    #: is counting rather than weighing — the deterministic checks cover them
    #: completely, so the smallest model costs a duller sentence, not a claim.
    tier: str = "specialist"


QUALITY_AGENT = AgentSpec(
    name="quality",
    title="Image Quality Agent",
    effort="low",
    tier="light",
    task="""\
Оцени пригодность материала для интерпретации:
— достаточно ли обнаружено клеток каждого типа;
— читаемы ли кропы;
— выполнялись ли оценки фокуса, экспозиции и окраски (если нет — скажи прямо,
  что этот аспект не проверялся, и не делай вид, что он в норме);
— нужен ли повторный мазок.

Главный вопрос, на который ты отвечаешь: можно ли вообще опираться на выводы
остальных агентов по этому материалу. Если нет — это и есть твой вывод.""",
)

RBC_AGENT = AgentSpec(
    name="rbc",
    title="RBC Agent",
    task="""\
Разбери эритроцитарное звено:
— серповидные клетки и овалоциты, отдельно по каждому стеку;
— анемический image-pattern по патчам;
— достаточно ли эритроцитов для суждения;
— где стеки разошлись и что это означает.

Обрати внимание: совпадение двух стеков — это техническое подтверждение между
фреймворками, а не независимое клиническое подтверждение. Если написал про
согласие стеков, это ограничение обязано быть в limitations.""",
)

WBC_AGENT = AgentSpec(
    name="wbc",
    title="WBC / Blast Agent",
    task="""\
Разбери лейкоцитарное звено:
— ALL-подобный сигнал по каждому стеку;
— лейкоцитарная формула и её знаменатель;
— сколько клеток исключено blast-gate и что это значит для формулы;
— клетки с неснятым расхождением стеков;
— если в фактах есть HemoAtlas (wbc.atlas.*): к какому классу атлас относит
  клетки, какие эталоны среди пяти похожих, сколько клеток не похожи на атлас.
  HemoAtlas — подсказка сравнением с подтверждёнными клетками, статус он не
  меняет; не называй его подтверждением диагноза.

Важно: исключение клеток blast-gate делает формулу смещённой. Если знаменатель
мал или клетки исключались, формулу нельзя подавать как обычную лейкоформулу —
скажи об этом явно.""",
)

PLATELET_AGENT = AgentSpec(
    name="platelet",
    title="Platelet Agent",
    effort="low",
    tier="light",
    task="""\
Разбери тромбоцитарное звено:
— количество обнаруженных тромбоцитов;
— кандидаты-аномалии по автоэнкодерам обоих стеков;
— сравнивались ли MSE стеков напрямую.

Если MSE напрямую не сравнивались, разница между стеками не интерпретируется
как разница в тяжести — только как разное поведение двух моделей.""",
)

HISTORY_AGENT = AgentSpec(
    name="history",
    title="History Agent",
    task="""\
Сопоставь текущий кейс с предыдущими исследованиями этого пациента:
— как менялись Hb, MCV, WBC, PLT, если они вносились;
— как менялась доля овалоцитов и число ALL-подобных клеток;
— как менялся статус консенсуса.

Описывай динамику измеренных величин. Не называй причину изменений и не
предполагай заболевание: повторяемость паттерна не устанавливает этиологию.
Если измерений меньше двух — динамики нет, так и напиши.

Часть точек — импортированные лабораторные результаты: мазок по ним не
анализировался, поэтому у них нет ни статуса, ни клеточных долей. Сравнивать
их числа с числами проанализированных кейсов можно, но выдавать их за
результат работы HemoScan нельзя. Если опираешься на такую точку, укажи её
происхождение [h.N.kind].""",
)

PROTOCOL_AGENT = AgentSpec(
    name="protocol",
    title="Protocol Agent",
    task="""\
Сформулируй, какие шаги регламента лаборатории применимы к этому кейсу,
опираясь только на статус, причины консенсуса и качество материала.

У тебя нет доступа к базе SOP этой лаборатории. Поэтому не цитируй и не
выдумывай номера регламентов и внутренних инструкций — описывай действия
общими словами (например «требуется приоритетная ручная морфологическая
оценка») и в limitations укажи, что конкретный SOP не подключён.""",
)

ALL_AGENTS = {
    spec.name: spec
    for spec in (
        QUALITY_AGENT,
        RBC_AGENT,
        WBC_AGENT,
        PLATELET_AGENT,
        HISTORY_AGENT,
        PROTOCOL_AGENT,
    )
}


def sheet_for(name: str, bundle: dict, history: list[dict]) -> FactSheet:
    """The facts one agent may read, per its declared grant.

    Every agent also gets the consensus facts: an opinion written without
    knowing the case is Red, or that the two stacks disagreed, is worse than
    no opinion.
    """
    return permissions_mod.sheet_for(name, bundle, history)


def parse_evidence_refs(parsed: dict) -> list[tuple[str, str]]:
    """The `(fact_id, note)` pairs the model wrote, tolerating older shapes.

    A weak model that answered with the previous schema still produces usable
    evidence: its `cited_facts` are ids with no note attached. Reading that as
    evidence keeps the opinion rather than discarding one for being old-
    fashioned, which is the whole point of parsing softly.
    """
    refs: list[tuple[str, str]] = []
    seen: set[str] = set()

    for item in parsed.get("evidence") or []:
        if isinstance(item, dict):
            fact_id = str(item.get("fact_id") or "").strip()
            note = str(item.get("note") or "")
        else:
            # Some models emit a bare list of ids where objects were asked for.
            fact_id, note = str(item).strip(), ""
        if fact_id and fact_id not in seen:
            seen.add(fact_id)
            refs.append((fact_id, note))

    if not refs:
        for fact_id in parsed.get("cited_facts") or []:
            cleaned = str(fact_id).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                refs.append((cleaned, ""))
    return refs


def materialise_evidence(
    refs: list[tuple[str, str]], sheet: FactSheet
) -> list[EvidenceItem]:
    """Turn cited ids into evidence rows, reading value and path from the sheet.

    An id the sheet does not contain yields no row. It is not silently
    forgiven: it is still in `cited_facts`, where `check_citations` blocks the
    whole opinion for it. Omitting it here only keeps an unresolvable claim out
    of the structured output a reviewer clicks through.
    """
    items: list[EvidenceItem] = []
    for fact_id, note in refs:
        fact = sheet.by_id(fact_id)
        if fact is None:
            continue
        items.append(
            EvidenceItem(
                fact_id=fact.id,
                label=fact.label,
                value=fact.value,
                source=fact.source,
                note=note,
            )
        )
    return items


def run_agent(
    client: CouncilClient, name: str, bundle: dict, history: list[dict]
) -> AgentAnswer:
    spec = ALL_AGENTS[name]
    sheet = sheet_for(name, bundle, history)
    parsed, input_tokens, output_tokens, model, provider = client.ask(
        role=spec.title,
        task=spec.task,
        fact_table=sheet.render(),
        effort=spec.effort,
        tier=spec.tier,
    )
    refs = parse_evidence_refs(parsed)
    return AgentAnswer(
        role=spec.name,
        summary=str(parsed.get("summary") or ""),
        findings=[str(x) for x in parsed.get("findings") or []],
        limitations=[str(x) for x in parsed.get("limitations") or []],
        # Kept in step with the evidence, so the citation check sees every id
        # the agent leaned on however it chose to express them.
        cited_facts=[fact_id for fact_id, _ in refs],
        severity=normalise_severity(parsed.get("severity")),
        confidence=normalise_confidence(parsed.get("confidence")),
        evidence_refs=refs,
        evidence=materialise_evidence(refs, sheet),
        recommended_human_review=[
            str(x) for x in parsed.get("recommended_human_review") or []
        ],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=model,
        provider=provider,
    )
