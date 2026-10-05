"""What each agent is allowed to see, declared rather than assumed.

The roadmap's Stage 7 asks for per-agent tools. This council deliberately has
none: there is no tool-calling loop anywhere in it, so an agent cannot call a
function, widen a query or reach a second time for something it was refused.
Containment happens earlier and more absolutely — each agent is handed a
pre-computed slice of the fact table and never sees the Case Bundle at all.

That is stronger than a tool allowlist, but until now it was *implicit*: the
agent-to-facts mapping was a dict literal inside `sheet_for`, and widening one
agent's view was a one-line edit no test would notice. This module makes the
mapping the declared contract it always should have been, and gives the tests
something to check it against.

The prefix on each topic is what makes a permission verifiable. Every builder
emits ids under one prefix, so "this agent may read platelet facts" becomes the
checkable statement "no id in this agent's sheet falls outside `c.` or `plt.`" —
independent of what the builder believed it was doing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import facts as facts_mod
from .facts import FactSheet


@dataclass(frozen=True)
class FactTopic:
    """One slice of the fact table, and the id prefix everything in it carries."""

    build: Callable[[dict, list[dict]], FactSheet]
    prefix: str


#: Every readable slice of a Case Bundle. Nothing outside this table is
#: reachable by an agent, because nothing else is ever rendered into a prompt.
FACT_TOPICS: dict[str, FactTopic] = {
    "consensus": FactTopic(lambda b, h: facts_mod.consensus_facts(b), "c."),
    "quality": FactTopic(lambda b, h: facts_mod.quality_facts(b), "q."),
    "rbc": FactTopic(lambda b, h: facts_mod.rbc_facts(b), "rbc."),
    "wbc": FactTopic(lambda b, h: facts_mod.wbc_facts(b), "wbc."),
    "platelet": FactTopic(lambda b, h: facts_mod.platelet_facts(b), "plt."),
    "history": FactTopic(lambda b, h: facts_mod.history_facts(b, h), "h."),
    "models": FactTopic(lambda b, h: facts_mod.model_facts(b), "m."),
}


#: Which topics each agent may read. This is the permission grant itself, not a
#: description of one — `sheet_for` builds from this table and nothing else.
#:
#: Every agent gets `consensus`. An opinion written without knowing the case is
#: Red, or that the stacks disagreed, is worse than no opinion: it reads as
#: reassurance about a case nobody has cleared.
#:
#: The Protocol Agent reads `quality` rather than a clinical slice on purpose.
#: It reasons about what the laboratory workflow should do next, and that turns
#: on the status and whether the material was usable — not on how many
#: erythrocytes were oval.
AGENT_FACT_TOPICS: dict[str, tuple[str, ...]] = {
    "quality": ("consensus", "quality"),
    "rbc": ("consensus", "rbc"),
    "wbc": ("consensus", "wbc"),
    "platelet": ("consensus", "platelet"),
    "history": ("consensus", "history"),
    "protocol": ("consensus", "quality"),
}


#: Things no agent can do, listed so the tests can name what they are proving.
#:
#: None of these is enforced by asking the model nicely. Each is either
#: structurally impossible (there is no code path from a council run to a
#: threshold or a case status) or caught by a deterministic check before the
#: text reaches a reader. The list exists because a guarantee nobody wrote down
#: is a guarantee nobody maintains.
FORBIDDEN_CAPABILITIES: tuple[str, ...] = (
    "изменить пороги моделей",
    "изменить статус Green/Yellow/Red, назначенный Consensus Engine",
    "назначить лечение или терапию",
    "прочитать персональные данные пациента",
    "удалить или изменить кейс",
)


#: Bundle fields that must never reach a provider. The fact builders simply do
#: not read them; this list is what the leak test iterates over, so adding an
#: identifier to the bundle without adding it here is the one way the check can
#: be quietly outgrown.
FORBIDDEN_BUNDLE_FIELDS: tuple[str, ...] = (
    "patient_pseudonym",
    "sample_id",
    "tenant",
    "organization_id",
    "image_path",
    "image_sha256",
)


def allowed_prefixes(agent: str) -> tuple[str, ...]:
    """The id prefixes this agent's sheet may contain."""
    return tuple(FACT_TOPICS[topic].prefix for topic in AGENT_FACT_TOPICS[agent])


def sheet_for(agent: str, bundle: dict, history: list[dict]) -> FactSheet:
    """The facts one agent may read, built from its declared grant.

    Driven by `AGENT_FACT_TOPICS` rather than restating it, so a permission
    cannot be widened in one place and left narrow in another.
    """
    if agent not in AGENT_FACT_TOPICS:
        raise KeyError(f"Агент {agent!r} не объявлен в манифесте прав.")
    return facts_mod.merge(
        *(FACT_TOPICS[topic].build(bundle, history) for topic in AGENT_FACT_TOPICS[agent])
    )
