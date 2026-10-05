"""Runs the council end to end over one sealed bundle.

Order is fixed and matches steps.md:

    Consensus Engine (already done, in the bundle)
        -> Case Orchestrator   (deterministic plan)
        -> Specialist Agents   (each on its own fact slice)
        -> Safety Agent        (mechanical checks, then review)
        -> Report Agent        (two reports)

The Safety Agent sits before the Report Agent for a reason: a report built on
opinions that failed validation would launder them into the one artefact a
clinician actually reads.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import time
from dataclasses import dataclass, field

from hemoscan_backend.config import get_settings

from . import agents as agents_mod
from . import facts as facts_mod
from . import report as report_mod
from . import safety as safety_mod
from . import providers as providers_mod
from .client import AgentAnswer, CouncilClient, CouncilUnavailable
from .orchestrator import Plan, build_plan

logger = logging.getLogger(__name__)


@dataclass
class CouncilResult:
    case_id: str
    #: The exact bundle these opinions are about. If the case is re-analysed
    #: this no longer matches, and the opinions are visibly stale rather than
    #: quietly wrong.
    bundle_sha256: str
    model: str
    plan: dict
    opinions: list[dict] = field(default_factory=list)
    safety: dict = field(default_factory=dict)
    report: dict | None = None
    status: str = "completed"  # completed | blocked | failed
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    duration_seconds: float = 0.0
    #: Per-model spend, so a run shows what it cost rather than what it might.
    spend: list[dict] = field(default_factory=list)

    def record(self, model: str, provider: str, input_tokens: int, output_tokens: int) -> None:
        # A timed-out optional reviewer has no model usage to record. Keeping
        # an empty entry produced labels such as "minimax-m3:cloud + ".
        if not model:
            return
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        for entry in self.spend:
            if entry["model"] == model:
                entry["input_tokens"] += input_tokens
                entry["output_tokens"] += output_tokens
                break
        else:
            self.spend.append(
                {
                    "model": model,
                    "provider": provider,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                }
            )
        # Built from successful calls rather than configured tiers: an agent
        # that was not planned or failed before answering must not appear as a
        # model that participated in this run.
        self.model = " + ".join(entry["model"] for entry in self.spend)

    def estimated_usd(self) -> float | None:
        """List-price estimate. The invoice is the provider's, not this."""
        total = 0.0
        known = False
        for entry in self.spend:
            cost = providers_mod.estimate_cost(
                entry["model"], entry["input_tokens"], entry["output_tokens"]
            )
            if cost is None:
                return None
            known = True
            total += cost
        return round(total, 4) if known else None

    def as_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "bundle_sha256": self.bundle_sha256,
            "model": self.model,
            "plan": self.plan,
            "opinions": self.opinions,
            "safety": self.safety,
            "report": self.report,
            "status": self.status,
            "error": self.error,
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "by_model": self.spend,
                "estimated_usd": self.estimated_usd(),
            },
            "duration_seconds": round(self.duration_seconds, 1),
            "research_only_notice": (
                "Мнения консилиума — интерпретация модельного сигнала, а не "
                "диагноз. Клиническое решение принимает врач."
            ),
        }


def _opinion(answer: AgentAnswer, rejected: bool) -> dict:
    return {
        "agent": answer.role,
        "title": agents_mod.ALL_AGENTS[answer.role].title,
        "summary": answer.summary,
        # The agent's read of its own domain. Never the case status, which the
        # Consensus Engine owns and no agent may restate.
        "severity": answer.severity,
        "confidence": answer.confidence,
        "findings": answer.findings,
        "limitations": answer.limitations,
        "recommended_human_review": answer.recommended_human_review,
        # Each row's value and bundle path came from the fact sheet, not from
        # the model, so the Evidence Chain link is safe to follow.
        "evidence": [item.as_dict() for item in answer.evidence],
        "cited_facts": answer.cited_facts,
        "model": answer.model,
        # Kept and shown, but excluded from the report. A reviewer needs to see
        # what was caught; a clinician must not read it as a finding.
        "rejected": rejected,
    }


def run_council(
    bundle: dict,
    *,
    history: list[dict] | None = None,
    client: CouncilClient | None = None,
) -> CouncilResult:
    """Read a sealed bundle, produce validated opinions and two reports."""

    started = time.monotonic()
    history = history or []
    bundle_sha = str((bundle.get("integrity") or {}).get("bundle_content_sha256") or "")
    plan: Plan = build_plan(bundle, history_length=len(history))

    result = CouncilResult(
        case_id=str(bundle.get("case_id") or ""),
        bundle_sha256=bundle_sha,
        model="",
        plan=plan.as_dict(),
    )

    try:
        client = client or CouncilClient()
    except CouncilUnavailable as error:
        result.status = "failed"
        result.error = str(error)
        result.duration_seconds = time.monotonic() - started
        return result

    answers: list[AgentAnswer] = []
    sheets: dict[str, facts_mod.FactSheet] = {}

    # A specialist that fails to answer is one lost opinion, not a lost run.
    # With a small local model, "answered in prose instead of the schema" is a
    # routine event; letting it end the run would mean the feature works only
    # on the best models.
    unreachable: list[dict] = []

    try:
        planned_names = plan.agents()
        planned_sheets = {
            name: agents_mod.sheet_for(name, bundle, history)
            for name in planned_names
        }
        completed: dict[str, AgentAnswer] = {}
        failed: dict[str, CouncilUnavailable] = {}
        max_workers = max(
            1,
            min(
                get_settings().council_parallel_agents,
                len(planned_names),
            ),
        )

        # Each role is still an independent LLM call with its own fact slice.
        # Only the waiting is parallel. Safety starts after this whole wave,
        # and Report remains strictly after Safety.
        logger.info(
            "Запуск %s независимых агентов консилиума (%s параллельно).",
            len(planned_names),
            max_workers,
        )
        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="hemoscan-council",
        ) as executor:
            future_to_name = {
                executor.submit(
                    agents_mod.run_agent,
                    client,
                    name,
                    bundle,
                    history,
                ): name
                for name in planned_names
            }
            for future in as_completed(future_to_name):
                name = future_to_name[future]
                try:
                    completed[name] = future.result()
                    logger.info("Агент %s завершил работу.", name)
                except CouncilUnavailable as error:
                    failed[name] = error

        # Parallel completion order is intentionally discarded. Opinions,
        # usage and reports are always assembled in the deterministic plan
        # order, so the same Case Bundle keeps a stable audit trail.
        for name in planned_names:
            if name in failed:
                error = failed[name]
                logger.warning("Агент %s не ответил: %s", name, error)
                unreachable.append(
                    {
                        "code": "AGENT_UNAVAILABLE",
                        "severity": "warning",
                        "agent": name,
                        "message": str(error),
                    }
                )
                continue

            answer = completed[name]
            answers.append(answer)
            sheets[name] = planned_sheets[name]
            result.record(
                answer.model,
                answer.provider,
                answer.input_tokens,
                answer.output_tokens,
            )

        # Every agent failed to answer: there is nothing to review, and calling
        # the reviewer would only spend more on an empty transcript.
        if not answers:
            result.status = "failed"
            result.error = (
                "Ни один агент не вернул разбираемый ответ. Проверьте, что "
                "модель доступна и справляется со структурированным выводом."
            )
            result.safety = {"passed": False, "findings": unreachable, "rejected": []}
            result.duration_seconds = time.monotonic() - started
            return result

        merged = facts_mod.merge(*sheets.values(), facts_mod.model_facts(bundle))

        verdict = safety_mod.review(client, answers, sheets, bundle, merged)
        result.record(
            verdict.model,
            client.tier_of("critical").provider,
            verdict.input_tokens,
            verdict.output_tokens,
        )
        result.opinions = [_opinion(a, a.role in verdict.rejected) for a in answers]
        result.safety = {
            "passed": verdict.passed,
            "reviewer_note": verdict.reviewer_note,
            "rejected": sorted(verdict.rejected),
            # False when the reviewer could not be read. The run stands on its
            # deterministic checks, and the reader is told one layer is absent.
            "reviewer_available": verdict.reviewer_available,
            "findings": unreachable
            + [
                {
                    "code": f.code,
                    "severity": f.severity,
                    "agent": f.agent,
                    "message": f.message,
                }
                for f in verdict.findings
            ],
        }

        if not verdict.passed:
            # Deliberately no report. A blocked run keeps its opinions so a
            # reviewer can see what was rejected and why, but nothing gets
            # promoted into the artefact a clinician reads.
            result.status = "blocked"
            result.duration_seconds = time.monotonic() - started
            logger.warning(
                "Council run for %s blocked: %s",
                result.case_id,
                "; ".join(f.code for f in verdict.blocking),
            )
            return result

        # Only the opinions that passed. This is the invariant that makes
        # partial rejection safe: a failed opinion never becomes a report.
        surviving = [a for a in answers if a.role not in verdict.rejected]
        built = report_mod.build(client, surviving, merged, bundle)
        result.record(
            built.model,
            client.tier_of("critical").provider,
            built.input_tokens,
            built.output_tokens,
        )

        # The report is prose too, so it is held to the same grounding and
        # language rules as the agents that fed it.
        report_answer = AgentAnswer(
            role="report",
            summary=built.short_report,
            findings=built.key_findings + built.recommended_next_steps,
            limitations=built.limitations,
            cited_facts=[],
        )
        report_findings = safety_mod.check_grounding(report_answer, merged) + safety_mod.check_language(
            report_answer
        )
        if report_findings:
            result.status = "blocked"
            result.safety["passed"] = False
            result.safety["findings"] += [
                {"code": f.code, "severity": f.severity, "agent": "report", "message": f.message}
                for f in report_findings
            ]
            result.duration_seconds = time.monotonic() - started
            return result

        result.report = {
            "short_report": built.short_report,
            "detailed_report": built.detailed_report,
            "key_findings": built.key_findings,
            "limitations": built.limitations,
            "recommended_next_steps": built.recommended_next_steps,
        }
    except CouncilUnavailable as error:
        result.status = "failed"
        result.error = str(error)

    result.duration_seconds = time.monotonic() - started
    return result
