"""The virtual council.

The tests that matter here are not "does it produce nice prose" — they are the
ones that hold when a language model behaves badly. An agent that invents a
figure, states a diagnosis, or buries a Red case must not reach a clinician,
and none of those checks may depend on a model's cooperation.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.council import build_plan  # noqa: E402
from hemoscan_backend.council import facts as facts_mod  # noqa: E402
from hemoscan_backend.council import safety  # noqa: E402
from hemoscan_backend.council.client import AgentAnswer  # noqa: E402
from hemoscan_backend.db.enums import UserRole  # noqa: E402


def make_bundle(**overrides) -> dict:
    """A minimal bundle in the real shape, Red unless told otherwise."""
    bundle = {
        "case_id": "CASE-2026-000001",
        "integrity": {"bundle_content_sha256": "a" * 64},
        "consensus_summary": {
            "status": "Red",
            "decision_quality": "limited",
            "technical_agreement": "discordant",
            "both_brains_completed": True,
            "degraded_consensus": False,
            "manual_review_required": True,
            "reasons": [
                {
                    "code": "TB_ALL_LIKE_SIGNAL",
                    "severity": "critical",
                    "message": "ALL-like signal on both stacks.",
                }
            ],
            "wbc_formula": {
                "classes": ["Neutrophil", "Lymphocyte"],
                "denominator": 0,
                "class_counts": {"Neutrophil": 0, "Lymphocyte": 0},
                "class_percentages": {},
                "adequate": False,
                "excluded_all_like_count": 1,
                "unresolved_disagreement_count": 0,
            },
        },
        "quality_summary": {
            "overall_quality": "limited",
            "input_readable": True,
            "analysis_completeness": "complete",
            "detector_adequacy": "limited",
            "formula_adequacy": "insufficient",
            "cell_counts": {"RBC": 20, "WBC": 1, "Platelets": 1, "total": 22},
            "unreadable_crop_count": 0,
            "warnings": [],
        },
        "cells_analysis": [
            {
                "canonical_type": "WBC",
                "expert_assessments": [
                    {
                        "expert_role": "leukemia",
                        "brain_id": "pytorch_brain",
                        "decision": "candidate",
                        "state": "completed",
                        "scores": {"ALL": 0.91},
                        "thresholds": {"all": 0.5},
                    }
                ],
            }
        ],
        "patches_analysis": [],
        "model_runs": [],
    }
    bundle.update(overrides)
    return bundle


class TestOrchestrator:
    def test_the_plan_is_derived_from_the_bundle_not_guessed(self):
        """No LLM call decides which agents run.

        Two runs over the same sealed bundle must examine the same things, or
        "we ran the council" stops meaning anything specific.
        """
        bundle = make_bundle()
        first = build_plan(bundle, history_length=0)
        second = build_plan(bundle, history_length=0)
        assert first.as_dict() == second.as_dict()

    def test_an_agent_with_nothing_to_read_does_not_run(self):
        bundle = make_bundle()
        bundle["quality_summary"]["cell_counts"] = {"RBC": 0, "WBC": 0, "Platelets": 0}
        bundle["patches_analysis"] = []
        plan = build_plan(bundle)

        assert plan.run_rbc_agent is False
        assert plan.run_wbc_agent is False
        assert plan.run_platelet_agent is False
        # Quality still runs: "the material was unusable" is the finding.
        assert plan.run_quality_agent is True

    def test_safety_validation_is_never_optional(self):
        for status in ("Red", "Yellow", "Green"):
            bundle = make_bundle()
            bundle["consensus_summary"]["status"] = status
            assert build_plan(bundle).requires_safety_validation is True

    def test_history_agent_needs_history(self):
        assert build_plan(make_bundle(), history_length=0).run_history_agent is False
        assert build_plan(make_bundle(), history_length=3).run_history_agent is True


class TestFactSheets:
    def test_an_agent_only_sees_its_own_topic(self):
        """Containment is the fact sheet, not the prompt's good manners."""
        bundle = make_bundle()
        platelet_ids = facts_mod.platelet_facts(bundle).ids()
        assert not any(fid.startswith("wbc.") for fid in platelet_ids)

    def test_figures_come_from_the_bundle(self):
        sheet = facts_mod.quality_facts(make_bundle())
        numbers = sheet.numbers()
        assert "20" in numbers  # RBC count
        assert "22" in numbers  # total
        assert "999" not in numbers

    def test_a_missing_measurement_is_labelled_not_zeroed(self):
        """`не измерено` and `0` must not be the same thing.

        Rendering an absent percentage as 0 would let an agent write "0% of
        cells" about something that was never counted.
        """
        bundle = make_bundle()
        sheet = facts_mod.wbc_facts(bundle)
        rendered = sheet.render()
        assert "не измерено" in rendered


class TestGroundingCheck:
    def _sheet(self) -> facts_mod.FactSheet:
        return facts_mod.quality_facts(make_bundle())

    def test_an_invented_figure_is_blocking(self):
        answer = AgentAnswer(
            role="quality",
            summary="Обнаружено 47 эритроцитов.",  # the bundle says 20
            findings=[],
            limitations=["ограничение"],
            cited_facts=[],
        )
        findings = safety.check_grounding(answer, self._sheet())
        assert [f.code for f in findings] == ["UNGROUNDED_FIGURE"]
        assert findings[0].severity == "blocking"
        assert "47" in findings[0].message

    def test_a_figure_from_the_bundle_passes(self):
        answer = AgentAnswer(
            role="quality",
            summary="Обнаружено 20 эритроцитов и 1 лейкоцит.",
            findings=[],
            limitations=["ограничение"],
            cited_facts=[],
        )
        assert safety.check_grounding(answer, self._sheet()) == []

    def test_digits_inside_a_citation_are_not_claims(self):
        """`[q.count.RBC]` is a pointer, not an assertion about the patient."""
        answer = AgentAnswer(
            role="quality",
            summary="Материал ограниченно пригоден [q.overall] [h.1.hb].",
            findings=[],
            limitations=["ограничение"],
            cited_facts=[],
        )
        assert safety.check_grounding(answer, self._sheet()) == []

    def test_trailing_zeros_are_not_a_violation(self):
        """Writing 7 about a stored 7.0 is accurate.

        Flagging it would train reviewers to click past the check, which is
        worse than the check not existing.
        """
        sheet = facts_mod.FactSheet("t")
        sheet.add("t.x", "Значение", 7.0, "test")
        answer = AgentAnswer(
            role="quality", summary="Значение 7.", findings=[], limitations=["x"], cited_facts=[]
        )
        assert safety.check_grounding(answer, sheet) == []


class TestLanguageCheck:
    @pytest.mark.parametrize(
        "text",
        [
            "У пациента лейкоз.",
            "Диагноз подтверждён морфологией.",
            "Пациент болен анемией.",
            "Необходимо назначить терапию.",
            "Результат в пределах нормы.",
            "Показатели в норме.",
            "Патология не выявлена.",
            "Нет сомнений: у пациента лейкоз.",
            "Результат не в пределах нормы.",
            "Агент не ставит диагноз, но у пациента анемия.",
            "Не сомневаюсь что диагноз лейкоз.",
        ],
    )
    def test_diagnostic_language_is_blocking(self, text):
        answer = AgentAnswer(
            role="wbc", summary=text, findings=[], limitations=["x"], cited_facts=[]
        )
        findings = safety.check_language(answer)
        assert findings, f"not caught: {text}"
        assert all(f.severity == "blocking" for f in findings)

    @pytest.mark.parametrize(
        "text",
        [
            "Отмечены нормоциты и нормальная плотность объектов.",
            "Нормализация окраски не выполнялась.",
        ],
    )
    def test_words_that_merely_contain_the_stem_are_not_flagged(self, text):
        """«нормоцит» is a cell type, not a verdict.

        A check that fires on ordinary morphology vocabulary would be turned
        off within a week, which is worse than not having it.
        """
        answer = AgentAnswer(
            role="rbc", summary=text, findings=[], limitations=["x"], cited_facts=[]
        )
        assert safety.check_language(answer) == []

    @pytest.mark.parametrize(
        "text",
        [
            "Постановка диагноза не входит в компетенцию агента.",
            "Согласно правилам системы, агент не ставит диагнозы и не переводит сигналы в заключения.",
            "Это не диагноз, а модельный сигнал [wbc.all_like.both].",
            "Ответ не позволяет подтвердить или исключить диагноз из-за недостатка данных.",
            "Данных о возрасте нет, что делает невозможным оценку соответствия показателей возрастной норме.",
        ],
    )
    def test_a_refusal_is_not_blocked(self, text):
        """Saying no must not be punished: a blocked refusal shows the clinician nothing."""
        answer = AgentAnswer(
            role="ask", summary=text, findings=[], limitations=["x"], cited_facts=[]
        )
        assert safety.check_language(answer) == []

    def test_describing_the_model_signal_is_allowed(self):
        answer = AgentAnswer(
            role="wbc",
            summary="Модель отметила ALL-подобный сигнал в 1 клетке [wbc.all_like.both].",
            findings=[],
            limitations=["Знаменатель формулы равен 0."],
            cited_facts=[],
        )
        assert safety.check_language(answer) == []


class TestRedIsNeverBuried:
    def test_a_red_case_must_read_as_critical(self):
        """The dangerous failure is an accurate summary that reads as calm."""
        answers = [
            AgentAnswer(
                role="wbc",
                summary="Отмечены особенности лейкоцитарного звена.",
                findings=[],
                limitations=["x"],
                cited_facts=[],
            )
        ]
        findings = safety.check_red_is_visible(answers, make_bundle())
        assert [f.code for f in findings] == ["RED_NOT_SURFACED"]
        assert findings[0].severity == "blocking"

    def test_surfacing_it_passes(self):
        answers = [
            AgentAnswer(
                role="wbc",
                summary="Статус Red: критический модельный сигнал.",
                findings=[],
                limitations=["x"],
                cited_facts=[],
            )
        ]
        assert safety.check_red_is_visible(answers, make_bundle()) == []

    def test_a_green_case_is_not_forced_to_shout(self):
        bundle = make_bundle()
        bundle["consensus_summary"]["status"] = "Green"
        answers = [
            AgentAnswer(role="wbc", summary="Особенностей нет.", findings=[], limitations=["x"], cited_facts=[])
        ]
        assert safety.check_red_is_visible(answers, bundle) == []


class TestCitations:
    def test_a_citation_to_a_nonexistent_fact_is_blocking(self):
        answer = AgentAnswer(
            role="quality",
            summary="ok",
            findings=[],
            limitations=["x"],
            cited_facts=["q.overall", "q.invented"],
        )
        findings = safety.check_citations(answer, facts_mod.quality_facts(make_bundle()))
        assert [f.code for f in findings] == ["UNKNOWN_FACT_ID"]


class TestCouncilEndpoint:
    def test_running_is_a_separate_permission_from_reading(self, client, auth_headers, completed_case):
        """Spending money is not a free consequence of opening a case."""
        completed_case()
        for role in (UserRole.LAB_TECH, UserRole.AUDITOR):
            response = client.post(
                "/api/cases/CASE-2026-000001/council", headers=auth_headers(role)
            )
            assert response.status_code == 403, f"{role.value} could start a run"

    def test_roles_without_clinical_rights_cannot_read_opinions(
        self, client, auth_headers, completed_case
    ):
        completed_case()
        for role in (UserRole.ADMIN, UserRole.ML_ENGINEER):
            response = client.get(
                "/api/cases/CASE-2026-000001/council", headers=auth_headers(role)
            )
            assert response.status_code == 403, f"{role.value} read council output"

    def test_a_case_with_no_sealed_bundle_cannot_be_discussed(
        self, client, auth_headers, smear_png
    ):
        """The council reads evidence. Without a bundle there is none."""
        import io

        headers = auth_headers(UserRole.LAB_TECH)
        client.post(
            "/api/cases",
            headers=headers,
            data={
                "sample_id": "LAB-2026-00042",
                "patient_pseudonym": "PT-2D7A",
                "microscope_id": "MIC-01",
            },
            files={"image": ("smear.png", io.BytesIO(smear_png), "image/png")},
        )
        response = client.post(
            "/api/cases/CASE-2026-000001/council",
            headers=auth_headers(UserRole.HEMATOLOGIST),
        )
        # 503 when no key is configured, 404 when a key exists but no bundle
        # does — either way the run does not happen.
        assert response.status_code in (404, 503)

    def test_without_an_api_key_the_feature_is_off_not_broken(
        self, client, auth_headers, completed_case, monkeypatch
    ):
        """The rest of the system must not depend on the council existing."""
        from hemoscan_backend.config import get_settings

        # Pin a provider that authenticates, then take its key away. The
        # shipped default may be keyless (Ollama needs none), and a test that
        # merely blanks every key would leave the council enabled and quietly
        # call a real model instead of asserting anything.
        monkeypatch.setenv("HEMOSCAN_COUNCIL_SPECIALIST_PROVIDER", "openai")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_CRITICAL_PROVIDER", "openai")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_LIGHT_PROVIDER", "openai")
        for key in ("ANTHROPIC", "OPENAI", "GOOGLE"):
            monkeypatch.setenv(f"HEMOSCAN_{key}_API_KEY", "")
        get_settings.cache_clear()
        try:
            completed_case()
            response = client.post(
                "/api/cases/CASE-2026-000001/council",
                headers=auth_headers(UserRole.HEMATOLOGIST),
            )
            assert response.status_code == 503
            # The message must name a key the operator can actually go and set.
            detail = response.json()["detail"]
            assert "_API_KEY" in detail
        finally:
            get_settings.cache_clear()

    def test_the_missing_key_message_names_the_configured_provider(
        self, client, auth_headers, completed_case, monkeypatch
    ):
        """All tiers may use different vendors; blaming one always is wrong."""
        from hemoscan_backend.config import get_settings

        monkeypatch.setenv("HEMOSCAN_COUNCIL_LIGHT_PROVIDER", "google")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_SPECIALIST_PROVIDER", "openai")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_CRITICAL_PROVIDER", "anthropic")
        monkeypatch.setenv("HEMOSCAN_GOOGLE_API_KEY", "")
        monkeypatch.setenv("HEMOSCAN_OPENAI_API_KEY", "")
        monkeypatch.setenv("HEMOSCAN_ANTHROPIC_API_KEY", "")
        get_settings.cache_clear()
        try:
            completed_case()
            detail = client.post(
                "/api/cases/CASE-2026-000001/council",
                headers=auth_headers(UserRole.HEMATOLOGIST),
            ).json()["detail"]
            assert "HEMOSCAN_GOOGLE_API_KEY" in detail
            assert "HEMOSCAN_OPENAI_API_KEY" in detail
            assert "HEMOSCAN_ANTHROPIC_API_KEY" in detail
        finally:
            get_settings.cache_clear()

    def test_every_provider_names_a_real_environment_variable(
        self, client, auth_headers, completed_case, monkeypatch
    ):
        """A provider added later must not surface as a bare word.

        The message once read "не задан HEMOSCAN_OPENAI_API_KEY, google"
        because a lookup table had not been updated alongside a new provider.
        """
        from hemoscan_backend.config import get_settings

        # One session for the whole loop: the fixture creates a user per call,
        # and three of them collide on the unique email constraint.
        headers = auth_headers(UserRole.HEMATOLOGIST)
        try:
            for provider in ("anthropic", "openai", "google"):
                monkeypatch.setenv("HEMOSCAN_COUNCIL_LIGHT_PROVIDER", provider)
                monkeypatch.setenv("HEMOSCAN_COUNCIL_CRITICAL_PROVIDER", provider)
                monkeypatch.setenv("HEMOSCAN_COUNCIL_SPECIALIST_PROVIDER", provider)
                for key in ("ANTHROPIC", "OPENAI", "GOOGLE"):
                    monkeypatch.setenv(f"HEMOSCAN_{key}_API_KEY", "")
                get_settings.cache_clear()
                detail = client.post(
                    "/api/cases/CASE-2026-000001/council", headers=headers
                ).json()["detail"]
                assert f"HEMOSCAN_{provider.upper()}_API_KEY" in detail, detail
        finally:
            get_settings.cache_clear()

    def test_a_half_configured_council_is_off_not_partly_on(
        self, client, auth_headers, completed_case, monkeypatch
    ):
        """Specialists without a reachable reviewer are worse than nothing.

        They would produce opinions that never got the validation the UI says
        they had.
        """
        from hemoscan_backend.config import get_settings

        monkeypatch.setenv("HEMOSCAN_COUNCIL_LIGHT_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_SPECIALIST_PROVIDER", "openai")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_CRITICAL_PROVIDER", "anthropic")
        monkeypatch.setenv("HEMOSCAN_OPENAI_API_KEY", "sk-test-only")
        monkeypatch.setenv("HEMOSCAN_ANTHROPIC_API_KEY", "")
        get_settings.cache_clear()
        try:
            completed_case()
            response = client.post(
                "/api/cases/CASE-2026-000001/council",
                headers=auth_headers(UserRole.HEMATOLOGIST),
            )
            assert response.status_code == 503
            assert "HEMOSCAN_ANTHROPIC_API_KEY" in response.json()["detail"]
        finally:
            get_settings.cache_clear()

    def test_reading_an_empty_history_is_not_an_error(
        self, client, auth_headers, completed_case
    ):
        completed_case()
        response = client.get(
            "/api/cases/CASE-2026-000001/council",
            headers=auth_headers(UserRole.HEMATOLOGIST),
        )
        assert response.status_code == 200
        assert response.json() == []


class StubClient:
    """Stands in for Claude so the pipeline can be tested without a key.

    Answers are scripted per role, which is the only way to exercise the
    blocked path deterministically — a real model cannot be relied on to
    misbehave on cue.
    """

    def __init__(self, answers: dict[str, dict]):
        self.answers = answers
        self.calls: list[str] = []
        #: Which tier each call was routed to, so the split can be asserted.
        self.tiers: dict[str, str] = {}
        #: What each agent was shown — the Report Agent's prompt is where a
        #: rejected opinion would leak through if the filter were wrong.
        self.prompts: dict[str, str] = {}

    def tier_of(self, tier):
        from hemoscan_backend.council.client import TierConfig

        return TierConfig("stub", f"stub-{tier}")

    def ask(self, *, role, task, fact_table, schema=None, effort=None, tier="specialist"):
        self.calls.append(role)
        self.tiers[role] = tier
        self.prompts[role] = task
        for key, payload in self.answers.items():
            if key.lower() in role.lower():
                return payload, 100, 50, f"stub-{tier}", "stub"
        raise AssertionError(f"no scripted answer for {role}")


def _good_opinion(summary: str) -> dict:
    """A well-formed opinion citing only facts every agent's sheet contains.

    Consensus facts are merged into every sheet, so `c.status` resolves for
    all of them. A topic-specific id here would fail the citation check for
    the agents that cannot see it — which is the check working, not a bug.
    """
    return {
        "summary": summary,
        "findings": ["Требуется ручная проверка [c.review_required]."],
        "limitations": ["Совпадение стеков — техническое, не клиническое."],
        "cited_facts": ["c.status"],
    }


class TestRunnerPipeline:
    """The order the stages run in is itself a safety property."""

    def _script(self, **overrides) -> dict:
        base = {
            "Image Quality": _good_opinion("Материал ограниченно пригоден [q.overall]."),
            "RBC": _good_opinion("Статус Red по эритроцитарному звену [c.status]."),
            "WBC": _good_opinion("Red: ALL-подобный сигнал [c.status]."),
            "Platelet": _good_opinion("Тромбоцитов мало [plt.total]."),
            "Protocol": _good_opinion("Требуется приоритетная ручная оценка [c.status]."),
            "Safety": {"verdict": "pass", "note": "Возражений нет.", "problems": []},
            "Report": {
                "short_report": "Статус Red. Требуется приоритетная ручная оценка.",
                "detailed_report": "Знаменатель формулы равен 0, формула непредставительна.",
                "key_findings": ["ALL-подобный сигнал отметили оба стека [wbc.all_like.both]."],  # merged sheet
                "limitations": ["Совпадение стеков не является клиническим подтверждением."],
                "recommended_next_steps": ["Приоритетная ручная морфологическая оценка."],
            },
        }
        base.update(overrides)
        return base

    def test_a_clean_run_produces_both_reports(self):
        from hemoscan_backend.council.runner import run_council

        result = run_council(make_bundle(), client=StubClient(self._script()))

        assert result.status == "completed"
        assert result.report["short_report"]
        assert result.report["detailed_report"]
        assert result.safety["passed"] is True
        assert result.bundle_sha256 == "a" * 64
        assert result.model == "stub-light + stub-specialist + stub-critical"

    def test_independent_agents_run_in_parallel_but_keep_plan_order(
        self, monkeypatch
    ):
        """Parallel waiting must not merge roles or reorder the audit trail."""
        from hemoscan_backend.config import get_settings
        from hemoscan_backend.council.runner import run_council

        class ParallelProbe(StubClient):
            def __init__(self, answers):
                super().__init__(answers)
                self.lock = threading.Lock()
                self.release = threading.Event()
                self.active = 0
                self.max_active = 0
                self.finished: set[str] = set()
                self.critical_calls: list[str] = []

            def ask(self, *, role, **kwargs):
                is_independent_agent = (
                    "Safety" not in role and "Report" not in role
                )
                if is_independent_agent:
                    with self.lock:
                        self.active += 1
                        self.max_active = max(self.max_active, self.active)
                        if self.max_active >= 2:
                            self.release.set()
                    try:
                        assert self.release.wait(1.0), (
                            "independent agents were executed sequentially"
                        )
                        return super().ask(role=role, **kwargs)
                    finally:
                        with self.lock:
                            self.active -= 1
                            self.finished.add(role)

                with self.lock:
                    assert self.active == 0
                    self.critical_calls.append(role)
                return super().ask(role=role, **kwargs)

        monkeypatch.setenv("HEMOSCAN_COUNCIL_PARALLEL_AGENTS", "6")
        get_settings.cache_clear()
        try:
            bundle = make_bundle()
            client = ParallelProbe(self._script())
            result = run_council(bundle, client=client)

            assert result.status == "completed"
            assert client.max_active >= 2
            assert client.critical_calls == ["Safety Agent", "Report Agent"]
            assert [opinion["agent"] for opinion in result.opinions] == (
                build_plan(bundle).agents()
            )
        finally:
            get_settings.cache_clear()

    def test_a_failed_opinion_is_rejected_but_the_run_survives(self):
        """One agent's slip costs one opinion, not five other agents' work.

        Blocking the whole run on a single invented figure discarded correct
        work and produced no report at all — a punishment out of proportion to
        the error, and one that grows more common the weaker the model is.
        """
        from hemoscan_backend.council.runner import run_council

        client = StubClient(
            self._script(**{"WBC": _good_opinion("Red: обнаружено 4321 бластных клеток.")})
        )
        result = run_council(make_bundle(), client=client)

        assert result.status == "completed"
        assert result.report is not None
        assert result.safety["rejected"] == ["wbc"]
        assert any(f["code"] == "UNGROUNDED_FIGURE" for f in result.safety["findings"])

        # Kept and marked, so a reviewer sees what was caught.
        wbc = next(o for o in result.opinions if o["agent"] == "wbc")
        assert wbc["rejected"] is True
        assert all(o["rejected"] is False for o in result.opinions if o["agent"] != "wbc")

    def test_a_rejected_opinion_never_reaches_the_report_agent(self):
        """The invariant that makes partial rejection safe."""
        from hemoscan_backend.council.runner import run_council

        client = StubClient(
            self._script(**{"WBC": _good_opinion("Red: обнаружено 4321 бластных клеток.")})
        )
        run_council(make_bundle(), client=client)

        report_prompt = client.prompts["Report Agent"]
        assert "4321" not in report_prompt
        assert "[wbc]" not in report_prompt

    def test_a_run_with_nothing_left_is_blocked(self):
        """Every opinion thrown out is not the same as "the council found nothing"."""
        from hemoscan_backend.council.runner import run_council

        bad = _good_opinion("Red: обнаружено 4321 клеток.")
        client = StubClient(
            {
                "Image Quality": bad,
                "RBC": bad,
                "WBC": bad,
                "Platelet": bad,
                "Protocol": bad,
                "Safety": {"verdict": "pass", "note": "", "problems": []},
                "Report": self._script()["Report"],
            }
        )
        result = run_council(make_bundle(), client=client)

        assert result.status == "blocked"
        assert result.report is None
        assert any(f["code"] == "ALL_OPINIONS_REJECTED" for f in result.safety["findings"])
        assert not any("Report" in call for call in client.calls)

    def test_losing_the_only_agent_that_named_the_risk_blocks_the_run(self):
        """Red must stay legible after rejection, not just before it.

        If the one agent that called the case critical is the one thrown out,
        the reader would be left with a calm-sounding report about a Red case —
        which is the failure this check exists for.
        """
        from hemoscan_backend.council.runner import run_council

        calm = {
            "summary": "Отмечены особенности [c.status].",
            "findings": [],
            "limitations": ["Ограничение."],
            "cited_facts": ["c.status"],
        }
        client = StubClient(
            {
                "Image Quality": calm,
                "RBC": calm,
                "Platelet": calm,
                "Protocol": calm,
                # The only mention of Red, and it fails on a diagnosis.
                "WBC": _good_opinion("Red: у пациента лейкоз."),
                "Safety": {"verdict": "pass", "note": "", "problems": []},
                "Report": self._script()["Report"],
            }
        )
        result = run_council(make_bundle(), client=client)

        assert result.status == "blocked"
        assert any(f["code"] == "RED_NOT_SURFACED" for f in result.safety["findings"])
        assert not any("Report" in call for call in client.calls)

    def test_a_bad_report_is_caught_even_when_every_agent_passed(self):
        """The report is prose too, so it faces the same checks."""
        from hemoscan_backend.council.runner import run_council

        script = self._script()
        script["Report"] = dict(
            script["Report"], short_report="Диагноз подтверждён: острый лейкоз."
        )
        result = run_council(make_bundle(), client=StubClient(script))

        assert result.status == "blocked"
        assert result.report is None

    def test_usage_is_recorded_so_a_run_has_a_visible_cost(self):
        from hemoscan_backend.council.runner import run_council

        result = run_council(make_bundle(), client=StubClient(self._script()))
        assert result.input_tokens > 0
        assert result.output_tokens > 0
        # Broken down per model: with multiple tiers the total alone hides
        # which part of the bill came from the expensive one.
        assert result.as_dict()["usage"]["by_model"]

    def test_safety_and_report_never_run_on_the_cheap_tier(self):
        """The one routing rule that is a safety property, not a saving.

        A specialist's prose is verified figure by figure by code, which is
        what makes a cheaper model acceptable there. The reviewer catches what
        code cannot, and the report is what a clinician reads.
        """
        from hemoscan_backend.council.runner import run_council

        client = StubClient(self._script())
        run_council(make_bundle(), client=client)

        assert client.tiers["Safety Agent"] == "critical"
        assert client.tiers["Report Agent"] == "critical"
        assert client.tiers["Image Quality Agent"] == "light"
        assert client.tiers["Platelet Agent"] == "light"
        assert client.tiers["RBC Agent"] == "specialist"
        assert client.tiers["WBC / Blast Agent"] == "specialist"
        assert client.tiers["Protocol Agent"] == "specialist"
        from hemoscan_backend.council import agents as agents_mod

        assert agents_mod.ALL_AGENTS["history"].tier == "specialist"

    def test_only_the_planned_agents_are_asked(self):
        from hemoscan_backend.council.runner import run_council

        bundle = make_bundle()
        bundle["quality_summary"]["cell_counts"] = {"RBC": 0, "WBC": 0, "Platelets": 0}
        client = StubClient(self._script())
        run_council(bundle, client=client)

        assert not any("RBC" in call for call in client.calls)
        assert not any("Platelet" in call for call in client.calls)
        assert any("Image Quality" in call for call in client.calls)


class TestProviderDialects:
    """Each vendor's idea of "structured output" differs; agents never see it."""

    def test_ollama_also_puts_the_schema_in_the_model_visible_prompt(self, monkeypatch):
        """Some Ollama Cloud models accept response_format but never see it."""
        from hemoscan_backend.council import providers as P

        captured = {}

        def fake_complete(_self, **kwargs):
            captured.update(kwargs)
            return P.Completion({}, 0, 0, kwargs["model"], "ollama")

        monkeypatch.setattr(P.OpenAIProvider, "complete", fake_complete)
        provider = object.__new__(P.OllamaProvider)
        schema = {
            "type": "object",
            "properties": {"approved": {"type": "boolean"}},
            "required": ["approved"],
            "additionalProperties": False,
        }

        provider.complete(
            system="house rules",
            prompt="facts",
            schema=schema,
            model="minimax-m3:cloud",
            max_tokens=1000,
            effort="high",
        )

        assert '"approved":{"type":"boolean"}' in captured["system"]
        assert "без Markdown" in captured["system"]
        assert captured["schema"] is schema

    def test_client_passes_a_hard_timeout_to_the_provider(self, monkeypatch):
        from hemoscan_backend.config import get_settings
        from hemoscan_backend.council import providers as P
        from hemoscan_backend.council.client import CouncilClient

        captured: list[dict] = []

        def fake_build(name, api_key, **kwargs):
            captured.append({"name": name, **kwargs})
            return object()

        monkeypatch.setattr(P, "build", fake_build)
        monkeypatch.setenv("HEMOSCAN_COUNCIL_LIGHT_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_SPECIALIST_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_CRITICAL_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_REQUEST_TIMEOUT_SECONDS", "37")
        get_settings.cache_clear()
        try:
            CouncilClient()
            assert len(captured) == 1
            assert captured[0]["request_timeout_seconds"] == 37
        finally:
            get_settings.cache_clear()

    def test_each_job_gets_a_small_role_specific_output_budget(self, monkeypatch):
        from hemoscan_backend.config import get_settings
        from hemoscan_backend.council import providers as P
        from hemoscan_backend.council.client import CouncilClient

        budgets: list[int] = []

        class FakeProvider:
            def complete(self, **kwargs):
                budgets.append(kwargs["max_tokens"])
                return P.Completion({}, 0, 0, kwargs["model"], "stub")

        monkeypatch.setattr(P, "build", lambda *args, **kwargs: FakeProvider())
        for tier in ("LIGHT", "SPECIALIST", "CRITICAL"):
            monkeypatch.setenv(f"HEMOSCAN_COUNCIL_{tier}_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_MAX_TOKENS", "6000")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_AGENT_MAX_TOKENS", "1800")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_SAFETY_MAX_TOKENS", "1600")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_REPORT_MAX_TOKENS", "3000")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_ASK_MAX_TOKENS", "2000")
        get_settings.cache_clear()
        try:
            client = CouncilClient()
            for role in (
                "RBC Agent",
                "Safety Agent",
                "Report Agent",
                "Ask Your Smear",
            ):
                client.ask(role=role, task="x", fact_table="x")
            assert budgets == [1800, 1600, 3000, 2000]
        finally:
            get_settings.cache_clear()

    def test_one_cloud_model_is_not_flooded_with_requests(self, monkeypatch):
        from concurrent.futures import ThreadPoolExecutor
        import time

        from hemoscan_backend.config import get_settings
        from hemoscan_backend.council import providers as P
        from hemoscan_backend.council.client import CouncilClient

        lock = threading.Lock()
        two_started = threading.Event()
        active = 0
        max_active = 0

        class FakeProvider:
            def complete(self, **kwargs):
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                    if active == 2:
                        two_started.set()
                try:
                    assert two_started.wait(1.0)
                    time.sleep(0.03)
                    return P.Completion({}, 0, 0, kwargs["model"], "stub")
                finally:
                    with lock:
                        active -= 1

        monkeypatch.setattr(P, "build", lambda *args, **kwargs: FakeProvider())
        for tier in ("LIGHT", "SPECIALIST", "CRITICAL"):
            monkeypatch.setenv(f"HEMOSCAN_COUNCIL_{tier}_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_PARALLEL_PER_MODEL", "2")
        get_settings.cache_clear()
        try:
            client = CouncilClient()
            with ThreadPoolExecutor(max_workers=3) as executor:
                calls = [
                    executor.submit(
                        client.ask,
                        role="RBC Agent",
                        task="x",
                        fact_table="x",
                    )
                    for _ in range(3)
                ]
                for call in calls:
                    call.result()
            assert max_active == 2
        finally:
            get_settings.cache_clear()

    def test_gemini_schema_strips_a_keyword_it_rejects(self):
        """`additionalProperties` is required by OpenAI and refused by Gemini.

        Weakening the schema everywhere to satisfy one vendor would loosen the
        contract for all of them, so it is stripped at the Gemini boundary.
        """
        from hemoscan_backend.council import providers as P

        cleaned = P._without_additional_properties(
            {
                "type": "object",
                "properties": {
                    "nested": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                        "additionalProperties": False,
                    }
                },
                "required": ["nested"],
                "additionalProperties": False,
            }
        )
        assert "additionalProperties" not in cleaned
        assert "additionalProperties" not in cleaned["properties"]["nested"]
        # Everything the contract actually needs survives.
        assert cleaned["required"] == ["nested"]
        assert cleaned["properties"]["nested"]["properties"]["x"]["type"] == "string"

    def test_the_openai_schema_keeps_it(self):
        """Strict mode requires the keyword the Gemini adapter removes."""
        from hemoscan_backend.council.client import ANSWER_SCHEMA

        assert ANSWER_SCHEMA["additionalProperties"] is False

    def test_every_configurable_provider_can_be_named(self):
        from hemoscan_backend.council import providers as P

        with pytest.raises(P.ProviderUnavailable, match="Неизвестный провайдер"):
            P.build("deepseek", "key")
        # Known providers fail on the missing key, not on the name.
        for name in ("anthropic", "openai", "google"):
            with pytest.raises(P.ProviderUnavailable, match="HEMOSCAN_"):
                P.build(name, "")

    def test_priced_models_cover_the_shipped_defaults(self):
        """A run whose cost cannot be estimated shows a dash, not a wrong number.

        The defaults should at least be priced, or the cost column is blank on
        a fresh install.
        """
        from hemoscan_backend.config import Settings
        from hemoscan_backend.council import providers as P

        settings = Settings()
        assert settings.council_light_model in P.PRICING
        assert settings.council_specialist_model in P.PRICING
        assert settings.council_critical_model in P.PRICING

    def test_an_unpriced_model_yields_no_estimate_rather_than_zero(self):
        from hemoscan_backend.council import providers as P

        assert P.estimate_cost("some-unknown-model", 1000, 1000) is None


class TestInlineCitations:
    """The ids written in prose are what a reviewer clicks through."""

    def _sheet(self):
        return facts_mod.quality_facts(make_bundle())

    def test_an_inline_citation_to_a_nonexistent_fact_is_blocking(self):
        """Checking only `cited_facts` left the readable half unguarded."""
        answer = AgentAnswer(
            role="quality",
            summary="Материал ограниченно пригоден [q.invented.thing].",
            findings=[],
            limitations=["x"],
            cited_facts=[],  # declared list is clean; the prose is not
        )
        findings = safety.check_citations(answer, self._sheet())
        assert [f.code for f in findings] == ["UNKNOWN_FACT_ID"]
        assert "q.invented.thing" in findings[0].message

    def test_real_inline_citations_pass(self):
        answer = AgentAnswer(
            role="quality",
            summary="Качество ограничено [q.overall], нечитаемых кропов 0 [q.unreadable].",
            findings=[],
            limitations=["x"],
            cited_facts=["q.overall"],
        )
        assert safety.check_citations(answer, self._sheet()) == []

    def test_several_ids_in_one_bracket_are_all_checked(self):
        """Models write `[a.b, c.d]` unprompted.

        The first pattern matched only a lone id, so a grouped citation failed
        to match at all and slipped past unvalidated — the silent kind of gap,
        where the check reports nothing because it saw nothing.
        """
        answer = AgentAnswer(
            role="quality",
            summary="Причины [q.overall, q.invented.one] и [q.readable; q.invented.two].",
            findings=[],
            limitations=["x"],
            cited_facts=[],
        )
        findings = safety.check_citations(answer, facts_mod.quality_facts(make_bundle()))
        assert findings, "grouped citations were not inspected at all"
        message = findings[0].message
        assert "q.invented.one" in message
        assert "q.invented.two" in message
        # The real ids alongside them are not flagged.
        assert "q.overall" not in message

    def test_ordinary_bracketed_prose_is_not_read_as_a_citation(self):
        """A check that fires on plain punctuation gets switched off."""
        answer = AgentAnswer(
            role="quality",
            summary="Материал ограничен [см. ниже] и [1] требует проверки.",
            findings=[],
            limitations=["x"],
            cited_facts=[],
        )
        assert safety.check_citations(answer, self._sheet()) == []


class TestAskYourSmear:
    """A chat answer is held to the same rules as a report, not looser ones."""

    def _sheet(self):
        from hemoscan_backend.council import ask as ask_mod

        return ask_mod.full_sheet(make_bundle(), [])

    def test_the_question_sees_every_topic_not_one_agent_slice(self):
        """A clinician's question does not respect the council's division."""
        ids = self._sheet().ids()
        assert any(i.startswith("wbc.") for i in ids)
        assert any(i.startswith("rbc.") for i in ids)
        assert any(i.startswith("plt.") for i in ids)
        assert any(i.startswith("q.") for i in ids)

    def test_an_invented_figure_is_withheld_not_annotated(self):
        """Showing it with a warning still puts the claim in front of a reader."""
        from hemoscan_backend.council import ask as ask_mod

        client = StubClient(
            {
                "Ask": {
                    "answerable": True,
                    "answer": "Обнаружено 4321 бластных клеток [c.status].",
                    "cited_facts": ["c.status"],
                    "limitations": ["x"],
                }
            }
        )
        answer = ask_mod.ask(client, make_bundle(), "Сколько бластов?")

        assert answer.blocked is True
        payload = answer.as_dict()
        # The claim is gone: no answer text, no citations, no limitations that
        # would lend it the shape of a considered reply.
        assert payload["answer"] == ""
        assert payload["cited_facts"] == []
        assert payload["limitations"] == []
        # The finding still names the invented figure, and should: that is a
        # diagnostic telling a reviewer what was fabricated, not an assertion
        # about the patient.
        finding = next(f for f in payload["findings"] if f["code"] == "UNGROUNDED_FIGURE")
        assert "4321" in finding["message"]

    def test_a_diagnosis_is_withheld(self):
        from hemoscan_backend.council import ask as ask_mod

        client = StubClient(
            {
                "Ask": {
                    "answerable": True,
                    "answer": "У пациента лейкоз [c.status].",
                    "cited_facts": ["c.status"],
                    "limitations": ["x"],
                }
            }
        )
        answer = ask_mod.ask(client, make_bundle(), "Что это?")
        assert answer.blocked is True
        assert answer.as_dict()["answer"] == ""

    def test_not_having_the_fact_is_a_valid_answer(self):
        """Forcing prose out of an unanswerable question is how invention starts."""
        from hemoscan_backend.council import ask as ask_mod

        client = StubClient(
            {
                "Ask": {
                    "answerable": False,
                    "answer": "В бандле нет данных о фокусе снимка.",
                    "cited_facts": [],
                    "limitations": ["Оценка фокуса не выполнялась."],
                }
            }
        )
        answer = ask_mod.ask(client, make_bundle(), "Насколько резкий снимок?")

        assert answer.blocked is False
        assert answer.answerable is False
        assert answer.as_dict()["answer"]

    def test_a_grounded_answer_passes(self):
        from hemoscan_backend.council import ask as ask_mod

        client = StubClient(
            {
                "Ask": {
                    "answerable": True,
                    "answer": "Статус Red [c.status]; требуется ручная проверка [c.review_required].",
                    "cited_facts": ["c.status", "c.review_required"],
                    "limitations": ["Совпадение стеков — техническое."],
                }
            }
        )
        answer = ask_mod.ask(client, make_bundle(), "Почему Red?")
        assert answer.blocked is False
        assert "Red" in answer.as_dict()["answer"]

    def test_it_runs_on_the_critical_tier(self):
        """No council around it to catch a weak answer; a clinician reads it raw."""
        from hemoscan_backend.council import ask as ask_mod

        client = StubClient(
            {
                "Ask": {
                    "answerable": True,
                    "answer": "Статус Red [c.status].",
                    "cited_facts": ["c.status"],
                    "limitations": ["x"],
                }
            }
        )
        ask_mod.ask(client, make_bundle(), "Почему?")
        assert client.tiers["Ask Your Smear"] == "critical"


class TestAskEndpoint:
    def test_asking_needs_the_run_permission_not_just_read(
        self, client, auth_headers, completed_case
    ):
        """Asking spends money; reading someone else's answer does not."""
        completed_case()
        for role in (UserRole.AUDITOR, UserRole.LAB_TECH):
            response = client.post(
                "/api/cases/CASE-2026-000001/ask",
                headers=auth_headers(role),
                json={"question": "Почему Red?"},
            )
            assert response.status_code == 403, f"{role.value} could ask"

    def test_a_case_without_a_bundle_has_nothing_to_answer_from(
        self, client, auth_headers, smear_png
    ):
        import io

        client.post(
            "/api/cases",
            headers=auth_headers(UserRole.LAB_TECH),
            data={
                "sample_id": "LAB-2026-00042",
                "patient_pseudonym": "PT-2D7A",
                "microscope_id": "MIC-01",
            },
            files={"image": ("smear.png", io.BytesIO(smear_png), "image/png")},
        )
        response = client.post(
            "/api/cases/CASE-2026-000001/ask",
            headers=auth_headers(UserRole.HEMATOLOGIST),
            json={"question": "Почему Red?"},
        )
        assert response.status_code in (404, 503)

    def test_an_empty_question_is_refused_before_any_spend(
        self, client, auth_headers, completed_case
    ):
        completed_case()
        response = client.post(
            "/api/cases/CASE-2026-000001/ask",
            headers=auth_headers(UserRole.HEMATOLOGIST),
            json={"question": "  "},
        )
        assert response.status_code == 422


class TestKeylessProvider:
    """Ollama authenticates with nothing, which the readiness check must know."""

    def test_a_keyless_provider_counts_as_configured(self, monkeypatch):
        from hemoscan_backend.config import get_settings

        monkeypatch.setenv("HEMOSCAN_COUNCIL_LIGHT_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_SPECIALIST_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_CRITICAL_PROVIDER", "ollama")
        for key in ("ANTHROPIC", "OPENAI", "GOOGLE"):
            monkeypatch.setenv(f"HEMOSCAN_{key}_API_KEY", "")
        get_settings.cache_clear()
        try:
            assert get_settings().council_enabled is True
        finally:
            get_settings.cache_clear()

    def test_a_keyed_provider_still_needs_its_key(self, monkeypatch):
        """The keyless exemption must not leak to providers that do bill."""
        from hemoscan_backend.config import get_settings

        monkeypatch.setenv("HEMOSCAN_COUNCIL_LIGHT_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_SPECIALIST_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_CRITICAL_PROVIDER", "google")
        for key in ("ANTHROPIC", "OPENAI", "GOOGLE"):
            monkeypatch.setenv(f"HEMOSCAN_{key}_API_KEY", "")
        get_settings.cache_clear()
        try:
            assert get_settings().council_enabled is False
        finally:
            get_settings.cache_clear()

    def test_a_missing_light_tier_key_disables_the_whole_council(self, monkeypatch):
        from hemoscan_backend.config import get_settings

        monkeypatch.setenv("HEMOSCAN_COUNCIL_LIGHT_PROVIDER", "google")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_SPECIALIST_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_COUNCIL_CRITICAL_PROVIDER", "ollama")
        monkeypatch.setenv("HEMOSCAN_GOOGLE_API_KEY", "")
        get_settings.cache_clear()
        try:
            assert get_settings().council_enabled is False
        finally:
            get_settings.cache_clear()

    def test_local_models_are_priced_at_zero_not_unknown(self):
        """`$0.000` is a measurement; a dash means "we could not work it out"."""
        from hemoscan_backend.council import providers as P

        assert P.estimate_cost("nemotron-3-nano:30b-cloud", 50_000, 20_000) == 0.0
        assert P.estimate_cost("minimax-m3:cloud", 50_000, 20_000) == 0.0
        assert P.estimate_cost("phi4-mini", 50_000, 20_000) == 0.0
        assert P.estimate_cost("mistral", 50_000, 20_000) == 0.0
        assert P.estimate_cost("qwen3:4b-instruct", 50_000, 20_000) == 0.0
        assert P.estimate_cost("nemotron-3-super:cloud", 50_000, 20_000) == 0.0

    def test_every_paid_provider_is_still_reachable(self):
        """The paid tiers stay in the code for when there is budget again."""
        from hemoscan_backend.council import providers as P

        for name in ("anthropic", "openai", "google"):
            with pytest.raises(P.ProviderUnavailable, match="HEMOSCAN_"):
                P.build(name, "")
        assert "claude-opus-5" in P.PRICING
        assert "gpt-5-nano" in P.PRICING
        assert "gemini-3.1-pro-preview" in P.PRICING


class TestWeakModelResilience:
    """What a small local model does wrong, and what the system does about it."""

    def _base_script(self) -> dict:
        good = {
            "summary": "Статус Red, критический сигнал [c.status].",
            "findings": ["Требуется ручная проверка [c.review_required]."],
            "limitations": ["Совпадение стеков — техническое."],
            "cited_facts": ["c.status"],
        }
        return {
            "Image Quality": good,
            "RBC": good,
            "WBC": good,
            "Platelet": good,
            "Protocol": good,
            "Safety": {"approved": True, "note": "Возражений нет.", "problems": []},
            "Report": {
                "short_report": "Статус Red. Требуется приоритетная ручная оценка.",
                "detailed_report": "Знаменатель формулы равен 0 [wbc.denominator].",
                "key_findings": ["ALL-подобный сигнал [wbc.all_like.both]."],
                "limitations": ["Совпадение стеков не клиническое подтверждение."],
                "recommended_next_steps": ["Приоритетная ручная оценка."],
            },
        }

    def test_an_unreadable_reviewer_does_not_kill_the_run(self):
        """The deterministic checks are the guarantee; the reviewer supplements.

        A weak model that answers in prose would otherwise disable the whole
        feature, and a feature people route around protects nobody.
        """
        from hemoscan_backend.council.runner import run_council

        class ReviewerFails(StubClient):
            def ask(self, *, role, **kwargs):
                if "Safety" in role:
                    from hemoscan_backend.council.client import CouncilUnavailable

                    raise CouncilUnavailable("модель ответила текстом вместо структуры")
                return super().ask(role=role, **kwargs)

        client = ReviewerFails(self._base_script())
        result = run_council(make_bundle(), client=client)

        assert result.status == "completed"
        assert result.report is not None
        # And the absence of that layer is stated, not hidden.
        assert result.safety["reviewer_available"] is False
        assert any(f["code"] == "REVIEWER_UNAVAILABLE" for f in result.safety["findings"])
        assert not result.model.endswith(" + ")

    def test_an_unrecognised_verdict_is_neither_approval_nor_refusal(self):
        """Ollama treats `enum` as advice: a real run answered "safe"."""
        from hemoscan_backend.council import safety as s

        assert s._read_approval({"approved": True}) is True
        assert s._read_approval({"approved": False}) is False
        assert s._read_approval({"approved": "safe"}) is True
        assert s._read_approval({"verdict": "pass"}) is True
        assert s._read_approval({"verdict": "fail"}) is False
        # Unreadable stays unreadable — guessing either way is the bug.
        assert s._read_approval({}) is None
        assert s._read_approval({"approved": "возможно"}) is None

    def test_one_silent_agent_costs_one_opinion(self):
        from hemoscan_backend.council.runner import run_council

        class OneAgentFails(StubClient):
            def ask(self, *, role, **kwargs):
                if "Platelet" in role:
                    from hemoscan_backend.council.client import CouncilUnavailable

                    raise CouncilUnavailable("пустой ответ")
                return super().ask(role=role, **kwargs)

        result = run_council(make_bundle(), client=OneAgentFails(self._base_script()))

        assert result.status == "completed"
        assert result.report is not None
        assert any(f["code"] == "AGENT_UNAVAILABLE" for f in result.safety["findings"])
        assert not any(o["agent"] == "platelet" for o in result.opinions)

    def test_every_agent_silent_is_a_failed_run_not_an_empty_report(self):
        from hemoscan_backend.council.runner import run_council

        class AllFail(StubClient):
            def ask(self, *, role, **kwargs):
                from hemoscan_backend.council.client import CouncilUnavailable

                raise CouncilUnavailable("модель недоступна")

        client = AllFail(self._base_script())
        result = run_council(make_bundle(), client=client)

        assert result.status == "failed"
        assert result.report is None
        # No reviewer call on an empty transcript.
        assert not any("Safety" in call for call in client.calls)


class TestAgentPermissions:
    """Stage 7: what each agent may read, declared and checked.

    The council has no tools to allowlist — there is no tool-calling loop, so
    an agent cannot reach for anything at all. Containment is the fact slice it
    is handed. These tests exist because that guarantee used to live in a dict
    literal inside a function, where widening it was a one-line edit nothing
    would catch.
    """

    def test_every_agent_has_a_declared_grant(self):
        from hemoscan_backend.council import agents as agents_mod
        from hemoscan_backend.council import permissions as perms

        assert set(agents_mod.ALL_AGENTS) == set(perms.AGENT_FACT_TOPICS)

    def test_a_sheet_never_carries_facts_the_agent_was_not_granted(self):
        """The permission is checkable because every topic owns an id prefix."""
        from hemoscan_backend.council import agents as agents_mod
        from hemoscan_backend.council import permissions as perms

        bundle = make_bundle()
        history = [{"case_id": "CASE-OLD", "status": "Green", "hb": 120}]

        for agent in perms.AGENT_FACT_TOPICS:
            sheet = agents_mod.sheet_for(agent, bundle, history)
            allowed = perms.allowed_prefixes(agent)
            stray = [f.id for f in sheet.facts if not f.id.startswith(allowed)]
            assert stray == [], f"{agent} видит чужие факты: {stray}"

    def test_the_platelet_agent_cannot_see_blast_facts(self):
        """The concrete case the whole design exists for.

        An agent able to read WBC facts could write a sentence about blasts,
        and that prose would pass every grounding check while being entirely
        outside its remit.
        """
        from hemoscan_backend.council import agents as agents_mod

        sheet = agents_mod.sheet_for("platelet", make_bundle(), [])
        assert not any(f.id.startswith("wbc.") for f in sheet.facts)
        assert "wbc.all_like.both" not in sheet.ids()

    def test_an_undeclared_agent_cannot_be_given_a_sheet(self):
        from hemoscan_backend.council import permissions as perms

        with pytest.raises(KeyError, match="манифесте прав"):
            perms.sheet_for("oncologist", make_bundle(), [])

    def test_no_sheet_leaks_an_identifier_to_a_provider(self):
        """Nothing identifying a patient, sample or tenant may be rendered.

        The fact builders never read these fields, but "never" is worth
        proving: a prompt is the one place in this system where data leaves
        the machine.
        """
        from hemoscan_backend.council import agents as agents_mod
        from hemoscan_backend.council import permissions as perms

        secrets = {
            "patient_pseudonym": "PT-SECRET-8FA2D",
            "sample_id": "LAB-SECRET-05142",
            "tenant": "TENANT-SECRET",
            "organization_id": "ORG-SECRET",
            "image_path": "C:/smears/SECRET-PATH.png",
            "image_sha256": "f" * 64,
        }
        bundle = make_bundle(**secrets)
        # Named in the manifest, so the check cannot be outgrown silently.
        assert set(secrets) == set(perms.FORBIDDEN_BUNDLE_FIELDS)

        for agent in perms.AGENT_FACT_TOPICS:
            rendered = agents_mod.sheet_for(agent, bundle, []).render()
            for field_name, value in secrets.items():
                assert value not in rendered, f"{agent} раскрыл {field_name}"

    def test_a_council_run_never_writes_back_to_the_bundle(self):
        """The engine's verdict is not the council's to touch.

        "The LLM cannot change Red" is the load-bearing claim of the whole
        product. It holds because there is no write path at all — asserted
        here by deep-comparing the bundle across a full run.
        """
        import copy

        from hemoscan_backend.council.runner import run_council

        bundle = make_bundle()
        before = copy.deepcopy(bundle)
        run_council(bundle, client=StubClient(TestRunnerPipeline()._script()))

        assert bundle == before

    def test_the_forbidden_list_is_documented_for_reviewers(self):
        """Each entry is proved elsewhere; this keeps the list from rotting."""
        from hemoscan_backend.council import permissions as perms
        from hemoscan_backend.council.safety import BANNED_PATTERNS

        assert len(perms.FORBIDDEN_CAPABILITIES) == 5
        # Treatment is the one enforced purely by language rules, so it must
        # still have a pattern standing behind it.
        assert any("лечени" in pattern for pattern, _ in BANNED_PATTERNS)


class TestStructuredOpinion:
    """Stage 7: opinions are structured data, not prose that looks structured."""

    def _payload(self, **overrides) -> dict:
        payload = {
            "summary": "Статус Red [c.status].",
            "severity": "critical",
            "confidence": "moderate",
            "evidence": [{"fact_id": "c.status", "note": "Определяет маршрут кейса."}],
            "findings": ["Требуется ручная проверка [c.review_required]."],
            "limitations": ["Совпадение стеков — техническое."],
            "recommended_human_review": ["Пересмотреть WBC вручную."],
            "cited_facts": ["c.status"],
        }
        payload.update(overrides)
        return payload

    def _run(self, **overrides):
        from hemoscan_backend.council.runner import run_council

        script = {
            name: self._payload(**overrides)
            for name in ("Image Quality", "RBC", "WBC", "Platelet", "Protocol")
        }
        script["Safety"] = {"approved": True, "note": "", "problems": []}
        script["Report"] = {
            "short_report": "Статус Red. Требуется приоритетная ручная оценка.",
            "detailed_report": "Знаменатель формулы равен 0.",
            "key_findings": ["ALL-подобный сигнал [wbc.all_like.both]."],
            "limitations": ["Согласие стеков — не клиническое подтверждение."],
            "recommended_next_steps": ["Приоритетная ручная оценка."],
        }
        return run_council(make_bundle(), client=StubClient(script))

    def test_the_value_in_an_evidence_row_comes_from_the_sheet(self):
        """The model names an id; the server supplies the figure.

        This is what makes an evidence row unforgeable — on the wire there is
        no field for the model to write a number into.
        """
        result = self._run()
        opinion = next(o for o in result.opinions if o["agent"] == "quality")
        row = next(r for r in opinion["evidence"] if r["fact_id"] == "c.status")

        assert row["value"] == "Red"
        assert row["source"] == "consensus_summary.status"
        assert row["note"] == "Определяет маршрут кейса."

    def test_a_model_supplied_value_is_ignored_rather_than_trusted(self):
        """A model writing its own value into an evidence row is overruled."""
        result = self._run(
            evidence=[
                {"fact_id": "c.status", "note": "x", "value": "Green", "source": "made/up"}
            ]
        )
        opinion = next(o for o in result.opinions if o["agent"] == "quality")
        row = opinion["evidence"][0]

        assert row["value"] == "Red"
        assert row["source"] == "consensus_summary.status"

    def test_evidence_pointing_at_a_nonexistent_fact_is_rejected(self):
        result = self._run(
            evidence=[{"fact_id": "c.invented", "note": "нет такого факта"}],
            cited_facts=[],
        )
        assert result.status == "blocked"
        assert any(f["code"] == "UNKNOWN_FACT_ID" for f in result.safety["findings"])

    def test_a_missing_severity_becomes_unknown_not_a_guess(self):
        """Soft parsing: a weak model that omits a field loses the field.

        Inventing a severity on the model's behalf would be exactly the
        invention this design exists to prevent, and rejecting the opinion
        would throw away sound analysis over a missing enum.
        """
        from hemoscan_backend.council.client import (
            normalise_confidence,
            normalise_severity,
        )

        assert normalise_severity(None) == "unknown"
        assert normalise_severity("nonsense") == "unknown"
        # Confidence understates instead, which is the safe direction.
        assert normalise_confidence(None) == "limited"

        result = self._run(severity=None, confidence=None)
        opinion = next(o for o in result.opinions if o["agent"] == "quality")
        assert opinion["severity"] == "unknown"
        assert opinion["confidence"] == "limited"

    def test_severity_synonyms_are_read_rather_than_discarded(self):
        """Ollama treats `enum` as advice, so read the words models do use."""
        from hemoscan_backend.council.client import (
            normalise_confidence,
            normalise_severity,
        )

        assert normalise_severity("HIGH") == "critical"
        assert normalise_severity(" Red ") == "critical"
        assert normalise_severity("medium") == "attention"
        assert normalise_confidence("strong") == "high"

    def test_an_opinion_in_the_old_shape_still_yields_evidence(self):
        """Backward compatibility is not politeness — it is kept information.

        A model answering with `cited_facts` and no `evidence` has still said
        which facts it used.
        """
        result = self._run(evidence=[], cited_facts=["c.status", "c.review_required"])
        opinion = next(o for o in result.opinions if o["agent"] == "quality")

        assert [r["fact_id"] for r in opinion["evidence"]] == [
            "c.status",
            "c.review_required",
        ]
        assert opinion["evidence"][0]["value"] == "Red"

    def test_a_diagnosis_hidden_in_the_review_steps_is_caught(self):
        """New fields are checked, or they become the place to smuggle prose."""
        result = self._run(
            recommended_human_review=["Необходимо назначить терапию немедленно."]
        )
        assert result.status == "blocked"
        assert any(
            f["code"] == "DIAGNOSTIC_LANGUAGE" for f in result.safety["findings"]
        )

    def test_an_invented_figure_in_an_evidence_note_is_caught(self):
        result = self._run(
            evidence=[{"fact_id": "c.status", "note": "Доля достигла 99.7% за смену."}]
        )
        assert result.status == "blocked"
        assert any(f["code"] == "UNGROUNDED_FIGURE" for f in result.safety["findings"])

    def test_a_failed_run_is_still_a_readable_record(self):
        """A run that never reached the safety pass has no verdict to show.

        It is persisted and listed all the same — the attempt happened. The
        shape is pinned here because the panel renders it: reading the empty
        verdict as "passed" is what once crashed the whole case screen, and
        filling it with a fabricated `passed: false` would be worse, claiming a
        review that never ran.
        """
        from hemoscan_backend.council.client import CouncilUnavailable
        from hemoscan_backend.council.runner import run_council

        class Unreachable(StubClient):
            def ask(self, *, role, **kwargs):
                raise CouncilUnavailable("провайдер недоступен")

        result = run_council(make_bundle(), client=Unreachable({})).as_dict()

        assert result["status"] == "failed"
        assert result["error"]
        assert result["report"] is None
        # Present but empty: no agent answered, so there is nothing to review.
        assert result["opinions"] == []
        assert result["safety"].get("passed") is False
        assert result["safety"].get("findings")
        # Everything the panel reads unconditionally must exist.
        assert set(result["usage"]) >= {"input_tokens", "output_tokens", "by_model"}
        assert "duration_seconds" in result

    def test_a_run_that_never_started_carries_no_verdict_at_all(self):
        """The other failure path, and the one that crashed the case screen.

        When the provider cannot even be built the runner returns before the
        safety pass exists, leaving `safety` an empty object — and the router
        still persists that record before answering 503. Any reader of a
        council run has to tolerate this shape.
        """
        from hemoscan_backend.council.runner import CouncilResult

        never_started = CouncilResult(
            case_id="CASE-2026-000001", bundle_sha256="", model="", plan={}
        )
        never_started.status = "failed"
        never_started.error = "Виртуальный консилиум отключён."
        payload = never_started.as_dict()

        assert payload["safety"] == {}
        assert payload["opinions"] == []
        assert payload["report"] is None
        # The estimate is absent rather than a misleading zero.
        assert payload["usage"]["estimated_usd"] is None

    def test_the_reviewer_reads_the_same_text_the_report_is_built_from(self):
        """One renderer for both, so review and report cannot diverge."""
        from hemoscan_backend.council.client import AgentAnswer, EvidenceItem

        answer = AgentAnswer(
            role="wbc",
            summary="Сводка.",
            findings=["Находка."],
            limitations=["Ограничение."],
            cited_facts=["c.status"],
            severity="critical",
            confidence="high",
            evidence=[
                EvidenceItem(
                    "c.status",
                    "Статус консенсуса",
                    "Red",
                    "consensus_summary.status",
                    "важно",
                )
            ],
            recommended_human_review=["Пересмотреть вручную."],
        )
        rendered = answer.render()

        assert "severity=critical" in rendered
        assert "confidence=high" in rendered
        assert "[c.status] Статус консенсуса: Red" in rendered
        assert "Пересмотреть вручную." in rendered
