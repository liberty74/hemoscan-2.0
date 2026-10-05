"""Panic Room notifications (plan §8): the shift hears about a critical alert
at once, escalation follows while nobody acknowledges it, and no message
carries patient data."""

from __future__ import annotations

import smtplib
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.config import Settings  # noqa: E402
from hemoscan_backend.db.enums import (  # noqa: E402
    AlertStatus,
    AnalysisState,
    AuditAction,
    CaseLifecycle,
    ConsensusStatus,
    UserRole,
)
from hemoscan_backend.db.models import (  # noqa: E402
    Alert,
    AlertNotification,
    Analysis,
    AuditLogEntry,
    Case,
    Organization,
    Patient,
)
from hemoscan_backend.notifier import AlertNotifier, NotifierMisconfigured  # noqa: E402
from hemoscan_backend.notifier.__main__ import main as notifier_main  # noqa: E402
from hemoscan_backend.notifier.channels import (  # noqa: E402
    Delivery,
    EmailChannel,
    Recipient,
    TelegramChannel,
)
from hemoscan_backend.services import workflow  # noqa: E402

TWIN_REPORT_RED = {
    "fusion": {"decision_quality": "limited", "technical_agreement": "partial"},
    "disagreements": [{"code": "TB_CELL_EXPERT_DISAGREEMENT", "severity": "critical"}],
    "module_consensus": {"leukemia": {"all_like_safety_union_count": 3}},
}

BOT_TOKEN = "123456:SECRET-BOT-TOKEN"


class FakeChannel:
    def __init__(self, name: str, *, fail: bool = False) -> None:
        self.name = name
        self.fail = fail
        self.sent: list[tuple[str, str, str]] = []

    def send(self, address: str, subject: str, text: str) -> Delivery:
        self.sent.append((address, subject, text))
        return Delivery(False, f"{self.name} down") if self.fail else Delivery(True)


def _settings(**overrides) -> Settings:
    values = dict(
        notify_enabled=True,
        notify_tenant_id="LAB-TEST",
        notify_app_url="https://lab.example.kz/",
        notify_telegram_bot_token=BOT_TOKEN,
        notify_telegram_chat_ids="1001",
        notify_telegram_escalation_chat_ids="2002",
        notify_smtp_host="smtp.lab.test",
        notify_email_from="hemoscan@lab.test",
        notify_email_to="shift@lab.test",
        notify_escalate_after_minutes=15,
        notify_max_escalations=2,
    )
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def channels():
    return {"telegram": FakeChannel("telegram"), "email": FakeChannel("email")}


@pytest.fixture
def make_notifier(session_factory, channels):
    def factory(**overrides) -> AlertNotifier:
        return AlertNotifier(settings=_settings(**overrides), channels=channels, session_factory=session_factory)

    return factory


@pytest.fixture
def red_alert(session_factory, organization, completed_case):
    """An open critical alert; returns (alert id, the moment it was raised)."""

    def factory(consensus: ConsensusStatus = ConsensusStatus.RED):
        case, analysis, _ = completed_case(consensus)
        with session_factory() as db:
            workflow.raise_alerts_for_analysis(
                db,
                organization_id=organization.id,
                case_pk=case.id,
                case_id=case.case_id,
                analysis_pk=analysis.id,
                consensus=consensus,
                twin_report=TWIN_REPORT_RED,
                actor_id="worker",
            )
            db.commit()
            alert = db.query(Alert).filter(Alert.case_pk == case.id).one()
            raised = alert.created_at.replace(tzinfo=timezone.utc)
            return alert.id, raised

    return factory


def _journal(session_factory, alert_id):
    with session_factory() as db:
        return (
            db.query(AlertNotification)
            .filter(AlertNotification.alert_pk == alert_id)
            .order_by(AlertNotification.level, AlertNotification.channel)
            .all()
        )


class TestFirstNotice:
    def test_red_alert_reaches_the_shift_on_every_channel(
        self, make_notifier, red_alert, channels, session_factory
    ):
        alert_id, t0 = red_alert()
        result = make_notifier().sweep(t0 + timedelta(seconds=20))

        assert result.delivered == 2 and result.failed == 0
        assert [a for a, _, _ in channels["telegram"].sent] == ["1001"]
        assert [a for a, _, _ in channels["email"].sent] == ["shift@lab.test"]
        rows = _journal(session_factory, alert_id)
        assert [(r.level, r.channel, r.delivered) for r in rows] == [(0, "email", True), (0, "telegram", True)]
        assert {r.recipient for r in rows} == {"tg:…1001", "s***@lab.test"}
        with session_factory() as db:
            audited = db.query(AuditLogEntry).filter(AuditLogEntry.action == AuditAction.ALERT_NOTIFIED).count()
        assert audited == 2

    def test_message_names_the_case_but_carries_no_patient_data(
        self, make_notifier, red_alert, channels
    ):
        _, t0 = red_alert()
        make_notifier().sweep(t0)
        _, subject, text = channels["telegram"].sent[0]
        assert "CASE-2026-000001" in subject
        assert "https://lab.example.kz/app/panic" in text
        assert "не ставит диагноз" in text
        for private in ("PT-TEST", "LAB-2026-00001", "MIC-01"):
            assert private not in subject + text

    def test_a_delivered_notice_is_not_repeated(self, make_notifier, red_alert, channels):
        _, t0 = red_alert()
        notifier = make_notifier()
        notifier.sweep(t0)
        assert notifier.sweep(t0 + timedelta(minutes=5)).outcomes == []
        assert len(channels["telegram"].sent) == 1

    def test_green_and_yellow_stay_quiet_by_default(self, make_notifier, red_alert, channels):
        _, t0 = red_alert(ConsensusStatus.YELLOW)
        assert make_notifier().sweep(t0 + timedelta(hours=2)).outcomes == []

    def test_yellow_when_asked_gets_one_notice_and_no_escalation(
        self, make_notifier, red_alert, channels
    ):
        _, t0 = red_alert(ConsensusStatus.YELLOW)
        notifier = make_notifier(notify_warnings=True)
        assert notifier.sweep(t0).delivered == 2
        assert "сигнал для проверки" in channels["telegram"].sent[0][1]
        assert notifier.sweep(t0 + timedelta(hours=2)).outcomes == []


class TestEscalation:
    def test_unacknowledged_alert_escalates_step_by_step_then_stops(
        self, make_notifier, red_alert, channels, session_factory
    ):
        alert_id, t0 = red_alert()
        notifier = make_notifier()
        notifier.sweep(t0)
        assert notifier.sweep(t0 + timedelta(minutes=14)).outcomes == []

        notifier.sweep(t0 + timedelta(minutes=15))
        assert channels["telegram"].sent[-1][0] == "2002"           # the escalation chat, not the shift
        assert "эскалация 1" in channels["telegram"].sent[-1][1]
        assert "не подтверждена 15 мин" in channels["telegram"].sent[-1][2]

        notifier.sweep(t0 + timedelta(minutes=30))
        assert "эскалация 2" in channels["telegram"].sent[-1][1]
        assert notifier.sweep(t0 + timedelta(minutes=90)).outcomes == []   # max_escalations = 2
        assert sorted({r.level for r in _journal(session_factory, alert_id)}) == [0, 1, 2]

    def test_acknowledging_stops_the_escalation(
        self, make_notifier, red_alert, channels, client, auth_headers
    ):
        alert_id, t0 = red_alert()
        notifier = make_notifier()
        notifier.sweep(t0)
        response = client.post(
            f"/api/alerts/{alert_id}/acknowledge",
            headers=auth_headers(UserRole.HEMATOLOGIST),
            json={"note": "Смотрю."},
        )
        assert response.status_code == 200
        assert notifier.sweep(t0 + timedelta(minutes=45)).outcomes == []

    def test_a_late_notifier_jumps_to_the_level_that_is_due(
        self, make_notifier, red_alert, session_factory
    ):
        alert_id, t0 = red_alert()
        # down for 40 minutes: the shift still gets the first notice, and the
        # escalation goes straight to level 2 instead of replaying level 1
        make_notifier().sweep(t0 + timedelta(minutes=40))
        assert sorted({r.level for r in _journal(session_factory, alert_id)}) == [0, 2]

    def test_without_an_escalation_list_the_shift_is_reminded(
        self, make_notifier, red_alert, channels
    ):
        _, t0 = red_alert()
        notifier = make_notifier(notify_telegram_escalation_chat_ids="")
        notifier.sweep(t0)
        notifier.sweep(t0 + timedelta(minutes=15))
        assert [a for a, _, _ in channels["telegram"].sent] == ["1001", "1001"]

    def test_backlog_older_than_max_age_is_left_to_the_screen(self, make_notifier, red_alert):
        _, t0 = red_alert()
        assert make_notifier(notify_max_age_hours=1).sweep(t0 + timedelta(hours=2)).outcomes == []


class TestFailures:
    def test_a_dead_channel_does_not_block_the_other_and_is_retried_three_times(
        self, make_notifier, red_alert, channels, session_factory
    ):
        alert_id, t0 = red_alert()
        channels["email"].fail = True
        notifier = make_notifier()
        first = notifier.sweep(t0)
        assert first.delivered == 1 and first.failed == 1
        notifier.sweep(t0 + timedelta(minutes=1))
        notifier.sweep(t0 + timedelta(minutes=2))
        assert notifier.sweep(t0 + timedelta(minutes=3)).outcomes == []   # gave up after 3 attempts
        failed = [r for r in _journal(session_factory, alert_id) if not r.delivered]
        assert len(failed) == 3 and all(r.error == "email down" for r in failed)

    def test_another_laboratorys_alerts_are_never_sent(
        self, make_notifier, red_alert, channels, session_factory, make_user
    ):
        with session_factory() as db:
            other = Organization(tenant_id="LAB-OTHER", display_name="Other")
            db.add(other)
            db.commit()
            db.refresh(other)
        owner = make_user(UserRole.LAB_TECH, email="tech@other.test", org=other)
        with session_factory() as db:
            patient = Patient(organization_id=other.id, pseudonym="PT-OTHER")
            db.add(patient)
            db.flush()
            case = Case(
                organization_id=other.id,
                patient_id=patient.id,
                created_by_user_id=owner.id,
                case_id="CASE-2026-000009",
                sample_id="LAB-2026-00009",
                microscope_id="MIC-09",
                lifecycle_status=CaseLifecycle.READY_FOR_REVIEW,
                consensus_status=ConsensusStatus.RED,
                source_image_key="k",
                source_image_sha256="0" * 64,
                source_image_local_path="/tmp/x.png",
                source_image_media_type="image/png",
                source_image_bytes=1,
            )
            db.add(case)
            db.flush()
            analysis = Analysis(
                organization_id=other.id, case_pk=case.id, requested_by_user_id=owner.id,
                state=AnalysisState.COMPLETED,
                consensus_status=ConsensusStatus.RED,
            )
            db.add(analysis)
            db.flush()
            workflow.raise_alerts_for_analysis(
                db, organization_id=other.id, case_pk=case.id, case_id=case.case_id,
                analysis_pk=analysis.id, consensus=ConsensusStatus.RED,
                twin_report=TWIN_REPORT_RED, actor_id="worker",
            )
            db.commit()
        _, t0 = red_alert()
        make_notifier().sweep(t0)
        texts = " ".join(subject for _, subject, _ in channels["telegram"].sent)
        assert "CASE-2026-000001" in texts and "CASE-2026-000009" not in texts

    def test_dry_run_sends_and_records_nothing(self, make_notifier, red_alert, channels, session_factory):
        alert_id, t0 = red_alert()
        result = make_notifier().sweep(t0, dry_run=True)
        assert len(result.outcomes) == 2 and result.summary() == "Будет отправлено: 2."
        assert channels["telegram"].sent == [] and _journal(session_factory, alert_id) == []


class TestConfiguration:
    def test_tenant_is_required(self, session_factory, channels):
        with pytest.raises(NotifierMisconfigured, match="TENANT"):
            AlertNotifier(settings=_settings(notify_tenant_id=""), channels=channels, session_factory=session_factory)

    def test_at_least_one_recipient_is_required(self, session_factory):
        with pytest.raises(NotifierMisconfigured, match="получателя"):
            AlertNotifier(settings=_settings(), channels={}, session_factory=session_factory)

    def test_unknown_tenant_is_reported_on_sweep(self, make_notifier):
        with pytest.raises(NotifierMisconfigured, match="не найдена"):
            make_notifier(notify_tenant_id="LAB-NOPE").sweep()

    def test_disabled_by_default(self, monkeypatch, capsys):
        from hemoscan_backend import config

        monkeypatch.setattr(config.get_settings(), "notify_enabled", False)
        assert notifier_main(["--once"]) == 2
        assert "выключены" in capsys.readouterr().err

    def test_send_test_reaches_every_recipient_once(self, make_notifier, channels):
        outcomes = make_notifier(notify_email_escalation_to="head@lab.test").send_test()
        assert sorted(r.masked for r, d in outcomes if d.delivered) == ["h***@lab.test", "s***@lab.test", "tg:…1001", "tg:…2002"]


class TestChannels:
    def test_telegram_success(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["body"] = request.content.decode()
            return httpx.Response(200, json={"ok": True, "result": {}})

        channel = TelegramChannel(BOT_TOKEN, client=httpx.Client(transport=httpx.MockTransport(handler)))
        assert channel.send("1001", "Тема", "Текст") == Delivery(True)
        assert seen["url"].endswith("/sendMessage") and '"chat_id":"1001"' in seen["body"].replace(" ", "")

    def test_telegram_errors_never_leak_the_token(self):
        def refused(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

        def rejected(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"ok": False, "description": "Bad Request: chat not found"})

        for handler in (refused, rejected):
            channel = TelegramChannel(BOT_TOKEN, client=httpx.Client(transport=httpx.MockTransport(handler)))
            delivery = channel.send("1001", "s", "t")
            assert not delivery.delivered
            assert "SECRET" not in delivery.error and "123456" not in delivery.error
        assert "chat not found" in delivery.error

    def test_email_uses_starttls_and_login(self):
        calls = []

        class FakeSMTP:
            def __init__(self, host, port, timeout):
                calls.append(("connect", host, port))

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def starttls(self):
                calls.append(("starttls",))

            def login(self, user, password):
                calls.append(("login", user))

            def send_message(self, message):
                calls.append(("send", message["To"], message["Subject"]))

        channel = EmailChannel(host="smtp.lab.test", port=587, sender="h@lab.test", user="bot", password="pw", smtp_factory=FakeSMTP)
        assert channel.send("shift@lab.test", "Тема", "Текст").delivered
        assert calls == [("connect", "smtp.lab.test", 587), ("starttls",), ("login", "bot"), ("send", "shift@lab.test", "Тема")]

    def test_email_failure_is_an_outcome_not_an_exception(self):
        def broken(*_args, **_kwargs):
            raise smtplib.SMTPConnectError(421, b"busy")

        delivery = EmailChannel(host="x", port=25, sender="a@b", smtp_factory=broken).send("c@d", "s", "t")
        assert not delivery.delivered and "SMTPConnectError" in delivery.error

    def test_recipient_masking(self):
        assert Recipient("telegram", "-1001234567890").masked == "tg:…7890"
        assert Recipient("email", "doctor@clinic.kz").masked == "d***@clinic.kz"
        assert Recipient("email", "a@b").key != Recipient("telegram", "a@b").key


class TestTimeline:
    def test_timeline_shows_who_was_told_and_who_looked(
        self, make_notifier, red_alert, client, auth_headers, channels
    ):
        alert_id, t0 = red_alert()
        channels["email"].fail = True
        make_notifier().sweep(t0)
        headers = auth_headers(UserRole.HEMATOLOGIST)
        assert client.post(f"/api/alerts/{alert_id}/acknowledge", headers=headers, json={"note": "Смотрю мазок."}).status_code == 200

        response = client.get(f"/api/alerts/{alert_id}/timeline", headers=headers)
        assert response.status_code == 200, response.text
        body = response.json()
        kinds = [e["kind"] for e in body["events"]]
        assert kinds[0] == "raised" and kinds[-1] == "acknowledged"
        assert sorted(kinds[1:3]) == ["notified", "notify_failed"]
        acknowledged = body["events"][-1]
        assert acknowledged["actor"] == "Hematologist" and acknowledged["detail"] == "Смотрю мазок."
        assert body["minutes_to_first_notice"] == 0.0
        assert body["minutes_to_acknowledge"] is not None and body["minutes_to_resolve"] is None
        assert body["status"] == AlertStatus.ACKNOWLEDGED.value

    def test_timeline_is_scoped_to_the_organization(
        self, red_alert, client, make_user, sign_in, session_factory
    ):
        alert_id, _ = red_alert()
        with session_factory() as db:
            other = Organization(tenant_id="LAB-OTHER", display_name="Other")
            db.add(other)
            db.commit()
            db.refresh(other)
        outsider = make_user(UserRole.HEMATOLOGIST, email="outsider@other.test", org=other)
        token = sign_in(outsider.email)["tokens"]["access_token"]
        response = client.get(f"/api/alerts/{alert_id}/timeline", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 404
