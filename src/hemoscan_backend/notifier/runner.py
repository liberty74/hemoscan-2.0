"""Panic Room notifications (PRODUCT_PLAN.md §8).

Tells the shift about a critical alert and escalates while nobody
acknowledges it. Rules:

**Read alerts, never write them.** Alerts come from the worker, from a sealed
result. The notifier only reads them and appends to its own journal
(``alert_notifications``) and to the audit log.

**Acknowledging is what stops it.** An alert that is acknowledged or resolved
gets no further messages. Level 0 goes to the shift at once; every
``notify_escalate_after_minutes`` without acknowledgement adds one escalation
level, up to ``notify_max_escalations``. A notifier that was down for an hour
jumps straight to the level that is due instead of replaying the ones it
missed.

**A message carries no patient data.** Case ID, alert code, how long it has
been open and a link. No pseudonym, sample ID or image: a chat or a mailbox
is outside HemoVault. Wording follows the Claims Matrix: a model signal and a
request for manual review, never a diagnosis.

**At least once.** A message is sent, then journalled. A crash between the two
can repeat one message; it can never lose one. A failed delivery is retried on
the next sweeps, up to ``MAX_ATTEMPTS`` per recipient and level.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import Settings, get_settings
from ..db.base import SessionLocal
from ..db.enums import ActorType, AlertSeverity, AlertStatus, AuditAction
from ..db.models import Alert, AlertNotification, Case, Organization
from ..services import audit
from .channels import Channel, Delivery, EmailChannel, Recipient, TelegramChannel

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
ACTOR_ID = "panic-room-notifier"

ALERT_TEXT = {
    "CONSENSUS_RED": "Критический сигнал модели (Red). Нужна приоритетная ручная проверка мазка.",
    "CONSENSUS_NO_RESULT": "Анализ не дал результата. Нужен повторный анализ или новый мазок.",
    "CONSENSUS_YELLOW": "Сигнал ниже критического (Yellow). Нужна ручная проверка до закрытия кейса.",
}


class NotifierMisconfigured(RuntimeError):
    """The notifier cannot run with the current settings."""


@dataclass(frozen=True)
class Planned:
    alert_id: object
    organization_id: object
    case_id: str
    level: int
    recipient: Recipient
    subject: str
    text: str


@dataclass
class SweepResult:
    outcomes: list[tuple[Planned, Delivery | None]] = field(default_factory=list)

    @property
    def delivered(self) -> int:
        return sum(1 for _, d in self.outcomes if d is not None and d.delivered)

    @property
    def failed(self) -> int:
        return sum(1 for _, d in self.outcomes if d is not None and not d.delivered)

    def summary(self) -> str:
        if not self.outcomes:
            return "Нечего отправлять."
        planned = sum(1 for _, d in self.outcomes if d is None)
        if planned:
            return f"Будет отправлено: {planned}."
        return f"Доставлено: {self.delivered}, ошибок: {self.failed}."


def _aware(moment: datetime) -> datetime:
    # SQLite hands back naive datetimes; they are UTC (CURRENT_TIMESTAMP).
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def build_channels(settings: Settings) -> dict[str, Channel]:
    channels: dict[str, Channel] = {}
    if settings.notify_telegram_bot_token.strip():
        channels["telegram"] = TelegramChannel(settings.notify_telegram_bot_token.strip())
    if settings.notify_smtp_host.strip() and settings.notify_email_from.strip():
        channels["email"] = EmailChannel(
            host=settings.notify_smtp_host.strip(),
            port=settings.notify_smtp_port,
            sender=settings.notify_email_from.strip(),
            user=settings.notify_smtp_user,
            password=settings.notify_smtp_password,
            starttls=settings.notify_smtp_starttls,
        )
    return channels


class AlertNotifier:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        channels: dict[str, Channel] | None = None,
        session_factory: Callable[[], Session] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.channels = build_channels(self.settings) if channels is None else channels
        self._sessions = session_factory or SessionLocal
        self._stop = threading.Event()
        self._check_config()

    # --- configuration ---

    def _check_config(self) -> None:
        s = self.settings
        if not s.notify_tenant_id.strip():
            raise NotifierMisconfigured(
                "не задан HEMOSCAN_NOTIFY_TENANT_ID: один процесс уведомлений обслуживает одну лабораторию"
            )
        if not any(self.recipients(level) for level in (0, 1)):
            raise NotifierMisconfigured(
                "нет ни одного получателя: задайте Telegram (токен бота и chat ID) или почту (SMTP и адреса)"
            )

    def recipients(self, level: int) -> list[Recipient]:
        """Shift for level 0; the escalation list for later levels, or the
        shift again when no escalation list is configured."""

        s = self.settings
        out: list[Recipient] = []
        if "telegram" in self.channels:
            chats = s.notify_telegram_shift if level == 0 else (s.notify_telegram_escalation or s.notify_telegram_shift)
            out += [Recipient("telegram", chat) for chat in chats]
        if "email" in self.channels:
            emails = s.notify_email_shift if level == 0 else (s.notify_email_escalation or s.notify_email_shift)
            out += [Recipient("email", address) for address in emails]
        return out

    def _organization_id(self, session: Session):
        org_id = session.execute(
            select(Organization.id).where(Organization.tenant_id == self.settings.notify_tenant_id.strip())
        ).scalar_one_or_none()
        if org_id is None:
            raise NotifierMisconfigured(f"лаборатория {self.settings.notify_tenant_id!r} не найдена")
        return org_id

    # --- planning ---

    def _message(self, alert: Alert, case_id: str, level: int, now: datetime) -> tuple[str, str]:
        minutes = int((now - _aware(alert.created_at)).total_seconds() // 60)
        critical = alert.severity is AlertSeverity.CRITICAL
        if level == 0:
            subject = f"HemoScan · {case_id} · {'критический сигнал' if critical else 'сигнал для проверки'}"
        else:
            subject = f"HemoScan · {case_id} · эскалация {level}: нет подтверждения {minutes} мин"
        lines = [
            ALERT_TEXT.get(alert.code, "Сигнал модели. Нужна ручная проверка."),
            "Система не ставит диагноз: решение принимает специалист.",
            f"Тревога открыта {_aware(alert.created_at):%d.%m %H:%M} UTC" + (f", не подтверждена {minutes} мин." if level else "."),
        ]
        if self.settings.notify_app_url.strip():
            lines.append(f"Panic Room: {self.settings.notify_app_url.strip().rstrip('/')}/app/panic")
        return subject, "\n".join(lines)

    def plan(self, session: Session, now: datetime) -> list[Planned]:
        s = self.settings
        org_id = self._organization_id(session)
        severities = [AlertSeverity.CRITICAL] + ([AlertSeverity.WARNING] if s.notify_warnings else [])
        rows = session.execute(
            select(Alert, Case.case_id)
            .join(Case, Case.id == Alert.case_pk)
            .where(
                Alert.organization_id == org_id,
                Alert.status == AlertStatus.OPEN,
                Alert.severity.in_(severities),
            )
            .order_by(Alert.created_at)
        ).all()

        step = timedelta(minutes=s.notify_escalate_after_minutes)
        max_age = timedelta(hours=s.notify_max_age_hours)
        planned: list[Planned] = []
        for alert, case_id in rows:
            age = now - _aware(alert.created_at)
            if age > max_age:
                continue
            journal = session.execute(
                select(AlertNotification).where(AlertNotification.alert_pk == alert.id)
            ).scalars().all()
            delivered: set[tuple[int, str]] = set()
            attempts: dict[tuple[int, str], int] = {}
            for entry in journal:
                key = (entry.level, entry.recipient_key)
                attempts[key] = attempts.get(key, 0) + 1
                if entry.delivered:
                    delivered.add(key)

            top = s.notify_max_escalations if alert.severity is AlertSeverity.CRITICAL else 0
            due = min(top, int(age / step)) if age >= timedelta(0) else 0
            highest = max((level for level, _ in attempts), default=0)
            levels = {0}
            if highest:
                levels.add(highest)      # finish a level already started
            if due > highest:
                levels.add(due)          # jump to the level that is due now

            for level in sorted(levels):
                subject, text = self._message(alert, case_id, level, now)
                for recipient in self.recipients(level):
                    key = (level, recipient.key)
                    if key in delivered or attempts.get(key, 0) >= MAX_ATTEMPTS:
                        continue
                    planned.append(
                        Planned(alert.id, alert.organization_id, case_id, level, recipient, subject, text)
                    )
        return planned

    # --- sending ---

    def sweep(self, now: datetime | None = None, *, dry_run: bool = False) -> SweepResult:
        now = now or datetime.now(timezone.utc)
        with self._sessions() as session:
            planned = self.plan(session, now)
        result = SweepResult()
        if dry_run:
            result.outcomes = [(p, None) for p in planned]
            return result

        for item in planned:
            outcome = self.channels[item.recipient.channel].send(item.recipient.address, item.subject, item.text)
            result.outcomes.append((item, outcome))
            with self._sessions() as session:
                session.add(
                    AlertNotification(
                        organization_id=item.organization_id,
                        alert_pk=item.alert_id,
                        level=item.level,
                        channel=item.recipient.channel,
                        recipient=item.recipient.masked,
                        recipient_key=item.recipient.key,
                        delivered=outcome.delivered,
                        error=(outcome.error or None) and outcome.error[:500],
                        sent_at=now,
                    )
                )
                audit.record(
                    session,
                    action=AuditAction.ALERT_NOTIFIED,
                    entity_type="alert",
                    entity_id=str(item.alert_id),
                    organization_id=item.organization_id,
                    actor_id=ACTOR_ID,
                    actor_type=ActorType.SERVICE,
                    payload={
                        "level": item.level,
                        "channel": item.recipient.channel,
                        "recipient": item.recipient.masked,
                        "delivered": outcome.delivered,
                        "error": outcome.error,
                    },
                )
                session.commit()
            if outcome.delivered:
                logger.info("%s level %s -> %s", item.case_id, item.level, item.recipient.masked)
            else:
                logger.warning("%s level %s -> %s FAILED: %s", item.case_id, item.level, item.recipient.masked, outcome.error)
        return result

    def send_test(self) -> list[tuple[Recipient, Delivery]]:
        """One test message to every configured recipient. Touches no alert."""

        seen: dict[str, Recipient] = {}
        for level in (0, 1):
            for recipient in self.recipients(level):
                seen.setdefault(recipient.key, recipient)
        subject = "HemoScan · проверка канала уведомлений"
        text = "Это проверочное сообщение. Если оно пришло, тревоги Panic Room дойдут сюда же."
        return [(r, self.channels[r.channel].send(r.address, subject, text)) for r in seen.values()]

    # --- loop ---

    def request_stop(self) -> None:
        self._stop.set()

    def run_forever(self) -> None:
        logger.info("Panic Room notifier started for %s.", self.settings.notify_tenant_id)
        while not self._stop.is_set():
            try:
                result = self.sweep()
                if result.outcomes:
                    logger.info(result.summary())
            except NotifierMisconfigured:
                raise
            except Exception:
                # The database may be restarting; the next sweep retries.
                logger.exception("Notifier sweep failed")
            self._stop.wait(self.settings.notify_poll_seconds)
        logger.info("Panic Room notifier stopped.")
