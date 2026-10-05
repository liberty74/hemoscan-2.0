"""Lab Radar drift alarm (PRODUCT_PLAN.md §11).

A microscope whose lamp is dying, a new batch of stain or an operator who
stopped checking focus shows up first as more cases without a usable result,
more disagreement between the two stacks, more unreadable cells. This module
compares the last week with the four weeks before it, per microscope and per
operator, with a standard p-chart: an alarm when the recent rate is above the
baseline rate plus three standard errors for the recent sample size.

Guards against crying wolf: no verdict below ``MIN_RECENT`` recent and
``MIN_BASELINE`` baseline cases, at least ``MIN_EVENTS`` recent events, and a
baseline of zero is treated as half an event so one bad case is not an alarm.

These are laboratory-process signals. They never touch a case's consensus
status, and a drift alarm is not a statement about any patient.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

RECENT_DAYS = 7
BASELINE_DAYS = 28
MIN_RECENT = 10
MIN_BASELINE = 20
MIN_EVENTS = 3
SIGMAS = 3.0

METRICS = {
    "no_result": (
        "Нет пригодного результата",
        "Проверьте камеру, фокус и окраску; посмотрите отбракованные кадры.",
    ),
    "discordant": (
        "Стеки расходятся",
        "Модели видят непривычные снимки: проверьте свет, баланс белого и окраску.",
    ),
    "unreadable": (
        "Нечитаемые клетки",
        "Проверьте толщину мазка, фокус и чистоту оптики.",
    ),
}


@dataclass(frozen=True)
class CaseFacts:
    created_at: datetime
    microscope: str
    operator: str
    no_result: bool
    discordant: bool | None     # None: no completed analysis to judge
    unreadable: bool | None     # None: no sealed bundle to judge


@dataclass(frozen=True)
class DriftAlarm:
    scope_type: str
    scope: str
    metric: str
    recent_events: int
    recent_cases: int
    baseline_events: int
    baseline_cases: int
    recent_rate: float
    baseline_rate: float
    upper_limit: float
    message: str


def _rate(rows: list[CaseFacts], metric: str) -> tuple[int, int]:
    judged = [getattr(row, metric) for row in rows if getattr(row, metric) is not None]
    return sum(1 for value in judged if value), len(judged)


def detect(cases: list[CaseFacts], now: datetime) -> list[DriftAlarm]:
    recent_from = now - timedelta(days=RECENT_DAYS)
    baseline_from = recent_from - timedelta(days=BASELINE_DAYS)
    alarms: list[DriftAlarm] = []
    for scope_type in ("microscope", "operator"):
        scopes = sorted({getattr(case, scope_type) for case in cases})
        for scope in scopes:
            mine = [case for case in cases if getattr(case, scope_type) == scope]
            recent = [case for case in mine if case.created_at >= recent_from]
            baseline = [case for case in mine if baseline_from <= case.created_at < recent_from]
            for metric, (title, advice) in METRICS.items():
                k, n = _rate(recent, metric)
                k0, n0 = _rate(baseline, metric)
                if n < MIN_RECENT or n0 < MIN_BASELINE or k < MIN_EVENTS:
                    continue
                p0 = max(k0, 0.5) / n0
                limit = p0 + SIGMAS * math.sqrt(p0 * (1 - p0) / n)
                p = k / n
                if p <= limit:
                    continue
                label = "прибор" if scope_type == "microscope" else "оператор"
                alarms.append(
                    DriftAlarm(
                        scope_type=scope_type,
                        scope=scope,
                        metric=metric,
                        recent_events=k,
                        recent_cases=n,
                        baseline_events=k0,
                        baseline_cases=n0,
                        recent_rate=round(p, 4),
                        baseline_rate=round(k0 / n0, 4),
                        upper_limit=round(limit, 4),
                        message=(
                            f"{title}, {label} {scope}: {p:.0%} за {RECENT_DAYS} дней ({k} из {n}) "
                            f"против {k0 / n0:.0%} за {BASELINE_DAYS} дней до этого. {advice}"
                        ),
                    )
                )
    alarms.sort(key=lambda a: (-(a.recent_rate - a.upper_limit), a.scope_type, a.scope, a.metric))
    return alarms
