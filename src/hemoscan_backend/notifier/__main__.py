"""Panic Room notifier entry point.

    python -m hemoscan_backend.notifier --test       one test message to every recipient
    python -m hemoscan_backend.notifier --dry-run    what the next sweep would send
    python -m hemoscan_backend.notifier --once       one sweep (for a scheduler)
    python -m hemoscan_backend.notifier              run until stopped

Its own process, like the watcher: a Telegram outage must not slow the API.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys

from ..config import get_settings
from .runner import AlertNotifier, NotifierMisconfigured


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HemoScan Panic Room: Telegram / e-mail alerts with escalation.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="Send one test message to every recipient.")
    mode.add_argument("--dry-run", action="store_true", help="Show what the next sweep would send; send nothing.")
    mode.add_argument("--once", action="store_true", help="One sweep, then exit.")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    settings = get_settings()
    if not settings.notify_enabled and not args.dry_run:
        print("Уведомления выключены. Включите: HEMOSCAN_NOTIFY_ENABLED=true", file=sys.stderr)
        return 2
    try:
        notifier = AlertNotifier(settings=settings)
    except NotifierMisconfigured as error:
        print(f"Уведомления не настроены: {error}", file=sys.stderr)
        return 2

    try:
        if args.test:
            outcomes = notifier.send_test()
            for recipient, delivery in outcomes:
                print(f"{'OK    ' if delivery.delivered else 'ОШИБКА'}  {recipient.masked}  {delivery.error or ''}")
            return 0 if all(d.delivered for _, d in outcomes) else 1
        if args.dry_run or args.once:
            result = notifier.sweep(dry_run=args.dry_run)
            for item, delivery in result.outcomes:
                state = "план  " if delivery is None else ("OK    " if delivery.delivered else "ОШИБКА")
                print(f"{state}  {item.case_id}  уровень {item.level}  {item.recipient.masked}")
            print(result.summary())
            return 1 if result.failed else 0
    except NotifierMisconfigured as error:
        print(f"Уведомления не настроены: {error}", file=sys.stderr)
        return 2

    for received in (signal.SIGINT, signal.SIGTERM):
        signal.signal(received, lambda *_: notifier.request_stop())
    notifier.run_forever()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
