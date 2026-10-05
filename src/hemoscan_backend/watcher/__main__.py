"""Watch-folder entry point.

    python -m hemoscan_backend.watcher --dry-run --once
    python -m hemoscan_backend.watcher

A separate process from the API and from the inference worker. A folder scan
that stalls on a disconnected network share must not take the clinician's
interface down with it.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys

from .runner import WatchFolderMisconfigured, WatchFolderScanner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="HemoScan microscope watch folder: imports smears with a JSON sidecar.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be imported without creating a single case.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Scan the folder once and exit. Use this from a scheduler.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        scanner = WatchFolderScanner(dry_run=args.dry_run)
    except WatchFolderMisconfigured as error:
        # Configuration, not a crash: say what is wrong and stop cleanly.
        print(f"Watch-folder не настроен: {error}", file=sys.stderr)
        return 2

    if args.once:
        try:
            result = scanner.scan_once()
        except WatchFolderMisconfigured as error:
            print(f"Watch-folder не настроен: {error}", file=sys.stderr)
            return 2
        for finding in result.findings:
            print(f"{finding.outcome:>13}  {finding.path.name}  {finding.message}")
        print(result.summary() if result.findings else "Новых файлов нет.")
        # A pass that found unreadable files exits non-zero so a scheduler can
        # notice; nothing was imported from them.
        return 1 if result.count("error") else 0

    for received in (signal.SIGINT, signal.SIGTERM):
        signal.signal(received, lambda *_: scanner.request_stop())

    scanner.run_forever()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
