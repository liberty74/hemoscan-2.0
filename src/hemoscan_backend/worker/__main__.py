"""Worker entry point.

    python -m hemoscan_backend.worker

Runs natively on the Windows host so PyTorch keeps direct access to `cuda:0`.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys

from .runner import AnalysisWorker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="HemoScan Twin Brain inference worker (concurrency: 1)."
    )
    parser.add_argument("--worker-id", default=None)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process at most one queued analysis, then exit. Useful for smoke tests.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    worker = AnalysisWorker(worker_id=args.worker_id)

    def handle_signal(signum, _frame) -> None:
        # Never abandon a case mid-inference: finish it, then exit.
        logging.getLogger(__name__).info(
            "Signal %s received; finishing the current analysis before exit.", signum
        )
        worker.request_stop()

    signal.signal(signal.SIGINT, handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_signal)

    if args.once:
        analysis_id = worker.next_queued_analysis()
        if analysis_id is None:
            print("No queued analysis.")
            return 0
        worker.process(analysis_id)
        return 0

    worker.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
