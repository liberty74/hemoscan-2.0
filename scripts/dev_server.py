"""Run the API or the worker on this computer with the project on the import path.

    python scripts/dev_server.py api [--port 8000] [--council-model gemma4:31b-cloud]
    python scripts/dev_server.py worker [--council-model gemma4:31b-cloud]

Settings come from .env as usual. --council-model replaces the council models of
all three tiers for this process only (environment variables win over
.env), e.g. when a model named in .env needs a paid plan. Nothing is written.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["api", "worker"])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--council-model", default="")
    args = ap.parse_args()

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    if args.council_model:
        for tier in ("LIGHT", "SPECIALIST", "CRITICAL"):
            os.environ[f"HEMOSCAN_COUNCIL_{tier}_MODEL"] = args.council_model

    if args.role == "api":
        import uvicorn

        uvicorn.run("hemoscan_backend.api.main:app", host="127.0.0.1", port=args.port)
        return 0
    from hemoscan_backend.worker.__main__ import main as worker_main

    return int(worker_main(["--log-level", "INFO"]) or 0)


if __name__ == "__main__":
    sys.exit(main())
