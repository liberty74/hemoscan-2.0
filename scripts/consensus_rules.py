"""Version of the Consensus Engine rules: check it, or record a new one.

    python scripts/consensus_rules.py                    # does the code match the recorded version?
    python scripts/consensus_rules.py --record "why"     # after raising CONSENSUS_RULES_VERSION

The rules are src/hemoscan/twin_brain.py. Every case bundle records the rules
version and the module's SHA-256 (consensus_summary.consensus_configuration),
so a status is traceable to the rules that produced it. --record first runs
every scenario in configs/consensus_scenarios.json and refuses if any gets the
wrong status, then appends the version, fingerprint, date and reason to
configs/consensus_rules.json. A version number is never reused for other code.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hemoscan.consensus_scenarios import load_scenarios, run_scenario, write_blank_image  # noqa: E402
from hemoscan.twin_brain import CONSENSUS_RULES_VERSION, consensus_rules_sha256  # noqa: E402

LOCK = ROOT / "configs" / "consensus_rules.json"


def load() -> dict:
    if LOCK.exists():
        return json.loads(LOCK.read_text(encoding="utf-8"))
    return {"rules_module": "src/hemoscan/twin_brain.py", "history": []}


def failing_scenarios() -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp) / "smear.png"
        image_sha = write_blank_image(image)
        bad = []
        for scenario in load_scenarios():
            _, problems = run_scenario(scenario, image, image_sha)
            if problems:
                bad.append(f"{scenario['id']}: {problems}")
        return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--record", metavar="CHANGE", help="record the current version with this description")
    args = ap.parse_args(argv)
    lock = load()
    current = {"version": CONSENSUS_RULES_VERSION, "source_sha256": consensus_rules_sha256()}
    latest = lock["history"][-1] if lock["history"] else None
    if not args.record:
        if latest and latest["version"] == current["version"] and latest["source_sha256"] == current["source_sha256"]:
            print(f"rules {current['version']} match the record")
            return 0
        print(f"rules changed: code {current}, recorded {latest and {k: latest[k] for k in ('version', 'source_sha256')}}")
        return 1
    if any(h["version"] == current["version"] for h in lock["history"]):
        raise SystemExit(f"version {current['version']} is already recorded; raise CONSENSUS_RULES_VERSION first")
    bad = failing_scenarios()
    if bad:
        raise SystemExit("scenarios with the wrong status, not recorded:\n" + "\n".join(bad))
    lock["history"].append({**current, "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "scenarios_passed": len(load_scenarios()), "change": args.record})
    LOCK.write_text(json.dumps(lock, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"recorded rules {current['version']} ({current['source_sha256'][:12]}…)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
