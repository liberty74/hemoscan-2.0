"""Run every Consensus Engine scenario and write a readable report.

    python scripts/run_consensus_scenarios.py
    python scripts/run_consensus_scenarios.py --out reports/consensus

Exit code 1 if any scenario gives a status other than the agreed one, so a
rule change that breaks a known case cannot go unnoticed. The report records
the SHA-256 of the rule files it was run against.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.consensus_scenarios import load_scenarios, run_scenario, write_blank_image  # noqa: E402

RULE_FILES = ("src/hemoscan/twin_brain.py", "src/hemoscan/inference_contracts.py", "configs/consensus_scenarios.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "reports" / "consensus")
    args = parser.parse_args(argv)

    scenarios = load_scenarios()
    rows, failures = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp) / "smear.png"
        sha = write_blank_image(image)
        for scenario in scenarios:
            result, problems = run_scenario(scenario, image, sha)
            actual = "отказ" if result is None else result["fusion"]["status"]
            expected = "отказ" if scenario["expect"].get("error") else scenario["expect"]["status"]
            failures += bool(problems)
            rows.append((scenario, expected, actual, problems))

    lines = [
        "# Сценарии Consensus Engine",
        "",
        f"Запуск: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Сценариев: {len(rows)}, "
        f"совпало: {len(rows) - failures}, расхождений: {failures}.",
        "",
        "Правила, на которых проверено (SHA-256):",
        "",
    ]
    for rel in RULE_FILES:
        digest = hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest()
        lines.append(f"- `{rel}` `{digest[:16]}`")
    by_status = Counter(expected for _, expected, _, _ in rows)
    lines += ["", "Ожидаемые статусы: " + ", ".join(f"{k} — {v}" for k, v in sorted(by_status.items())), ""]
    lines += ["| ID | Сценарий | Ожидается | Движок | Итог |", "|---|---|---|---|---|"]
    for scenario, expected, actual, problems in rows:
        verdict = "ok" if not problems else "**" + "; ".join(problems) + "**"
        lines.append(f"| {scenario['id']} | {scenario['title']} | {expected} | {actual} | {verdict} |")
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "scenarios.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for scenario, expected, actual, problems in rows:
        if problems:
            print(f"FAIL {scenario['id']}: {'; '.join(problems)}")
    print(f"{len(rows) - failures}/{len(rows)} сценариев совпали. Отчёт: {report}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
