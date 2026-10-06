"""Russian phrases of the evidence report (services/exporting.py).

    python scripts/extract_report_ru.py           -> src/hemoscan_backend/i18n/report_ru.json
    python scripts/extract_report_ru.py --check   -> exit 1 if a phrase has no Kazakh entry

String constants and the literal pieces of f-strings, split at {expressions}
and at HTML tags, exactly as they end up as text between tags in the report.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "hemoscan_backend" / "services" / "exporting.py"
I18N = ROOT / "src" / "hemoscan_backend" / "i18n"
CYRILLIC = re.compile(r"[А-Яа-яЁё]")


def phrases() -> list[str]:
    found: set[str] = set()

    def add(text: str) -> None:
        for piece in re.split(r"<[^>]*>", text):
            piece = re.sub(r"\s+", " ", piece).strip()
            if CYRILLIC.search(piece):
                found.add(piece)

    for node in ast.walk(ast.parse(SOURCE.read_text(encoding="utf-8"))):
        if isinstance(node, ast.JoinedStr):
            for value in node.values:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    add(value.value)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            add(node.value)
    return sorted(found)


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    items = phrases()
    if "--check" in argv:
        kk = json.loads((I18N / "kk_report.json").read_text(encoding="utf-8"))
        missing = [p for p in items if p not in kk]
        print(f"Report, Kazakh: {len(items) - len(missing)}/{len(items)} phrases translated.")
        for p in missing:
            print("  " + p)
        return 1 if missing else 0
    I18N.mkdir(parents=True, exist_ok=True)
    (I18N / "report_ru.json").write_text(json.dumps(items, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(items)} phrases -> {I18N / 'report_ru.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
