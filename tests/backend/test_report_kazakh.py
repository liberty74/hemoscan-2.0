"""Kazakh evidence report (plan §12): same sealed evidence, translated words."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import UserRole  # noqa: E402
from hemoscan_backend.services import report_i18n  # noqa: E402


def test_kazakh_report_keeps_ids_and_numbers(client, auth_headers, completed_case):
    completed_case()
    headers = auth_headers(UserRole.HEMATOLOGIST)
    ru = client.get("/api/cases/CASE-2026-000001/export/report.html", headers=headers)
    kk = client.get("/api/cases/CASE-2026-000001/export/report.html?lang=kk", headers=headers)
    assert ru.status_code == kk.status_code == 200
    assert '<html lang="kk">' in kk.text and '<html lang="ru">' in ru.text
    assert "дәлелді есеп" in kk.text and "доказательный отчёт" not in kk.text
    assert "CASE-2026-000001" in kk.text                        # identifiers untouched
    assert "Research / Clinical Decision Support Use Only" in kk.text
    assert kk.headers["x-hemoscan-bundle-sha256"] == ru.headers["x-hemoscan-bundle-sha256"]
    assert "_kk.html" in kk.headers["content-disposition"]
    assert client.get("/api/cases/CASE-2026-000001/export/report.html?lang=en", headers=headers).status_code == 422


def test_phrase_rules():
    t = report_i18n.translate_text
    assert t("Вердикт") == "Вердикт"
    assert t("Класс лейкоцита") == "Лейкоцит класы"
    assert t("  Мазок ") == "  Жағынды "                     # whitespace kept
    assert t("12 клеток; ещё") == "12 жасуша; тағы"             # pieces around a number
    assert t("непонятная фраза") == "непонятная фраза"         # unknown stays Russian


def test_html_escaping_survives():
    doc = '<html lang="ru"><p>Мазок</p><img alt="Мазок" src="x"><p>a &lt; b</p><td>Шум (Immerkær σ)</td></html>'
    out = report_i18n.translate_html(doc)
    assert '<p>Жағынды</p>' in out and 'alt="Жағынды"' in out
    assert "a &lt; b" in out and "Шу (Immerkær σ)" in out


def test_every_report_phrase_has_kazakh():
    spec = importlib.util.spec_from_file_location("extract_report_ru", ROOT / "scripts" / "extract_report_ru.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--check"]) == 0
