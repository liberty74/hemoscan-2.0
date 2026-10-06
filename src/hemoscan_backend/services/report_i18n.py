"""Kazakh evidence report (plan §12).

The report is built in Russian by services/exporting.py. For Kazakh, the
finished HTML is translated phrase by phrase from i18n/kk_report.json — text
between tags and the alt/title attributes — with the same matching rules as
the web app (frontend/src/i18n/translate.ts): exact phrase, then the pieces
around numbers and identifiers, then sentence by sentence. A phrase without
an entry stays in Russian. Numbers, hashes, case IDs, images and the bundle
itself are untouched: the report still describes exactly the same sealed
evidence. scripts/extract_report_ru.py --check keeps the dictionary complete.
"""

from __future__ import annotations

import html
import json
import re
from functools import lru_cache
from pathlib import Path

DICTIONARY = Path(__file__).resolve().parents[1] / "i18n" / "kk_report.json"
CYRILLIC = re.compile(r"[А-Яа-яЁё]")
TOKEN = re.compile(r"([A-Za-z0-9][\w.:,%/+#()-]*)")
SENTENCE = re.compile(r"(?<=[.!?…])\s+")


@lru_cache(maxsize=1)
def _dictionary() -> dict[str, str]:
    return json.loads(DICTIONARY.read_text(encoding="utf-8"))


def _lookup(key: str) -> str | None:
    words = _dictionary()
    if key in words:
        return words[key]
    pieces = TOKEN.split(key)
    if len(pieces) > 1:
        out, changed = [], False
        for piece in pieces:
            if not CYRILLIC.search(piece):
                out.append(piece)
                continue
            inner = piece.strip()
            if inner not in words:
                return None
            out.append(piece.replace(inner, words[inner]))
            changed = True
        if changed:
            return "".join(out)
    return None


def translate_text(raw: str) -> str:
    """Kazakh for one text, keeping surrounding whitespace; the input if unknown."""

    if not CYRILLIC.search(raw):
        return raw
    key = re.sub(r"\s+", " ", raw).strip()
    lead = raw[: len(raw) - len(raw.lstrip())]
    trail = raw[len(raw.rstrip()):]
    whole = _lookup(key)
    if whole is None:
        parts = SENTENCE.split(key)
        if len(parts) > 1:
            translated = [(_lookup(p) if CYRILLIC.search(p) else p) for p in parts]
            if all(t is not None for t in translated):
                whole = " ".join(translated)
    return raw if whole is None else lead + whole + trail


def translate_html(document: str) -> str:
    def text(match: re.Match) -> str:
        raw = html.unescape(match.group(1))
        out = translate_text(raw)
        return match.group(0) if out == raw else ">" + html.escape(out, quote=False) + "<"

    def attribute(match: re.Match) -> str:
        raw = html.unescape(match.group(2))
        out = translate_text(raw)
        return match.group(0) if out == raw else f'{match.group(1)}="{html.escape(out, quote=True)}"'

    document = re.sub(r">([^<]+)<", text, document)
    document = re.sub(r'\b(alt|title)="([^"]*)"', attribute, document)
    return document.replace('<html lang="ru">', '<html lang="kk">', 1)
