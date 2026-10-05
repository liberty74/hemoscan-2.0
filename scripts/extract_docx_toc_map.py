from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pdfplumber


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00ad", "")).strip().casefold()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    headings = []
    for line in args.source.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^(#{1,2})\s+(.+?)\s*$", line)
        if match:
            headings.append(match.group(2).strip())

    with pdfplumber.open(args.pdf) as pdf:
        pages = []
        for page in pdf.pages:
            text = page.extract_text() or ""
            lines = [normalize(line) for line in text.splitlines()]
            pages.append((lines, normalize(text)))

    mapping: dict[str, int] = {}
    missing: list[str] = []
    for heading in headings:
        needle = normalize(heading)
        found = None
        for page_number, (lines, page_text) in enumerate(pages[2:], 3):
            if needle in lines:
                found = page_number
                break
        if found is None:
            for page_number, (_, page_text) in enumerate(pages[2:], 3):
                if needle in page_text:
                    found = page_number
                    break
        if found is None:
            missing.append(heading)
        else:
            mapping[heading] = found

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"found": len(mapping), "missing": missing, "output": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
