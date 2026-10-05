from __future__ import annotations

import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

import pdfplumber
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


def normalize(text: str) -> str:
    text = text.replace("ё", "е").replace("Ё", "Е")
    text = re.sub(r"[^0-9A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүІі]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def locate_pages(pdf_path: Path, headings: list[str]) -> dict[str, int]:
    with pdfplumber.open(pdf_path) as pdf:
        raw = [(p.extract_text() or "") for p in pdf.pages]
    texts = [normalize(t) for t in raw]
    lines = [[normalize(x) for x in t.splitlines() if normalize(x)] for t in raw]
    toc_start = next((i for i, ls in enumerate(lines) if normalize("ОГЛАВЛЕНИЕ") in ls), None)
    ann_start = next(
        (i for i, ls in enumerate(lines) if normalize("АННОТАЦИЯ НА КАЗАХСКОМ ЯЗЫКЕ") in ls),
        None,
    )
    excluded = set()
    if toc_start is not None and ann_start is not None and toc_start < ann_start:
        excluded.update(range(toc_start, ann_start))

    result = {}
    for heading in headings:
        needle = normalize(heading)
        for i, ls in enumerate(lines):
            if i in excluded:
                continue
            if needle in ls:
                result[heading] = i + 1
                break
        if heading in result:
            continue
        for i, text in enumerate(texts):
            if i not in excluded and needle in text:
                result[heading] = i + 1
                break
        if heading in result:
            continue
        best = (0.0, None)
        for i, ls in enumerate(lines):
            if i in excluded:
                continue
            for line in ls:
                score = SequenceMatcher(None, needle, line).ratio()
                if score > best[0]:
                    best = (score, i + 1)
        if best[0] >= 0.72:
            result[heading] = best[1]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("pdf")
    parser.add_argument("output")
    args = parser.parse_args()
    doc = Document(Path(args.input).resolve())
    paragraphs = list(doc.paragraphs)
    start = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "ОГЛАВЛЕНИЕ")
    end = next(
        i for i, p in enumerate(paragraphs[start + 1 :], start + 1)
        if p.text.strip() == "АННОТАЦИЯ НА КАЗАХСКОМ ЯЗЫКЕ"
    )
    toc = paragraphs[start + 1 : end]
    headings = [re.sub(r"\t\d+\s*$", "", p.text).strip() for p in toc if p.text.strip()]
    pages = locate_pages(Path(args.pdf).resolve(), headings)
    missing = [h for h in headings if h not in pages]
    if missing:
        raise SystemExit("Could not locate headings: " + " | ".join(missing))

    for paragraph, heading in zip([p for p in toc if p.text.strip()], headings):
        paragraph.text = f"{heading}\t{pages[heading]}"
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.left_indent = Cm(0)
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.line_spacing = 1.5
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.tab_stops.clear_all()
        paragraph.paragraph_format.tab_stops.add_tab_stop(
            Cm(15.9), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
        )
        for run in paragraph.runs:
            run.font.name = "Times New Roman"
            run.font.size = Pt(14)
            rpr = run._element.get_or_add_rPr()
            rfonts = rpr.get_or_add_rFonts()
            for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
                rfonts.set(qn(f"w:{attr}"), "Times New Roman")

    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(out)


if __name__ == "__main__":
    main()
