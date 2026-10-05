from __future__ import annotations

import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

import pdfplumber
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.shared import Cm


def normalize(text: str) -> str:
    text = text.replace("ё", "е").replace("Ё", "Е")
    text = re.sub(r"[^0-9A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүІі]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def heading_pages(pdf_path: Path, headings: list[str]) -> dict[str, int]:
    with pdfplumber.open(pdf_path) as pdf:
        raw_pages = [(page.extract_text() or "") for page in pdf.pages]
        page_texts = [normalize(text) for text in raw_pages]
        page_lines = [
            [normalize(line) for line in text.splitlines() if normalize(line)]
            for text in raw_pages
        ]

    toc_start = next(
        (i for i, lines in enumerate(page_lines) if normalize("ОГЛАВЛЕНИЕ") in lines),
        None,
    )
    intro_start = next(
        (i for i, lines in enumerate(page_lines) if normalize("ВВЕДЕНИЕ") in lines),
        None,
    )
    excluded_pages = set()
    if toc_start is not None and intro_start is not None and toc_start < intro_start:
        excluded_pages.update(range(toc_start, intro_start))

    result: dict[str, int] = {}
    for heading in headings:
        needle = normalize(heading)
        for page_number, lines in enumerate(page_lines, start=1):
            if page_number - 1 in excluded_pages:
                continue
            if needle and needle in lines:
                result[heading] = page_number
                break
        if heading in result:
            continue
        for page_number, page_text in enumerate(page_texts, start=1):
            if page_number - 1 in excluded_pages:
                continue
            if needle and needle in page_text:
                result[heading] = page_number
                break
        if heading not in result:
            shortened = " ".join(needle.split()[:7])
            for page_number, page_text in enumerate(page_texts, start=1):
                if page_number - 1 in excluded_pages:
                    continue
                if shortened and shortened in page_text:
                    result[heading] = page_number
                    break
        if heading not in result:
            best_score = 0.0
            best_page = None
            for page_number, lines in enumerate(page_lines, start=1):
                if page_number - 1 in excluded_pages:
                    continue
                for line in lines:
                    score = SequenceMatcher(None, needle, line).ratio()
                    if score > best_score:
                        best_score = score
                        best_page = page_number
            if best_page is not None and best_score >= 0.72:
                result[heading] = best_page
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("pdf")
    parser.add_argument("output")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    pdf_path = Path(args.pdf).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = Document(input_path)
    paragraphs = list(doc.paragraphs)
    toc_start = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "ОГЛАВЛЕНИЕ")
    toc_end = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "ВВЕДЕНИЕ")
    toc_paragraphs = paragraphs[toc_start + 1 : toc_end]
    headings = [re.sub(r"\t\d+\s*$", "", p.text).strip() for p in toc_paragraphs]
    pages = heading_pages(pdf_path, headings)

    missing = []
    for paragraph, heading in zip(toc_paragraphs, headings):
        page = pages.get(heading)
        if page is None:
            missing.append(heading)
            continue
        paragraph.text = f"{heading}\t{page}"
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.left_indent = Cm(0)
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.line_spacing = 1.25
        paragraph.paragraph_format.space_before = 0
        paragraph.paragraph_format.space_after = 0
        paragraph.paragraph_format.tab_stops.clear_all()
        paragraph.paragraph_format.tab_stops.add_tab_stop(
            Cm(15.9), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
        )
        for run in paragraph.runs:
            run.font.name = "Times New Roman"
            run.font.size = __import__("docx.shared", fromlist=["Pt"]).Pt(14)

    if missing:
        raise SystemExit("Could not locate headings in PDF: " + " | ".join(missing))

    doc.save(output_path)
    print(output_path)


if __name__ == "__main__":
    main()
