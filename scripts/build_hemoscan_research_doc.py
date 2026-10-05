from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DEFAULT = ROOT / "tmp" / "doc_rebuild_20260916" / "hemoscan_research_source.md"
TEMPLATE_DEFAULT = Path(r"C:\Users\arman\Downloads\Кузаиров Арман Миска добра (1).docx")
LOGO_DEFAULT = ROOT / "tmp" / "doc_rebuild_20260916" / "sample_media" / "word" / "media" / "image1.png"
GENERATED_DIR = ROOT / "tmp" / "doc_rebuild_20260916" / "generated"
OUTPUT_DEFAULT = (
    ROOT
    / "output"
    / "research"
    / "daryn-2026"
    / "HEMOSCAN_DARYN_2026_package"
    / "HemoScan_Edge_Научная_работа_Кузаиров_Арман_2026.docx"
)

NAVY = "#18344A"
TEAL = "#007C83"
CYAN = "#3AA6B9"
PALE = "#EAF3F5"
PALE_BLUE = "#EEF4F8"
GRAY = "#66727D"
LIGHT_GRAY = "#E7EBEE"
RED = "#B43B3B"
GOLD = "#C4912E"
BLACK = "#111111"
WHITE = "#FFFFFF"


def hex_rgb(value: str) -> RGBColor:
    value = value.lstrip("#")
    return RGBColor(int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill.lstrip("#"))


def set_cell_border(cell, **kwargs) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_borders = tc_pr.first_child_found_in("w:tcBorders")
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if edge not in kwargs:
            continue
        edge_data = kwargs.get(edge)
        tag = "w:{}".format(edge)
        element = tc_borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            tc_borders.append(element)
        for key in ["sz", "val", "color", "space"]:
            if key in edge_data:
                element.set(qn("w:{}".format(key)), str(edge_data[key]))


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def set_run_font(run, name: str = "Times New Roman", size: float | None = None) -> None:
    run.font.name = name
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        r_fonts.set(qn(f"w:{key}"), name)
    if size is not None:
        run.font.size = Pt(size)


def style_font(style, name: str, size: float, bold: bool = False, italic: bool = False) -> None:
    style.font.name = name
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    r_pr = style.element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        r_fonts.set(qn(f"w:{key}"), name)


def keep_with_next(paragraph, value: bool = True) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    element = p_pr.find(qn("w:keepNext"))
    if value and element is None:
        p_pr.append(OxmlElement("w:keepNext"))
    elif not value and element is not None:
        p_pr.remove(element)


def keep_together(paragraph, value: bool = True) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    element = p_pr.find(qn("w:keepLines"))
    if value and element is None:
        p_pr.append(OxmlElement("w:keepLines"))
    elif not value and element is not None:
        p_pr.remove(element)


def set_widow_control(paragraph, value: bool = True) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    element = p_pr.find(qn("w:widowControl"))
    if value and element is None:
        p_pr.append(OxmlElement("w:widowControl"))
    elif not value and element is not None:
        p_pr.remove(element)


def set_repeat_footer_page_number(footer) -> None:
    paragraph = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)
    set_run_font(run, size=10)


def set_page_number_start(section, start: int = 1) -> None:
    sect_pr = section._sectPr
    pg_num_type = sect_pr.find(qn("w:pgNumType"))
    if pg_num_type is None:
        pg_num_type = OxmlElement("w:pgNumType")
        sect_pr.append(pg_num_type)
    pg_num_type.set(qn("w:start"), str(start))


def clear_document_body(doc: Document) -> None:
    body = doc._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)
    for section in doc.sections:
        for header in [section.header, section.first_page_header, section.even_page_header]:
            for p in header.paragraphs:
                p.clear()
        for footer in [section.footer, section.first_page_footer, section.even_page_footer]:
            for p in footer.paragraphs:
                p.clear()


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3)
    section.right_margin = Cm(1.5)
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)
    section.different_first_page_header_footer = True
    set_page_number_start(section, 1)
    set_repeat_footer_page_number(section.footer)
    section.first_page_footer.paragraphs[0].clear()

    normal = doc.styles["Normal"]
    style_font(normal, "Times New Roman", 12)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.first_line_indent = Cm(1.25)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.space_before = Pt(0)

    h1 = doc.styles["Heading 1"]
    style_font(h1, "Times New Roman", 15, bold=True)
    h1.font.color.rgb = hex_rgb(BLACK)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.first_line_indent = Cm(0)
    h1.paragraph_format.space_before = Pt(0)
    h1.paragraph_format.space_after = Pt(10)
    h1.paragraph_format.keep_with_next = True
    h1.paragraph_format.keep_together = True

    h2 = doc.styles["Heading 2"]
    style_font(h2, "Times New Roman", 13, bold=True)
    h2.font.color.rgb = hex_rgb(BLACK)
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.first_line_indent = Cm(0)
    h2.paragraph_format.space_before = Pt(10)
    h2.paragraph_format.space_after = Pt(5)
    h2.paragraph_format.keep_with_next = True
    h2.paragraph_format.keep_together = True

    h3 = doc.styles["Heading 3"]
    style_font(h3, "Times New Roman", 12, bold=True, italic=True)
    h3.font.color.rgb = hex_rgb(BLACK)
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3.paragraph_format.first_line_indent = Cm(0)
    h3.paragraph_format.space_before = Pt(7)
    h3.paragraph_format.space_after = Pt(4)
    h3.paragraph_format.keep_with_next = True
    h3.paragraph_format.keep_together = True


def add_title_page(doc: Document, logo_path: Path) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(6)
    if logo_path.exists():
        p.add_run().add_picture(str(logo_path), width=Inches(0.95))

    for text in [
        "Автономная организация образования",
        "«Назарбаев Интеллектуальные школы»",
        "Филиал «Назарбаев Интеллектуальная школа",
        "физико-математического направления» города Кокшетау",
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(text)
        set_run_font(run, size=12)
        run.bold = "Назарбаев" in text or "Филиал" in text

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(22)
    p.paragraph_format.space_after = Pt(5)
    run = p.add_run("Кузаиров Арман Толегенулы, 11 класс")
    set_run_font(run, size=13)
    run.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(24)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("HEMOSCAN EDGE")
    set_run_font(run, size=22)
    run.bold = True
    run.font.color.rgb = hex_rgb(NAVY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(18)
    run = p.add_run(
        "ИНТЕЛЛЕКТУАЛЬНАЯ СИСТЕМА АНАЛИЗА ИЗОБРАЖЕНИЙ МАЗКОВ КРОВИ\n"
        "С РОБОТИЗИРОВАННОЙ МИКРОСКОПИЕЙ И КОНТРОЛЕМ НАДЁЖНОСТИ"
    )
    set_run_font(run, size=15)
    run.bold = True

    for label, value in [
        ("Направление:", "I — естественно-математические науки"),
        ("Секция:", "Информационные системы и технологии. Вычислительная нейронаука"),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(2)
        r1 = p.add_run(f"{label} ")
        set_run_font(r1, size=12)
        r1.bold = True
        r2 = p.add_run(value)
        set_run_font(r2, size=12)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(24)

    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.RIGHT
    table.autofit = False
    table.columns[0].width = Cm(7.0)
    table.columns[1].width = Cm(7.0)
    for cell in table.rows[0].cells:
        set_cell_border(
            cell,
            top={"val": "nil"},
            bottom={"val": "nil"},
            left={"val": "nil"},
            right={"val": "nil"},
        )
    table.cell(0, 0).text = ""
    cell = table.cell(0, 1)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
    p = cell.paragraphs[0]
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("Руководитель:\n")
    set_run_font(r, size=12)
    r.bold = True
    r = p.add_run("Бегежаева Галия Исмагуловна\nучитель информатики")
    set_run_font(r, size=12)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(54)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("Кокшетау, 2026")
    set_run_font(r, size=12)

    doc.add_page_break()


def extract_headings(lines: list[str]) -> list[tuple[int, str]]:
    result: list[tuple[int, str]] = []
    for line in lines:
        match = re.match(r"^(#{1,2})\s+(.+?)\s*$", line)
        if match:
            level = len(match.group(1))
            result.append((level, match.group(2).strip()))
    return result


def set_toc_tab(paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    tabs = p_pr.find(qn("w:tabs"))
    if tabs is None:
        tabs = OxmlElement("w:tabs")
        p_pr.append(tabs)
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "right")
    tab.set(qn("w:leader"), "dot")
    tab.set(qn("w:pos"), "9100")
    tabs.append(tab)


def add_contents(doc: Document, headings: list[tuple[int, str]], toc_map: dict[str, int]) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run("ОГЛАВЛЕНИЕ")
    set_run_font(r, size=15)
    r.bold = True

    for level, text in headings:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(0.75 if level == 2 else 0)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.0
        set_toc_tab(p)
        r = p.add_run(text)
        set_run_font(r, size=10.5)
        if level == 1:
            r.bold = True
        page = toc_map.get(text, "—")
        r = p.add_run(f"\t{page}")
        set_run_font(r, size=10.5)
    doc.add_page_break()


def add_rich_text(paragraph, text: str, size: float = 12, bold: bool = False, italic: bool = False) -> None:
    # Supports lightweight **bold** markers while leaving URLs and citations intact.
    chunks = re.split(r"(\*\*.*?\*\*)", text)
    for chunk in chunks:
        if not chunk:
            continue
        is_bold = chunk.startswith("**") and chunk.endswith("**")
        clean = chunk[2:-2] if is_bold else chunk
        run = paragraph.add_run(clean)
        set_run_font(run, size=size)
        run.bold = bold or is_bold
        run.italic = italic


def add_body_paragraph(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(1.25)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(3)
    set_widow_control(p)
    add_rich_text(p, text)


def add_list_paragraph(doc: Document, text: str, numbered: bool) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(-0.55)
    p.paragraph_format.left_indent = Cm(1.15)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.0
    set_widow_control(p)
    add_rich_text(p, text)


def add_caption(doc: Document, text: str, above: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(4 if not above else 2)
    p.paragraph_format.space_after = Pt(5 if not above else 3)
    p.paragraph_format.keep_together = True
    if above:
        p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size=10)
    r.italic = True


def resolve_asset(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    return path


def fit_width(path: Path, requested_inches: float, max_height_inches: float = 7.2) -> float:
    try:
        with Image.open(path) as img:
            width, height = img.size
        resulting_height = requested_inches * height / width
        if resulting_height > max_height_inches:
            return max_height_inches * width / height
    except Exception:
        pass
    return requested_inches


def add_figure(doc: Document, path_text: str, caption: str, width_inches: float) -> None:
    path = resolve_asset(path_text)
    if not path.exists():
        add_body_paragraph(doc, f"[Изображение не найдено: {path_text}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    actual_width = fit_width(path, width_inches)
    p.add_run().add_picture(str(path), width=Inches(actual_width))
    add_caption(doc, caption)


def add_figure_pair(doc: Document, values: list[str]) -> None:
    path1, caption1, path2, caption2 = values
    paths = [resolve_asset(path1), resolve_asset(path2)]
    table = doc.add_table(rows=2, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for row in table.rows:
        prevent_row_split(row)
        for cell in row.cells:
            set_cell_border(
                cell,
                top={"val": "nil"},
                bottom={"val": "nil"},
                left={"val": "nil"},
                right={"val": "nil"},
            )
    for idx, path in enumerate(paths):
        cell = table.cell(0, idx)
        cell.width = Cm(7.6)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        if path.exists():
            width = fit_width(path, 3.0, max_height_inches=3.65)
            p.add_run().add_picture(str(path), width=Inches(width))
        else:
            add_rich_text(p, f"[Не найдено: {path.name}]", size=9)
    for idx, caption in enumerate([caption1, caption2]):
        cell = table.cell(1, idx)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(caption)
        set_run_font(r, size=9)
        r.italic = True


def add_markdown_table(doc: Document, rows: list[list[str]], caption: str | None) -> None:
    if caption:
        add_caption(doc, caption, above=True)
    if len(rows) < 2:
        return
    # Remove markdown alignment row.
    data_rows = [rows[0]] + rows[2:]
    cols = max(len(r) for r in data_rows)
    table = doc.add_table(rows=len(data_rows), cols=cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    table.rows[0].height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
    set_repeat_table_header(table.rows[0])
    for r_idx, row_values in enumerate(data_rows):
        row = table.rows[r_idx]
        prevent_row_split(row)
        for c_idx in range(cols):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            value = row_values[c_idx].strip() if c_idx < len(row_values) else ""
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if r_idx == 0 else WD_ALIGN_PARAGRAPH.LEFT
            add_rich_text(p, value, size=9.2, bold=(r_idx == 0))
            if r_idx == 0:
                set_cell_shading(cell, NAVY)
                for run in p.runs:
                    run.font.color.rgb = hex_rgb(WHITE)
            elif r_idx % 2 == 0:
                set_cell_shading(cell, PALE_BLUE)
            set_cell_border(
                cell,
                top={"val": "single", "sz": "4", "color": "D9E0E4"},
                bottom={"val": "single", "sz": "4", "color": "D9E0E4"},
                left={"val": "single", "sz": "4", "color": "D9E0E4"},
                right={"val": "single", "sz": "4", "color": "D9E0E4"},
            )
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.first_line_indent = Cm(0)


def parse_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def render_source(doc: Document, lines: list[str]) -> None:
    idx = 0
    paragraph_buffer: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_buffer
        if paragraph_buffer:
            text = " ".join(part.strip() for part in paragraph_buffer if part.strip())
            if text:
                add_body_paragraph(doc, text)
            paragraph_buffer = []

    while idx < len(lines):
        raw = lines[idx].rstrip()
        line = raw.strip()

        if not line:
            flush_paragraph()
            idx += 1
            continue

        if line == "[[PAGEBREAK]]":
            flush_paragraph()
            doc.add_page_break()
            idx += 1
            continue

        if line.startswith("[[FIGURE|") and line.endswith("]]"):
            flush_paragraph()
            values = line[9:-2].split("|")
            if len(values) == 3:
                add_figure(doc, values[0], values[1], float(values[2]))
            idx += 1
            continue

        if line.startswith("[[FIGPAIR|") and line.endswith("]]"):
            flush_paragraph()
            values = line[10:-2].split("|")
            if len(values) == 4:
                add_figure_pair(doc, values)
            idx += 1
            continue

        heading = re.match(r"^(#{1,3})\s+(.+)$", line)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            p = doc.add_paragraph(style=f"Heading {level}")
            p.paragraph_format.first_line_indent = Cm(0)
            add_rich_text(p, heading.group(2), size={1: 15, 2: 13, 3: 12}[level], bold=True)
            idx += 1
            continue

        if line.startswith("|"):
            flush_paragraph()
            table_lines = []
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                table_lines.append(parse_table_row(lines[idx].strip()))
                idx += 1
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
            caption = None
            if idx < len(lines) and lines[idx].strip().startswith("Таблица"):
                caption = lines[idx].strip()
                idx += 1
            add_markdown_table(doc, table_lines, caption)
            continue

        if re.match(r"^\d+\.\s+", line):
            flush_paragraph()
            add_list_paragraph(doc, line, numbered=True)
            idx += 1
            continue

        if line.startswith("- "):
            flush_paragraph()
            add_list_paragraph(doc, "• " + line[2:], numbered=False)
            idx += 1
            continue

        paragraph_buffer.append(line)
        idx += 1

    flush_paragraph()


FONT_REGULAR = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")


def pil_font(size: int, bold: bool = False):
    path = FONT_BOLD if bold else FONT_REGULAR
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def pil_centered_text(draw, rect, text: str, font, fill=BLACK, spacing=7) -> None:
    x1, y1, x2, y2 = rect
    lines = []
    for source_line in text.split("\n"):
        max_chars = max(8, int((x2 - x1) / max(font.size * 0.56, 1)))
        lines.extend(textwrap.wrap(source_line, width=max_chars) or [""])
    widths = []
    heights = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        widths.append(bbox[2] - bbox[0])
        heights.append(bbox[3] - bbox[1])
    total_h = sum(heights) + spacing * max(0, len(lines) - 1)
    y = y1 + ((y2 - y1) - total_h) / 2
    for line, w, h in zip(lines, widths, heights):
        draw.text((x1 + ((x2 - x1) - w) / 2, y), line, font=font, fill=fill)
        y += h + spacing


def pil_box(draw, rect, text: str, outline=TEAL, fill="#F8FBFC", font_size=34, radius=28, width=5) -> None:
    draw.rounded_rectangle(rect, radius=radius, fill=fill, outline=outline, width=width)
    pil_centered_text(draw, rect, text, pil_font(font_size, bold=True), fill=BLACK)


def pil_arrow(draw, start, end, color=GRAY, width=5) -> None:
    draw.line([start, end], fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    length = 22
    wing = 0.55
    points = [
        end,
        (end[0] - length * math.cos(angle - wing), end[1] - length * math.sin(angle - wing)),
        (end[0] - length * math.cos(angle + wing), end[1] - length * math.sin(angle + wing)),
    ]
    draw.polygon(points, fill=color)


def pil_label(draw, center, text: str, size=25, color=GRAY, bold=False) -> None:
    font = pil_font(size, bold=bold)
    bbox = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=5)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    draw.multiline_text((center[0] - w / 2, center[1] - h / 2), text, font=font, fill=color, align="center", spacing=5)


def create_canvas(title: str, size=(2200, 1220)):
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    pil_label(draw, (size[0] // 2, 74), title, size=50, color=NAVY, bold=True)
    draw.line([(110, 125), (size[0] - 110, 125)], fill=LIGHT_GRAY, width=4)
    return img, draw


def save_diagram(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "PNG", optimize=True)


def make_closed_loop(path: Path) -> None:
    img, draw = create_canvas("Замкнутый цикл HemoScan Edge")
    boxes = [
        ((80, 300, 390, 520), "1. Scout-карта\nи выбор ROI", TEAL),
        ((440, 300, 750, 520), "2. XYZ +\nавтофокус", TEAL),
        ((800, 300, 1110, 520), "3. Quality\nGate", GOLD),
        ((1160, 300, 1470, 520), "4. ML +\nOpenWorld", TEAL),
        ((1520, 300, 1850, 520), "5. Safety Engine\nи review", RED),
        ((1160, 740, 1470, 960), "6. Case Bundle\n+ SHA-256", NAVY),
        ((1520, 740, 1850, 960), "7. HEMO:\nобъяснение", NAVY),
    ]
    for rect, text, color in boxes:
        pil_box(draw, rect, text, outline=color, font_size=32)
    for start, end in [((390, 410), (440, 410)), ((750, 410), (800, 410)), ((1110, 410), (1160, 410)), ((1470, 410), (1520, 410))]:
        pil_arrow(draw, start, end)
    pil_arrow(draw, (1680, 520), (1320, 740), color=NAVY)
    pil_arrow(draw, (1470, 850), (1520, 850), color=NAVY)
    draw.line([(955, 520), (955, 640), (600, 640), (600, 520)], fill=RED, width=5)
    pil_arrow(draw, (600, 640), (600, 520), color=RED)
    pil_label(draw, (780, 690), "непригодный кадр → изменить Z / свет / поле", size=25, color=RED)
    pil_label(draw, (1100, 1100), "Система не только анализирует изображение, но и управляет сбором недостающих доказательств.", size=29, color=GRAY)
    save_diagram(img, path)


def make_system_architecture(path: Path) -> None:
    img, draw = create_canvas("Распределение функций между тремя уровнями")
    tiers = [
        ((70, 240, 670, 650), "ОСНОВНОЙ ПК\n\n• Docker + FastAPI\n• PostgreSQL / Redis / MinIO\n• 14 модельных ролей\n• Twin Brain / Case Bundle\n• Web UI и отчёты", NAVY),
        ((800, 240, 1400, 650), "CYBERDECK • RPi 5\n\n• Интерфейс оператора\n• Камера и local spool\n• Auto-focus\n• Лёгкий Quality Gate\n• Связь с ПК и ESP32", TEAL),
        ((1530, 240, 2130, 650), "РОБОТ • ESP32-S3\n\n• X/Y/Z STEP-DIR\n• Endstop и limits\n• LED / illumination\n• E-stop\n• Телеметрия", GOLD),
    ]
    for rect, text, color in tiers:
        pil_box(draw, rect, text, outline=color, font_size=28)
    pil_arrow(draw, (800, 380), (670, 380), color=NAVY)
    pil_label(draw, (735, 330), "кадры / статусы", size=22, color=NAVY)
    pil_arrow(draw, (1400, 430), (1530, 430), color=TEAL)
    pil_label(draw, (1465, 380), "команды", size=22, color=TEAL)
    pil_arrow(draw, (1530, 540), (1400, 540), color=GOLD)
    pil_label(draw, (1465, 590), "позиция", size=22, color=GOLD)

    pil_box(draw, (160, 810, 600, 1040), "ПОДГОТОВЛЕННЫЙ\nСЛАЙД", outline=GRAY, font_size=30)
    pil_box(draw, (880, 810, 1320, 1040), "Pi Camera 2\n20× / 40×", outline=TEAL, font_size=32)
    pil_box(draw, (1600, 810, 2040, 1040), "Domain Passport\nкоординаты + SHA-256", outline=GOLD, font_size=28)
    pil_arrow(draw, (600, 925), (880, 925))
    pil_arrow(draw, (1320, 925), (1600, 925))
    save_diagram(img, path)


def make_quality_loop(path: Path) -> None:
    img, draw = create_canvas("Auto-focus и Image Quality Gate")
    boxes = [
        ((80, 280, 440, 500), "Coarse Z-scan\nкрупный шаг", TEAL),
        ((560, 280, 920, 500), "Fine Z-scan\nвокруг максимума", TEAL),
        ((1040, 280, 1400, 500), "Focus curve\n+ кадр", TEAL),
        ((1520, 280, 1920, 500), "Quality Gate\n6 групп признаков", GOLD),
    ]
    for rect, text, color in boxes:
        pil_box(draw, rect, text, outline=color, font_size=31)
    for start, end in [((440, 390), (560, 390)), ((920, 390), (1040, 390)), ((1400, 390), (1520, 390))]:
        pil_arrow(draw, start, end)
    pil_box(draw, (350, 760, 850, 1000), "RECAPTURE\nизменить Z / LED / XY", outline=RED, fill="#FFF3F1", font_size=32)
    pil_box(draw, (1320, 760, 1820, 1000), "ACCEPT\nDomain Passport + SHA-256", outline=TEAL, fill="#EEF8F3", font_size=30)
    pil_arrow(draw, (1720, 500), (1570, 760), color=TEAL)
    pil_label(draw, (1770, 640), "качество принято", size=24, color=TEAL)
    pil_arrow(draw, (1600, 500), (850, 830), color=RED)
    pil_label(draw, (1210, 650), "причина исправима", size=24, color=RED)
    draw.line([(350, 880), (190, 880), (190, 390), (80, 390)], fill=RED, width=5)
    pil_arrow(draw, (190, 390), (80, 390), color=RED)
    pil_label(draw, (220, 730), "новая\nпопытка", size=24, color=RED)
    pil_label(draw, (1100, 1120), "Все попытки, параметры и причины отказа сохраняются как экспериментальные данные.", size=28, color=GRAY)
    save_diagram(img, path)


def make_hardware_architecture(path: Path) -> None:
    img, draw = create_canvas("Аппаратная схема HemoScan Edge")
    pil_box(draw, (80, 230, 650, 520), "CyberDeck\nRaspberry Pi 5\nUI • Camera • Autofocus", outline=NAVY, fill=PALE_BLUE, font_size=33)
    pil_box(draw, (820, 230, 1390, 520), "ESP32-S3\nmotion controller\nlimits • E-stop • telemetry", outline=TEAL, fill=PALE, font_size=31)
    pil_box(draw, (1560, 230, 2120, 520), "3 × driver\nX • Y • Z\nSTEP / DIR", outline=GOLD, fill="#F8F4EA", font_size=33)
    pil_arrow(draw, (650, 375), (820, 375), color=NAVY)
    pil_label(draw, (735, 325), "USB / Wi-Fi", size=23, color=NAVY)
    pil_arrow(draw, (1390, 375), (1560, 375), color=TEAL)

    pil_box(draw, (80, 750, 650, 1020), "Pi Camera 2\n+ tube lens\n+ 20× / 40× objective", outline=TEAL, font_size=31)
    pil_box(draw, (820, 750, 1390, 1020), "Microscope stage\nslide holder\nendstops X/Y/Z", outline=GRAY, font_size=31)
    pil_box(draw, (1560, 750, 2120, 1020), "White LED\n+ diffuser\n+ condenser", outline=GOLD, fill="#FFF9E9", font_size=31)
    pil_arrow(draw, (365, 520), (365, 750), color=NAVY)
    pil_label(draw, (420, 635), "CSI", size=23, color=NAVY)
    pil_arrow(draw, (1840, 520), (1105, 750), color=GOLD)
    pil_arrow(draw, (1105, 520), (1840, 750), color=TEAL)
    pil_label(draw, (1480, 650), "PWM LED", size=23, color=TEAL)
    pil_label(draw, (1100, 1130), "Питание Pi и моторов разделено • общая земля • предохранитель • физический STOP", size=28, color=RED, bold=True)
    save_diagram(img, path)


def make_experiment_design(path: Path) -> None:
    img, draw = create_canvas("Дизайн эксперимента: одинаковые объекты — разные политики")
    pil_box(draw, (70, 250, 440, 470), "A\nPyTorch\nодиночный стек", outline=NAVY, fill=PALE_BLUE, font_size=30)
    pil_box(draw, (560, 250, 930, 470), "B\nKeras\nодиночный стек", outline=TEAL, fill=PALE, font_size=30)
    pil_box(draw, (1050, 250, 1420, 470), "C\nдва стека\nбез safety-правил", outline=GOLD, fill="#FFF9E9", font_size=29)
    pil_box(draw, (1540, 250, 2130, 470), "D • HemoScan\nTwin Brain + Quality Gate\n+ OpenWorld + Case Bundle", outline=RED, fill="#FFF3F1", font_size=27)
    for x in (255, 745, 1235, 1835):
        pil_arrow(draw, (x, 470), (x, 690), color=GRAY)
    pil_box(draw, (300, 690, 1900, 875), "LOCKED TEST • одинаковые изображения • frozen пороги • одинаковые метрики", outline=NAVY, fill="#F8FBFC", font_size=35)
    pil_arrow(draw, (1100, 875), (1100, 980), color=NAVY)
    pil_box(draw, (520, 980, 1680, 1140), "macro-F1 • false-safe • coverage • disagreement • OOD AUROC • review rate", outline=TEAL, fill="#EEF8F3", font_size=28)
    save_diagram(img, path)


def prepare_generated_assets() -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    make_closed_loop(GENERATED_DIR / "closed_loop.png")
    make_system_architecture(GENERATED_DIR / "system_architecture.png")
    make_quality_loop(GENERATED_DIR / "quality_loop.png")
    make_hardware_architecture(GENERATED_DIR / "hardware_architecture.png")
    make_experiment_design(GENERATED_DIR / "experiment_design.png")

    active_learning = ROOT / "presentation" / "assets" / "ui" / "active_learning.png"
    cropped = GENERATED_DIR / "active_learning_cropped.png"
    if active_learning.exists():
        with Image.open(active_learning) as img:
            crop_bottom = max(0, img.height - 86)
            img.crop((0, 0, img.width, crop_bottom)).save(cropped)


def substitute_prepared_asset_paths(lines: list[str]) -> list[str]:
    source = "presentation/assets/ui/active_learning.png"
    target = "tmp/doc_rebuild_20260916/generated/active_learning_cropped.png"
    return [line.replace(source, target) for line in lines]


def count_abstract_words(lines: list[str], heading_text: str) -> int:
    collecting = False
    words: list[str] = []
    for line in lines:
        if line.strip() == f"# {heading_text}":
            collecting = True
            continue
        if collecting and (line.startswith("# ") or line.strip() == "[[PAGEBREAK]]"):
            break
        if collecting:
            words.extend(re.findall(r"\b[\wÀ-ÖØ-öø-ÿА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІі'-]+\b", line))
    return len(words)


def build_document(template: Path, source: Path, output: Path, logo: Path, toc_map: dict[str, int]) -> None:
    prepare_generated_assets()
    lines = source.read_text(encoding="utf-8").splitlines()
    lines = substitute_prepared_asset_paths(lines)

    counts = {
        "kazakh": count_abstract_words(lines, "АННОТАЦИЯ НА КАЗАХСКОМ ЯЗЫКЕ"),
        "russian": count_abstract_words(lines, "АННОТАЦИЯ"),
        "english": count_abstract_words(lines, "ABSTRACT"),
    }
    if any(value > 250 for value in counts.values()):
        raise ValueError(f"Abstract exceeds 250 words: {counts}")

    if template.exists():
        doc = Document(str(template))
        clear_document_body(doc)
    else:
        doc = Document()
    configure_document(doc)
    add_title_page(doc, logo)
    add_contents(doc, extract_headings(lines), toc_map)
    render_source(doc, lines)

    core_properties = doc.core_properties
    core_properties.title = "HemoScan Edge — научная работа"
    core_properties.subject = "Информационные системы и технологии. Вычислительная нейронаука"
    core_properties.author = "Кузаиров Арман Толегенулы"
    core_properties.keywords = "HemoScan, компьютерное зрение, микроскопия, Twin Brain, ESP32, Raspberry Pi"
    core_properties.comments = "Подготовлено по правилам оформления научных проектов и визуальному образцу «Миска добра»."

    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output))

    print(
        json.dumps(
            {
                "output": str(output),
                "abstract_words": counts,
                "toc_entries": len(extract_headings(lines)),
                "generated_assets": [str(p) for p in sorted(GENERATED_DIR.glob("*.png"))],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, default=TEMPLATE_DEFAULT)
    parser.add_argument("--source", type=Path, default=SOURCE_DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--logo", type=Path, default=LOGO_DEFAULT)
    parser.add_argument("--toc-map", type=Path)
    args = parser.parse_args()

    toc_map: dict[str, int] = {}
    if args.toc_map and args.toc_map.exists():
        toc_map = json.loads(args.toc_map.read_text(encoding="utf-8"))
    build_document(args.template, args.source, args.output, args.logo, toc_map)


if __name__ == "__main__":
    main()
