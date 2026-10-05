from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from format_scientific_work_docx import LISTINGS, normalize_explicit_page_breaks


MAIN_FONT = "Times New Roman"
BODY_SIZE = Pt(14)
CODE_FONT = "Consolas"
CODE_SIZE = Pt(8.5)


def set_run_font(run, name: str, size: Pt, *, bold: bool | None = None) -> None:
    run.font.name = name
    run.font.size = size
    run.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        run.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attr}"), name)


def set_style_font(style, name: str, size: Pt) -> None:
    style.font.name = name
    style.font.size = size
    style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attr}"), name)


def clear_paragraph(paragraph) -> None:
    for child in list(paragraph._p):
        paragraph._p.remove(child)


def add_page_number(paragraph) -> None:
    clear_paragraph(paragraph)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "2"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run = paragraph.add_run()
    set_run_font(run, MAIN_FONT, Pt(12))
    run._r.extend([begin, instr, separate, text, end])


def set_table_borders(table, color="D9D9D9", size="4") -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = borders.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), size)
        node.set(qn("w:color"), color)


def set_cell_margins(cell, value=80) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side in ("top", "start", "bottom", "end"):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def shade_cell(cell, fill="F5F5F5") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def make_page_break(doc: Document):
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)
    return p


def move_nodes_before(nodes, anchor) -> None:
    for node in nodes:
        anchor.addprevious(node)


def add_code_appendix(doc: Document, repo_root: Path) -> tuple[set, list[str]]:
    code_tables = set()
    toc_titles = []
    make_page_break(doc)
    appendix_title = "ПРИЛОЖЕНИЕ Г. КЛЮЧЕВЫЕ ФРАГМЕНТЫ ПРОГРАММНОГО КОДА"
    p = doc.add_paragraph(appendix_title, style="Рубрика")
    toc_titles.append(appendix_title)

    for index, item in enumerate(LISTINGS):
        if index:
            make_page_break(doc)
        heading = f"{item['number']}. {item['title']}"
        doc.add_paragraph(heading, style="Рубрика 2")
        toc_titles.append(heading)
        caption = doc.add_paragraph(
            f"Листинг {item['number']} - {item['title']}. Файл: {item['path']}, строки {item['start']}-{item['end']}."
        )
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in caption.runs:
            set_run_font(run, MAIN_FONT, BODY_SIZE, bold=True)

        lines = (repo_root / item["path"]).read_text(encoding="utf-8").splitlines()
        excerpt = lines[item["start"] - 1 : item["end"]]
        table = doc.add_table(rows=1, cols=1)
        table.autofit = False
        code_tables.add(table._tbl)
        set_table_borders(table, color="C9C9C9", size="4")
        cell = table.cell(0, 0)
        cell.width = Cm(15.9)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        shade_cell(cell)
        set_cell_margins(cell)
        cell.text = ""
        for offset, line in enumerate(excerpt):
            cp = cell.paragraphs[0] if offset == 0 else cell.add_paragraph()
            cp.paragraph_format.left_indent = Cm(0)
            cp.paragraph_format.first_line_indent = Cm(0)
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.line_spacing = 1.0
            run = cp.add_run(f"{item['start'] + offset:04d}  {line.expandtabs(4)}")
            set_run_font(run, CODE_FONT, CODE_SIZE)
    return code_tables, toc_titles


def insert_toc_entries(doc: Document, toc_break, titles: list[str]) -> set:
    nodes = []
    for title in titles:
        p = doc.add_paragraph(f"{title}\t0")
        nodes.append(p._p)
    move_nodes_before(nodes, toc_break)
    return set(nodes)


def is_list_text(text: str) -> bool:
    return bool(re.match(r"^(?:[0-9]+[.)]|[•\-])\s", text.strip()))


def format_document(doc: Document, *, toc_nodes: set, code_tables: set, title_nodes: set) -> None:
    for name in ("Normal", "Body Text", "Рубрика", "Рубрика 2"):
        if name in doc.styles:
            set_style_font(doc.styles[name], MAIN_FONT, BODY_SIZE)

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        # Keep the supplied title-page typography (including the blue project
        # title and its larger size).  The previous pass overwrote it with a
        # uniform body style, which also destroyed the original centering.
        if paragraph._p not in title_nodes:
            for run in paragraph.runs:
                set_run_font(run, MAIN_FONT, BODY_SIZE)
        paragraph.paragraph_format.line_spacing = 1.5
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)

        if paragraph._p in title_nodes:
            paragraph.paragraph_format.left_indent = Cm(0)
            paragraph.paragraph_format.first_line_indent = Cm(0)
            # Alignment is intentionally inherited from the original file:
            # centered title block, right-aligned supervisor block, centered
            # city/year line.
        elif paragraph._p in toc_nodes:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.left_indent = Cm(0)
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.tab_stops.clear_all()
            paragraph.paragraph_format.tab_stops.add_tab_stop(
                Cm(15.9), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
            )
        elif paragraph.style.name == "Рубрика":
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.left_indent = Cm(0)
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.keep_with_next = True
            for run in paragraph.runs:
                run.bold = True
        elif paragraph.style.name == "Рубрика 2":
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.left_indent = Cm(0)
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.keep_with_next = True
            for run in paragraph.runs:
                run.bold = True
        elif text.startswith(("Рисунок ", "Таблица ", "Листинг ")):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.left_indent = Cm(0)
            paragraph.paragraph_format.first_line_indent = Cm(0)
        elif text and is_list_text(text):
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            paragraph.paragraph_format.left_indent = Cm(0)
            paragraph.paragraph_format.first_line_indent = Cm(0)
        elif text:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            paragraph.paragraph_format.left_indent = Cm(0)
            paragraph.paragraph_format.first_line_indent = Cm(1.25)

    for table in doc.tables:
        if table._tbl in code_tables:
            continue
        set_table_borders(table)
        for row in table.rows:
            for cell in row.cells:
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                set_cell_margins(cell)
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.left_indent = Cm(0)
                    paragraph.paragraph_format.first_line_indent = Cm(0)
                    paragraph.paragraph_format.line_spacing = 1.5
                    paragraph.paragraph_format.space_before = Pt(0)
                    paragraph.paragraph_format.space_after = Pt(0)
                    for run in paragraph.runs:
                        set_run_font(run, MAIN_FONT, BODY_SIZE)


def configure_sections(doc: Document) -> None:
    for section in doc.sections:
        section.page_width = Cm(21)
        section.page_height = Cm(29.7)
        section.left_margin = Cm(3)
        section.right_margin = Cm(2)
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(2)
        section.footer_distance = Cm(1)
        section.different_first_page_header_footer = True
        section.footer.is_linked_to_previous = False
        section.first_page_footer.is_linked_to_previous = False
        add_page_number(section.footer.paragraphs[0])
        clear_paragraph(section.first_page_footer.paragraphs[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--repo-root", required=True)
    args = parser.parse_args()

    doc = Document(Path(args.input).resolve())
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    paragraphs = list(doc.paragraphs)
    toc_start = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "ОГЛАВЛЕНИЕ")
    toc_end = next(
        i
        for i in range(toc_start + 1, len(paragraphs))
        if paragraphs[i]._p.xpath('.//w:br[@w:type="page"]')
    )
    toc_break = paragraphs[toc_end]._p
    toc_nodes = {p._p for p in paragraphs[toc_start:toc_end]}
    title_nodes = {p._p for p in paragraphs[:toc_start]}

    code_tables, titles = add_code_appendix(doc, repo_root)
    toc_nodes.update(insert_toc_entries(doc, toc_break, titles))
    configure_sections(doc)
    format_document(doc, toc_nodes=toc_nodes, code_tables=code_tables, title_nodes=title_nodes)
    normalize_explicit_page_breaks(doc)
    doc.save(output)
    print(output)


if __name__ == "__main__":
    main()
