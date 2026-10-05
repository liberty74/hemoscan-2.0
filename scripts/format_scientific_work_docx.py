from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


MAIN_FONT = "Times New Roman"
CODE_FONT = "Consolas"
BODY_SIZE = Pt(14)
CODE_SIZE = Pt(8.5)


LISTINGS = [
    {
        "number": "Г.1",
        "title": "Детектирование и идентификация клеток",
        "path": "scripts/keras_supervisor_pipeline.py",
        "start": 975,
        "end": 997,
        "purpose": "Фрагмент запускает детектор, восстанавливает координаты объектов и присваивает каждой найденной клетке стабильный идентификатор.",
    },
    {
        "number": "Г.2",
        "title": "Пакетная классификация изображений клеток",
        "path": "scripts/keras_supervisor_pipeline.py",
        "start": 1155,
        "end": 1183,
        "purpose": "Фрагмент подготавливает изображения клеток, выполняет классификацию пакетами и проверяет соответствие результата контракту модели.",
    },
    {
        "number": "Г.3",
        "title": "Сопоставление результатов двух стеков Twin Brain",
        "path": "src/hemoscan/twin_brain.py",
        "start": 117,
        "end": 141,
        "purpose": "Фрагмент сопоставляет клетки двух вычислительных стеков по классу и коэффициенту пересечения IoU с воспроизводимой сортировкой кандидатов.",
    },
    {
        "number": "Г.4",
        "title": "Контроль согласованности Twin Brain",
        "path": "src/hemoscan/twin_brain.py",
        "start": 435,
        "end": 464,
        "purpose": "Фрагмент подтверждает анализ одного изображения по SHA-256 и оценивает полноту совпадений, средний IoU и конфликты между стеками.",
    },
    {
        "number": "Г.5",
        "title": "Запечатывание Case Bundle",
        "path": "src/hemoscan/case_bundle/builder.py",
        "start": 2888,
        "end": 2918,
        "purpose": "Фрагмент формирует ревизию результата, сохраняет JSON и контрольную сумму, затем проверяет структуру пакета и связанные артефакты.",
    },
    {
        "number": "Г.6",
        "title": "Цепочка аудита с криптографическими хешами",
        "path": "src/hemoscan/case_bundle/integrity.py",
        "start": 124,
        "end": 153,
        "purpose": "Фрагмент связывает каждое событие с хешем предыдущего, поэтому изменение старой записи нарушает целостность последующей цепочки.",
    },
    {
        "number": "Г.7",
        "title": "Работа фонового обработчика",
        "path": "src/hemoscan_backend/worker/runner.py",
        "start": 215,
        "end": 248,
        "purpose": "Фрагмент показывает серверный маршрут обработки от запуска Twin Brain до фиксации состояния и построения Case Bundle.",
    },
    {
        "number": "Г.8",
        "title": "Подключение ESP32-CAM к общему конвейеру",
        "path": "src/hemoscan_backend/api/routers/camera.py",
        "start": 45,
        "end": 70,
        "purpose": "Фрагмент получает кадр с ESP32-CAM и передаёт его в общий проверяемый процесс приёма изображения мазка.",
    },
]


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


def set_style_font(style, name: str, size: Pt, *, bold: bool | None = None) -> None:
    style.font.name = name
    style.font.size = size
    style.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attr}"), name)


def paragraph_has_page_break(paragraph) -> bool:
    return bool(paragraph._p.xpath('.//w:br[@w:type="page"]'))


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


def move_nodes_before(nodes, anchor) -> None:
    for node in nodes:
        anchor.addprevious(node)


def make_page_break(doc: Document):
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)
    return p


def append_review_and_antiplagiarism(doc: Document, insert_before) -> tuple[set, set]:
    created_paragraphs = set()
    created_tables = set()
    nodes = []

    p = doc.add_paragraph("ОТЗЫВ РУКОВОДИТЕЛЯ")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    for run in p.runs:
        set_run_font(run, MAIN_FONT, BODY_SIZE, bold=True)
    created_paragraphs.add(p._p)
    nodes.append(p._p)

    p = doc.add_paragraph(
        "на научно-исследовательскую работу «HEMOSCAN LabOs. Интеллектуальная система анализа изображений мазков крови с роботизированной микроскопией и контролем надёжности»"
    )
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    created_paragraphs.add(p._p)
    nodes.append(p._p)

    review_paragraphs = [
        "Работа Кузаирова Армана Толегенулы и Скляровой Анастасии Вадимовны посвящена разработке информационной системы для анализа цифровых изображений мазков крови. В проекте объединены методы компьютерного зрения, контроль качества изображения, сравнение двух программных стеков, ручная проверка результатов и сохранение проверяемой цепочки доказательств.",
        "Авторы систематизировали научные источники, разработали архитектуру HemoScan Edge, реализовали программную платформу и провели сравнительную оценку моделей на сохранённых тестовых данных. Особое внимание уделено воспроизводимости эксперимента, контролю неопределённости, журналу аудита и защите Case Bundle с помощью SHA-256.",
        "Практическая часть содержит действующий веб-интерфейс, серверный конвейер обработки, модельный реестр, средства Twin Brain и проект аппаратного контура на Raspberry Pi 5 и ESP32-S3. Результаты представлены в виде таблиц, графиков и приложений, позволяющих проверить основные этапы работы системы.",
        "Работа соответствует заявленной теме, демонстрирует самостоятельное применение знаний по программированию, машинному обучению и проектированию информационных систем и может быть рекомендована к представлению на конкурсе научных проектов.",
    ]
    for text in review_paragraphs:
        p = doc.add_paragraph(text)
        created_paragraphs.add(p._p)
        nodes.append(p._p)

    p = doc.add_paragraph("Руководитель: Бегежаева Галия Исмагуловна, учитель информатики")
    p.paragraph_format.space_before = Pt(18)
    created_paragraphs.add(p._p)
    nodes.append(p._p)
    p = doc.add_paragraph("Подпись ____________________     Дата ____________________")
    created_paragraphs.add(p._p)
    nodes.append(p._p)
    p = make_page_break(doc)
    created_paragraphs.add(p._p)
    nodes.append(p._p)

    p = doc.add_paragraph("ПРОВЕРКА НА АНТИПЛАГИАТ")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(24)
    for run in p.runs:
        set_run_font(run, MAIN_FONT, BODY_SIZE, bold=True)
    created_paragraphs.add(p._p)
    nodes.append(p._p)

    table = doc.add_table(rows=4, cols=2)
    table.autofit = False
    labels = [
        "Система проверки",
        "Дата проверки",
        "Показатель оригинальности",
        "Идентификатор отчёта",
    ]
    for row, label in zip(table.rows, labels):
        row.cells[0].width = Cm(6)
        row.cells[1].width = Cm(9.9)
        row.cells[0].text = label
        row.cells[1].text = ""
        row.cells[0].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        row.cells[1].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    created_tables.add(table._tbl)
    nodes.append(table._tbl)

    p = doc.add_paragraph(
        "Полный отчёт системы проверки прикладывается к научной работе после получения результата."
    )
    p.paragraph_format.space_before = Pt(18)
    created_paragraphs.add(p._p)
    nodes.append(p._p)
    p = doc.add_paragraph("Ответственное лицо ____________________     Подпись ____________________")
    p.paragraph_format.space_before = Pt(24)
    created_paragraphs.add(p._p)
    nodes.append(p._p)
    p = make_page_break(doc)
    created_paragraphs.add(p._p)
    nodes.append(p._p)

    move_nodes_before(nodes, insert_before)
    return created_paragraphs, created_tables


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=70, start=90, bottom=70, end=90) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color="BFBFBF", size="4") -> None:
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


def set_row_cant_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def add_code_appendix(doc: Document, repo_root: Path) -> tuple[set, list[str]]:
    code_table_nodes = set()
    toc_titles = []

    make_page_break(doc)
    title = "ПРИЛОЖЕНИЕ Г. КЛЮЧЕВЫЕ ФРАГМЕНТЫ ПРОГРАММНОЙ РЕАЛИЗАЦИИ"
    p = doc.add_paragraph(title, style="Рубрика")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    toc_titles.append(title)
    intro = doc.add_paragraph(
        "В приложении приведены ключевые фрагменты фактической программной реализации HemoScan Edge. Для каждого листинга указаны файл и диапазон строк в репозитории."
    )
    intro.paragraph_format.first_line_indent = Cm(1.25)
    intro.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for index, item in enumerate(LISTINGS):
        if index:
            make_page_break(doc)
        heading_text = f"{item['number']}. {item['title']}"
        p = doc.add_paragraph(heading_text, style="Рубрика 2")
        p.paragraph_format.keep_with_next = True
        toc_titles.append(heading_text)

        p = doc.add_paragraph(
            f"Листинг {item['number']} - {item['title']}. Файл: {item['path']}, строки {item['start']}-{item['end']}."
        )
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.keep_with_next = True
        for run in p.runs:
            run.bold = True

        p = doc.add_paragraph(item["purpose"])
        p.paragraph_format.first_line_indent = Cm(1.25)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.keep_with_next = True

        source_path = repo_root / item["path"]
        source_lines = source_path.read_text(encoding="utf-8").splitlines()
        excerpt = source_lines[item["start"] - 1 : item["end"]]

        table = doc.add_table(rows=1, cols=1)
        table.autofit = False
        code_table_nodes.add(table._tbl)
        set_row_cant_split(table.rows[0])
        set_table_borders(table, color="C9C9C9", size="4")
        cell = table.cell(0, 0)
        cell.width = Cm(15.9)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        shade_cell(cell, "F5F5F5")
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

    return code_table_nodes, toc_titles


def configure_styles(doc: Document) -> None:
    for name in ("Normal", "Body Text", "Рубрика", "Рубрика 2"):
        if name in doc.styles:
            set_style_font(doc.styles[name], MAIN_FONT, BODY_SIZE)
    if "Рубрика" in doc.styles:
        doc.styles["Рубрика"].font.bold = True
    if "Рубрика 2" in doc.styles:
        doc.styles["Рубрика 2"].font.bold = True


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
        footer_p = section.footer.paragraphs[0]
        add_page_number(footer_p)
        first_footer_p = section.first_page_footer.paragraphs[0]
        clear_paragraph(first_footer_p)


def is_list_text(text: str) -> bool:
    return bool(re.match(r"^(?:[0-9]+[.)]|[•\-])\s", text.strip()))


def set_page_break_before(paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    page_break = p_pr.find(qn("w:pageBreakBefore"))
    if page_break is None:
        page_break = OxmlElement("w:pageBreakBefore")
        p_pr.append(page_break)
    page_break.set(qn("w:val"), "1")


def normalize_explicit_page_breaks(doc: Document) -> None:
    """Replace empty break paragraphs with page-break-before on the next paragraph.

    This prevents an empty numbered page when the preceding content naturally fills
    the page and pushes the explicit break paragraph onto the following page.
    """

    body = doc._body._element
    for child in list(body):
        if child.tag != qn("w:p"):
            continue
        text = "".join(child.xpath(".//w:t/text()"))
        has_page_break = bool(child.xpath('.//w:br[@w:type="page"]'))
        if text.strip() or not has_page_break:
            continue
        next_node = child.getnext()
        while next_node is not None and next_node.tag != qn("w:p"):
            next_node = next_node.getnext()
        if next_node is None:
            continue
        next_paragraph = next(p for p in doc.paragraphs if p._p is next_node)
        set_page_break_before(next_paragraph)
        body.remove(child)


def format_document(
    doc: Document,
    *,
    title_nodes: set,
    toc_nodes: set,
    code_table_nodes: set,
) -> None:
    configure_styles(doc)
    major_style = "Рубрика"
    minor_style = "Рубрика 2"

    for p in doc.paragraphs:
        text = p.text.strip()
        if p._p in title_nodes:
            for run in p.runs:
                current_size = run.font.size or BODY_SIZE
                set_run_font(run, MAIN_FONT, current_size)
            continue

        for run in p.runs:
            set_run_font(run, MAIN_FONT, BODY_SIZE)

        if p._p in toc_nodes:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Cm(0)
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.tab_stops.clear_all()
            p.paragraph_format.tab_stops.add_tab_stop(
                Cm(15.9), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
            )
            continue

        if p.style.name == major_style:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.left_indent = Cm(0)
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(12)
            p.paragraph_format.keep_with_next = True
            for run in p.runs:
                run.bold = True
            continue

        if p.style.name == minor_style:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Cm(0)
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            for run in p.runs:
                run.bold = True
            continue

        if not text:
            continue

        if text.startswith(("Рисунок ", "Таблица ", "Листинг ")):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.left_indent = Cm(0)
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
        elif is_list_text(text):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0)
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0)
            p.paragraph_format.first_line_indent = Cm(1.25)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)

    for table in doc.tables:
        if table._tbl in code_table_nodes:
            continue
        set_table_borders(table, color="D9D9D9", size="4")
        for row in table.rows:
            for cell in row.cells:
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                set_cell_margins(cell, top=80, start=90, bottom=80, end=90)
                for p in cell.paragraphs:
                    p.paragraph_format.left_indent = Cm(0)
                    p.paragraph_format.first_line_indent = Cm(0)
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    for run in p.runs:
                        set_run_font(run, MAIN_FONT, Pt(11))


def insert_toc_entries(doc: Document, toc_break, titles: list[str]) -> list:
    new_nodes = []
    for title in titles:
        p = doc.add_paragraph(f"{title}\t0")
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        new_nodes.append(p._p)
    move_nodes_before(new_nodes, toc_break)
    return new_nodes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--repo-root", required=True)
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    repo_root = Path(args.repo_root).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = Document(input_path)
    original_paragraphs = list(doc.paragraphs)
    toc_start = next(p for p in original_paragraphs if p.text.strip() == "ОГЛАВЛЕНИЕ")
    toc_start_index = original_paragraphs.index(toc_start)
    toc_end_index = next(
        i
        for i in range(toc_start_index + 1, len(original_paragraphs))
        if paragraph_has_page_break(original_paragraphs[i])
    )
    toc_block = [p._p for p in original_paragraphs[toc_start_index : toc_end_index + 1]]
    toc_break = toc_block[-1]
    toc_nodes = set(toc_block[:-1])

    title_break = original_paragraphs[toc_start_index - 1]
    title_nodes = {p._p for p in original_paragraphs[:toc_start_index]}

    intro = next(p for p in original_paragraphs if p.text.strip() == "ВВЕДЕНИЕ")
    intro_index = original_paragraphs.index(intro)
    abstract_end_break = original_paragraphs[intro_index - 1]
    kazakh_heading = next(
        p for p in original_paragraphs if p.text.strip() == "АННОТАЦИЯ НА КАЗАХСКОМ ЯЗЫКЕ"
    )

    for node in toc_block:
        node.getparent().remove(node)
    anchor = abstract_end_break._p
    for node in toc_block:
        anchor.addnext(node)
        anchor = node

    append_review_and_antiplagiarism(doc, kazakh_heading._p)
    code_table_nodes, new_toc_titles = add_code_appendix(doc, repo_root)
    new_toc_nodes = insert_toc_entries(doc, toc_break, new_toc_titles)
    toc_nodes.update(new_toc_nodes)

    configure_sections(doc)
    format_document(
        doc,
        title_nodes=title_nodes,
        toc_nodes=toc_nodes,
        code_table_nodes=code_table_nodes,
    )

    # Keep the three-language annotation compact enough to avoid a nearly empty
    # continuation page while preserving the requested 14-point Times New Roman.
    annotation_titles = {
        "АННОТАЦИЯ НА КАЗАХСКОМ ЯЗЫКЕ",
        "АННОТАЦИЯ",
        "ABSTRACT",
    }
    current_annotation = False
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text in annotation_titles:
            current_annotation = True
            continue
        if text == "ОГЛАВЛЕНИЕ":
            current_annotation = False
        if current_annotation and text and paragraph.style.name not in ("Рубрика", "Рубрика 2"):
            paragraph.paragraph_format.line_spacing = 1.3

    normalize_explicit_page_breaks(doc)

    settings = doc.settings._element
    update_fields = settings.find(qn("w:updateFields"))
    if update_fields is None:
        update_fields = OxmlElement("w:updateFields")
        settings.append(update_fields)
    update_fields.set(qn("w:val"), "true")

    doc.save(output_path)
    print(output_path)


if __name__ == "__main__":
    main()
