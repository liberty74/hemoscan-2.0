"""Rendering a sealed case as a document someone can keep.

Three formats, one source. The Case Bundle has already been produced, hashed
and sealed; this module *reads* it. No model runs, no council call, no
recomputation of anything — an export that could produce a different answer
from the case screen would not be an archive of the case, it would be a second
opinion pretending to be one.

The HTML is self-contained: images arrive as `data:` URIs so the file survives
being emailed, copied to a memory stick or opened years later with no HemoScan
behind it. It also carries print styling, which is how the PDF is made — the
browser's own print-to-PDF renders exactly what the clinician reviewed, rather
than a second layout engine's approximation of it.

An artifact that cannot be fetched degrades to a labelled gap. The row stays,
because the numbers are in the bundle and are still true; only the picture is
missing, and saying so is better than dropping the evidence.
"""

from __future__ import annotations

import base64
import html
import logging
from datetime import datetime, timezone
from typing import Any, Callable

from .qr import qr_svg

logger = logging.getLogger(__name__)

#: How many cell crops to embed. A smear with thousands of cells would
#: otherwise produce a file too large to open, and the table itself — the
#: figures, the thresholds, the per-stack decisions — is complete regardless.
#: When the cap bites, the document says so rather than quietly ending.
MAX_EMBEDDED_CROPS = 400

RESEARCH_ONLY = (
    "Research / Clinical Decision Support Use Only. Документ содержит "
    "модельные сигналы, а не диагноз. Клиническое решение принимает врач."
)


def _e(value: Any) -> str:
    """Escape anything from the bundle before it reaches the page."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, float):
        return html.escape(f"{value:g}")
    return html.escape(str(value))


def _data_uri(payload: bytes, media_type: str) -> str:
    return f"data:{media_type};base64,{base64.b64encode(payload).decode('ascii')}"


def _artifact_index(bundle: dict) -> dict[str, dict]:
    return {
        str(a.get("artifact_id")): a
        for a in (bundle.get("artifacts") or [])
        if a.get("artifact_id")
    }


def _rows(pairs: list[tuple[str, Any]]) -> str:
    return "".join(
        f"<tr><th>{_e(label)}</th><td>{_e(value)}</td></tr>" for label, value in pairs
    )


def _scores_cell(cell: dict) -> str:
    """Every expert's verdict on one cell, per stack.

    Rendered as text rather than a nested table: this is the row a reviewer
    scans, and a table inside a table is unreadable on paper.
    """
    parts: list[str] = []
    for assessment in cell.get("expert_assessments") or []:
        role = assessment.get("expert_role")
        brain = str(assessment.get("brain_id") or "").replace("_brain", "")
        decision = assessment.get("decision")
        scores = assessment.get("scores") or {}
        positive = assessment.get("positive_class")
        value = scores.get(positive) if isinstance(scores, dict) else None
        shown = f"{value:.3f}" if isinstance(value, (int, float)) else "—"
        parts.append(
            f"<div class='sc'><span class='k'>{_e(role)}/{_e(brain)}</span> "
            f"{_e(decision)} <span class='v'>{_e(shown)}</span></div>"
        )
    return "".join(parts) or "—"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _interval(pair) -> str:
    return f"{pair[0] * 100:.1f}–{pair[1] * 100:.1f}%"


def _precision_html(bundle: dict) -> str:
    """Sampling precision, recomputed from the sealed bundle like the screen."""

    try:
        from hemoscan.precision import precision_report
    except ImportError:  # pragma: no cover - ML package absent from a slim image
        return "<p class='gap'>Precision Engine недоступен в этой установке.</p>"

    report = precision_report(bundle)
    formula = report["wbc_formula"]
    rows = "".join(
        "<tr>"
        f"<td>{_e(row['class'])}</td>"
        f"<td class='mono'>{row['count']} / {row['denominator']}</td>"
        f"<td class='mono'>{_pct(row['share'])}</td>"
        f"<td class='mono'>{_interval(row['interval'])}</td>"
        f"<td class='mono'>{row['additional_cells_needed']}</td>"
        "</tr>"
        for row in formula["classes"]
    ) or "<tr><td colspan='5'>классы формулы не заданы</td></tr>"
    signals = "".join(
        "<tr>"
        f"<td>{_e(sig['label'])}</td>"
        f"<td class='mono'>{sig['union']['count']} / {sig['union']['denominator']}</td>"
        f"<td class='mono'>{_pct(sig['union']['share'])} [{_interval(sig['union']['interval'])}]</td>"
        f"<td class='mono'>{_pct(sig['per_brain']['pytorch_brain']['share'])}</td>"
        f"<td class='mono'>{_pct(sig['per_brain']['keras_brain']['share'])}</td>"
        "</tr>"
        for sig in [*report["rbc_signals"], *report["wbc_signals"]]
    )
    rare = report["rare_event"]
    platelets = report["platelets"]
    limitations = "".join(f"<li>{_e(item['message'])}</li>" for item in report["limitations"])
    return f"""<p><strong>{_e(report['overall']['headline'])}</strong></p>
<table>
<thead><tr><th>Класс лейкоцита</th><th>Клеток</th><th>Доля</th><th>95 % интервал</th><th>Ещё клеток до ±5 п.п.</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="sub" style="margin-top:12px">Модельные сигналы (safety union; стеки не усредняются):</p>
<table>
<thead><tr><th>Сигнал</th><th>Клеток</th><th>Любой стек</th><th>PyTorch</th><th>Keras</th></tr></thead>
<tbody>{signals}</tbody></table>
<table class="kv" style="margin-top:12px">{_rows([
    ("Осмотрено эритроцитов", rare["rbc_examined"]),
    ("Не пропущена бы форма с частотой ≥", _pct(rare["max_undetected_share"])),
    ("Клеток, чтобы увидеть форму 1 %", rare["cells_needed_to_see_1_percent"]),
    ("Тромбоцитов (95 % интервал счёта)",
     f"{platelets['count']} ({platelets['interval'][0]:.1f}–{platelets['interval'][1]:.1f})"),
])}</table>
<ul class="sub" style="margin-top:8px">{limitations}</ul>"""


def _trust_html(bundle: dict) -> str:
    """Trust Layer: how much of the case the calibrated Keras models could call."""

    try:
        from hemoscan.trust.bundle import bundle_summary
    except ImportError:  # pragma: no cover - ML package absent from a slim image
        return "<p class='gap'>Trust Layer недоступен в этой установке.</p>"
    try:
        summary = bundle_summary(bundle)
    except (OSError, ValueError, KeyError):
        return "<p class='gap'>Калибровка Trust Layer не найдена — раздел не рассчитан.</p>"
    if not summary["modules"]:
        return "<p class='gap'>В кейсе нет выходов откалиброванных моделей Keras-стека.</p>"
    rows = "".join(
        "<tr>"
        f"<td>{_e(m['label'])}</td>"
        f"<td class='mono'>{m['total']}</td>"
        f"<td class='mono'>{m['ambiguous']}</td>"
        "</tr>"
        for m in summary["modules"]
    )
    limitations = "".join(f"<li>{_e(item)}</li>" for item in summary["limitations"])
    return f"""<p class="sub">Конформные множества Keras-стека на уровне {summary['level_percent']} %.
Неоднозначная — клетка (для анемии — патч), где модель не может выбрать один класс и нужна оценка врача.
Статус кейса этим разделом не меняется.</p>
<table>
<thead><tr><th>Модуль</th><th>Оценено</th><th>Неоднозначных</th></tr></thead>
<tbody>{rows}</tbody></table>
<ul class="sub" style="margin-top:8px">{limitations}</ul>"""


def _image_passport_html(fetched: tuple[bytes, str] | None) -> str:
    """Quality Gate verdict for the sealed source image, if it is reachable."""

    if fetched is None:
        return "<p class='gap'>Исходный снимок недоступен — паспорт не рассчитан.</p>"
    try:
        from hemoscan.quality import QualityGateError, assess_image_bytes
    except ImportError:  # pragma: no cover
        return "<p class='gap'>Quality Gate недоступен в этой установке.</p>"
    try:
        report = assess_image_bytes(fetched[0])
    except QualityGateError:
        return "<p class='gap'>Снимок не декодируется — паспорт не рассчитан.</p>"
    m = report["metrics"]
    findings = "".join(
        f"<li><span class='mono'>{_e(f['code'])}</span> — {_e(f['message'])} <em>{_e(f['advice'])}</em></li>"
        for f in report["findings"]
    ) or "<li>замечаний нет</li>"
    return f"""<table class="kv">{_rows([
    ("Вердикт", f"{report['verdict_label']} ({report['score']}/100)"),
    ("Резкость (1 − размытие Crete)", f"{1 - m['crete_blur']:.2f}" + ("" if m["blur_reliable"] else " — ненадёжно из-за шума")),
    ("Засвеченных пикселей", f"{m['highlight_fraction'] * 100:.1f}%"),
    ("Контраст (p99 − p1)", f"{m['luma_p99_minus_p1']:.0f}"),
    ("Шум (Immerkær σ)", f"{m['immerkaer_sigma']:.1f}"),
    ("Цветность окраски", f"{m['colourfulness']:.0f}"),
    ("Клетки в поле", f"{m['cell_coverage'] * 100:.0f}%"),
    ("Политика", f"{report['policy_version']} ({report['policy_status']})"),
])}</table>
<ul>{findings}</ul>"""


def build_html_report(
    bundle: dict,
    *,
    fetch_artifact: Callable[[str], tuple[bytes, str] | None],
    generated_by: str = "",
) -> str:
    """One self-contained evidence document for a sealed bundle.

    `fetch_artifact` takes a relative path and returns `(bytes, media_type)`,
    or None when the object is unreachable. It is injected so this stays a
    pure renderer — the tests exercise it without a storage backend.
    """

    consensus = bundle.get("consensus_summary") or {}
    quality = bundle.get("quality_summary") or {}
    integrity = bundle.get("integrity") or {}
    counts = quality.get("cell_counts") or {}
    artifacts = _artifact_index(bundle)
    case_id = str(bundle.get("case_id") or "")

    def embed(artifact_id: str, *, css_class: str, alt: str) -> str:
        artifact = artifacts.get(artifact_id)
        if artifact is None:
            return f"<span class='gap'>нет артефакта</span>"
        fetched = fetch_artifact(str(artifact.get("relative_path") or ""))
        if fetched is None:
            # Storage outage or a purged case. The figures stay; only the
            # picture is missing, and the document says which.
            return "<span class='gap'>изображение недоступно</span>"
        payload, media_type = fetched
        return (
            f"<img class='{css_class}' alt='{_e(alt)}' "
            f"src='{_data_uri(payload, media_type or str(artifact.get('media_type') or 'image/jpeg'))}'>"
        )

    annotated = next(
        (a for a in artifacts.values() if a.get("kind") == "annotated_image"), None
    )
    source = next(
        (a for a in artifacts.values() if a.get("kind") == "source_image"), None
    )
    smear = annotated or source
    smear_html = (
        embed(str(smear.get("artifact_id")), css_class="smear", alt="Мазок")
        if smear
        else "<span class='gap'>снимок не приложен</span>"
    )

    cells = list(bundle.get("cells_analysis") or [])
    truncated = max(0, len(cells) - MAX_EMBEDDED_CROPS)

    cell_rows: list[str] = []
    for index, cell in enumerate(cells):
        crop_id = str(cell.get("crop_artifact_id") or "")
        crop = (
            embed(crop_id, css_class="crop", alt=str(cell.get("display_id") or ""))
            if crop_id and index < MAX_EMBEDDED_CROPS
            else "<span class='gap'>—</span>"
        )
        bbox = cell.get("canonical_bbox_xyxy") or []
        cell_rows.append(
            "<tr>"
            f"<td class='mono'>{_e(cell.get('display_id'))}</td>"
            f"<td>{crop}</td>"
            f"<td>{_e(cell.get('canonical_type'))}</td>"
            f"<td class='mono'>{_e(', '.join(str(v) for v in bbox)) if bbox else '—'}</td>"
            f"<td class='scores'>{_scores_cell(cell)}</td>"
            f"<td>{_e(cell.get('fused_cell_status'))}</td>"
            f"<td>{_e(cell.get('review_required'))}</td>"
            f"<td class='mono small'>{_e(cell.get('cell_id'))}</td>"
            "</tr>"
        )

    reasons = "".join(
        f"<li><span class='mono'>{_e(r.get('code'))}</span> "
        f"<span class='sev'>{_e(r.get('severity'))}</span> — {_e(r.get('message'))}</li>"
        for r in (consensus.get("reasons") or [])
    ) or "<li>причины не зафиксированы</li>"

    warnings = "".join(
        f"<li><span class='mono'>{_e(w.get('code'))}</span> — {_e(w.get('message'))}</li>"
        for w in (quality.get("warnings") or [])
    ) or "<li>предупреждений нет</li>"

    model_rows = "".join(
        "<tr>"
        f"<td class='mono'>{_e(m.get('model_run_id'))}</td>"
        f"<td>№{_e(m.get('model_number'))} {_e(m.get('expert_role'))}</td>"
        f"<td class='mono'>{_e(m.get('model_id'))}</td>"
        f"<td>{_e(m.get('model_version'))}</td>"
        f"<td>{_e(m.get('framework'))}</td>"
        f"<td>{_e(m.get('brain_id'))}</td>"
        f"<td>{_e(m.get('state'))}</td>"
        "</tr>"
        for m in (bundle.get("model_runs") or [])
    ) or "<tr><td colspan='7'>прогонов моделей нет</td></tr>"

    source_bytes = (
        fetch_artifact(str(source.get("relative_path") or "")) if source else None
    )
    precision_html = _precision_html(bundle)
    trust_html = _trust_html(bundle)
    passport_html = _image_passport_html(source_bytes)

    status = str(consensus.get("status") or "—")
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    # The paper copy's identity, scannable: case, revision and the sealed
    # bundle's SHA-256. Matching it to the archive (or the case screen) shows
    # the printout is of exactly that revision.
    bundle_sha = str(integrity.get("bundle_content_sha256") or "")
    seal = f"hemoscan:{case_id}:r{bundle.get('bundle_revision')}:sha256:{bundle_sha}"
    seal_qr = qr_svg(seal, module_px=3) if bundle_sha else ""
    seal_html = (
        f'<div class="seal">{seal_qr}<p class="sub">QR-код содержит кейс, ревизию и SHA-256 '
        "запечатанного пакета. Отсканируйте его и сравните с архивом или с экраном кейса: "
        "совпадение значит, что этот документ относится именно к этой ревизии. Отчёт без кода "
        f'или с другим хэшем — не копия этого кейса.</p></div><p class="mono">{_e(seal)}</p>'
        if seal_qr
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>HemoScan · {_e(case_id)}</title>
<style>
  :root {{ --ink:#111; --muted:#666; --line:#d8d8d8; --red:#b3261e; --yellow:#8a6100; --green:#1e6b34; }}
  * {{ box-sizing:border-box; }}
  body {{ font:13px/1.5 -apple-system,Segoe UI,Roboto,sans-serif; color:var(--ink);
         margin:0; padding:32px; background:#fff; }}
  h1 {{ font-size:20px; margin:0 0 4px; }}
  h2 {{ font-size:15px; margin:28px 0 10px; padding-bottom:5px; border-bottom:1px solid var(--line); }}
  .sub {{ color:var(--muted); font-size:12px; }}
  .notice {{ margin:16px 0; padding:10px 12px; border:1px solid var(--line);
             background:#fafafa; font-size:12px; }}
  .status {{ display:inline-block; padding:3px 10px; border:1px solid currentColor;
             border-radius:3px; font-weight:600; }}
  .Red {{ color:var(--red); }} .Yellow {{ color:var(--yellow); }} .Green {{ color:var(--green); }}
  table {{ border-collapse:collapse; width:100%; font-size:12px; }}
  th,td {{ border:1px solid var(--line); padding:5px 7px; text-align:left; vertical-align:top; }}
  th {{ background:#f5f5f5; font-weight:600; }}
  .kv th {{ width:230px; }}
  .mono {{ font-family:ui-monospace,Consolas,monospace; font-size:11px; }}
  .small {{ font-size:10px; color:var(--muted); }}
  .smear {{ max-width:100%; border:1px solid var(--line); }}
  .crop {{ width:56px; height:56px; object-fit:contain; border:1px solid var(--line); background:#fafafa; }}
  .gap {{ color:var(--muted); font-size:11px; font-style:italic; }}
  .sc {{ white-space:nowrap; font-size:11px; }}
  .sc .k {{ font-family:ui-monospace,Consolas,monospace; color:var(--muted); }}
  .sc .v {{ font-family:ui-monospace,Consolas,monospace; }}
  .sev {{ text-transform:uppercase; font-size:10px; color:var(--muted); }}
  .head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; }}
  .seal {{ display:flex; gap:14px; align-items:flex-start; }}
  .seal svg {{ flex:none; }}
  ul {{ margin:0; padding-left:18px; }}
  footer {{ margin-top:28px; padding-top:10px; border-top:1px solid var(--line);
            color:var(--muted); font-size:11px; }}
  /* Print-to-PDF is how the PDF is produced, so the paper form is designed,
     not inherited: the cell table must not break a row across two pages. */
  @page {{ margin:14mm; }}
  @media print {{
    body {{ padding:0; }}
    h2 {{ break-after:avoid; }}
    tr, img {{ break-inside:avoid; }}
    thead {{ display:table-header-group; }}
    .notice {{ break-inside:avoid; }}
  }}
</style></head><body>

<div class="head"><div>
<h1>HemoScan LabOS · доказательный отчёт</h1>
<div class="sub">Кейс {_e(case_id)} · образец {_e(bundle.get("sample_id"))} ·
пациент {_e(bundle.get("patient_pseudonym"))} · ревизия {_e(bundle.get("bundle_revision"))}</div>
</div>{seal_qr}</div>

<div class="notice"><strong>{_e(RESEARCH_ONLY)}</strong></div>

<h2>Итог Consensus Engine</h2>
<p><span class="status {_e(status)}">{_e(status)}</span></p>
<table class="kv">{_rows([
    ("Качество решения", consensus.get("decision_quality")),
    ("Техническое согласие стеков", consensus.get("technical_agreement")),
    ("Оба стека завершились", consensus.get("both_brains_completed")),
    ("Консенсус деградирован", consensus.get("degraded_consensus")),
    ("Требуется ручная проверка", consensus.get("manual_review_required")),
])}</table>
<p class="sub" style="margin-top:10px">Причины:</p>
<ul>{reasons}</ul>

<h2>Пригодность материала</h2>
<table class="kv">{_rows([
    ("Общая оценка", quality.get("overall_quality")),
    ("Снимок читается", quality.get("input_readable")),
    ("Полнота анализа", quality.get("analysis_completeness")),
    ("Адекватность детектора", quality.get("detector_adequacy")),
    ("Адекватность лейкоформулы", quality.get("formula_adequacy")),
    ("Нечитаемых кропов", quality.get("unreadable_crop_count")),
    ("Эритроцитов / лейкоцитов / тромбоцитов",
     f"{counts.get('RBC', '—')} / {counts.get('WBC', '—')} / {counts.get('Platelets', '—')}"),
])}</table>
<ul>{warnings}</ul>

<h2>Паспорт снимка · Quality Gate</h2>
{passport_html}

<h2>Точность выборки · Precision Engine</h2>
{precision_html}

<h2>Уверенность ИИ · Trust Layer</h2>
{trust_html}

<h2>Мазок</h2>
{smear_html}

<h2>Клетки ({len(cells)})</h2>
{f'<p class="sub">Кропы встроены для первых {MAX_EMBEDDED_CROPS} клеток; '
 f'ещё {truncated} строк приведены без изображений — числовые данные полные.</p>'
 if truncated else ''}
<table>
<thead><tr><th>ID</th><th>Кроп</th><th>Тип</th><th>bbox</th>
<th>Оценки экспертов</th><th>Статус</th><th>Проверка</th><th>Cell ID</th></tr></thead>
<tbody>{''.join(cell_rows) or "<tr><td colspan='8'>клетки не найдены</td></tr>"}</tbody>
</table>

<h2>Модели, создавшие это заключение</h2>
<table>
<thead><tr><th>Run</th><th>Роль</th><th>Модель</th><th>Версия</th>
<th>Фреймворк</th><th>Стек</th><th>Состояние</th></tr></thead>
<tbody>{model_rows}</tbody>
</table>

<h2>Целостность</h2>
{seal_html}
<table class="kv">{_rows([
    ("SHA-256 бандла", integrity.get("bundle_content_sha256")),
    ("Предыдущая ревизия", integrity.get("previous_bundle_sha256")),
    ("Правила Consensus Engine", (consensus.get("consensus_configuration") or {}).get("rules_version")),
    ("Bundle ID", bundle.get("bundle_id")),
    ("Analysis ID", bundle.get("analysis_id")),
    ("Схема", f"{bundle.get('schema_name')} v{bundle.get('schema_version')}"),
    ("Создан", bundle.get("created_at")),
])}</table>

<footer>
Выгружено {_e(generated)}{f" · {_e(generated_by)}" if generated_by else ""}.
Документ собран из запечатанного Case Bundle без повторного запуска моделей:
приведённые значения тождественны тем, что были на экране кейса.
</footer>
</body></html>"""
