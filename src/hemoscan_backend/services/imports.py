"""Reading laboratory CSV exports.

Stage 8 asks for two imports: complete blood counts for cases already in
HemoScan, and prior studies that predate it. Both arrive the same way — an
analyser or LIS exports a sheet, someone opens it in Excel, and the file that
reaches us is whatever Excel decided to write.

So the parsing here is deliberately forgiving about *form* and strict about
*meaning*:

* Encoding is guessed across UTF-8 (with and without BOM) and CP1251, because
  Excel on a Russian Windows writes the latter and gives no indication.
* The delimiter may be `,` or `;` — Excel picks `;` whenever the system list
  separator is `;`, which is the default in a Russian locale.
* `12,5` and `12.5` are the same number for the same reason.
* Column names are matched through an alias table: no two analysers agree on
  whether the column is `hb`, `HGB` or `Гемоглобин`.

What it will not do is guess at a value. A cell it cannot read is an error
with a row number, not a silent `None` — a blood count that quietly imported
as "no data" is worse than one that refused to import.

**Atomic by design.** Validation runs over the whole file and applies nothing
unless every row passes. Half-applied clinical data leaves a laboratory unable
to say which values are in the system, and "re-run it and see" is not an
acceptable answer about a patient's haemoglobin.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from datetime import datetime, timezone

#: Sanity bounds, not reference ranges.
#:
#: These exist to catch a transcription error — a decimal point in the wrong
#: place, a column read into the wrong field — and nothing more. They are
#: deliberately far wider than any clinical reference interval, because this
#: module has no business deciding whether a value is medically abnormal. A
#: value inside these bounds is *plausible as a measurement*, which is the only
#: claim being made.
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    # g/L. A haemoglobin of 5000 is a unit error; one of 250 is a real, if
    # extreme, patient.
    "hb": (10.0, 250.0),
    "mcv": (30.0, 150.0),  # fL
    "mch": (10.0, 60.0),  # pg
    "wbc": (0.1, 500.0),  # 10^9/L — leukaemic counts reach the hundreds
    "plt": (1.0, 3000.0),  # 10^9/L
}

#: What laboratories actually call these columns. Compared after lowercasing
#: and stripping, so `HGB ` and `hgb` are the same key.
COLUMN_ALIASES: dict[str, str] = {
    "sample_id": "sample_id",
    "sample": "sample_id",
    "номер образца": "sample_id",
    "образец": "sample_id",
    "patient_pseudonym": "patient_pseudonym",
    "pseudonym": "patient_pseudonym",
    "patient": "patient_pseudonym",
    "псевдоним": "patient_pseudonym",
    "пациент": "patient_pseudonym",
    "collected_at": "collected_at",
    "date": "collected_at",
    "дата": "collected_at",
    "дата забора": "collected_at",
    "hb": "hb",
    "hgb": "hb",
    "гемоглобин": "hb",
    "mcv": "mcv",
    "mch": "mch",
    "wbc": "wbc",
    "лейкоциты": "wbc",
    "plt": "plt",
    "тромбоциты": "plt",
    "source": "source",
    "источник": "source",
    "note": "note",
    "примечание": "note",
}

#: The measurement columns, in the order a template presents them.
CBC_FIELDS: tuple[str, ...] = ("hb", "mcv", "mch", "wbc", "plt")


class ImportRejected(ValueError):
    """The file could not be read at all — bad encoding, no header, no rows."""


@dataclass(frozen=True)
class RowError:
    """One problem, addressed the way the user sees their spreadsheet.

    `row` counts as Excel does: the header is row 1, so the first record is
    row 2. Reporting a 0-based index against a file someone is looking at in
    another window is a small cruelty that makes a real import take an hour.
    """

    row: int
    column: str
    message: str

    def as_dict(self) -> dict:
        return {"row": self.row, "column": self.column, "message": self.message}


@dataclass(frozen=True)
class CbcRow:
    row: int
    sample_id: str
    values: dict[str, float]


@dataclass(frozen=True)
class PriorStudyRow:
    row: int
    patient_pseudonym: str
    collected_at: datetime
    values: dict[str, float]
    source: str = ""
    note: str = ""


@dataclass
class ParseResult:
    """Everything the file yielded, valid and invalid alike."""

    #: Data rows read, counted once each. Not derivable from `rows` plus
    #: `errors`: a row with a bad MCH and a good haemoglobin produces an error
    #: *and* a usable record, so adding the two lists double-counts it.
    total_rows: int = 0
    rows: list = field(default_factory=list)
    errors: list[RowError] = field(default_factory=list)
    #: Header columns that were not recognised. Not an error — an analyser
    #: exports twenty columns and we want five — but worth showing, because a
    #: misspelled `hb` looks exactly like a column we chose to ignore.
    ignored_columns: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def decode(raw: bytes) -> str:
    """Text from a spreadsheet export, whatever encoding it arrived in.

    Order matters. UTF-8 is tried first because it is correct and because a
    CP1251 decode never fails — every byte is a valid character — so trying it
    first would silently mangle every UTF-8 file into mojibake.
    """
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    for encoding in ("utf-8", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ImportRejected(
        "Не удалось прочитать файл: кодировка не UTF-8 и не CP1251. "
        "Сохраните из Excel как «CSV UTF-8»."
    )


def _delimiter(sample: str) -> str:
    """`;` or `,`, decided by the header line.

    Sniffer is not used: on a one-column file it raises, and on a file with
    commas inside quoted text it guesses badly. The header is the honest place
    to look, because it is the one line guaranteed to hold every separator.
    """
    header = sample.splitlines()[0] if sample.splitlines() else ""
    return ";" if header.count(";") > header.count(",") else ","


def _normalise_header(name: str) -> str:
    return COLUMN_ALIASES.get(name.strip().lower().lstrip("﻿"), "")


def read_table(raw: bytes) -> tuple[list[dict[str, str]], list[str]]:
    """Rows keyed by canonical column name, plus the columns we ignored."""

    text = decode(raw)
    if not text.strip():
        raise ImportRejected("Файл пуст.")

    reader = csv.reader(io.StringIO(text), delimiter=_delimiter(text))
    try:
        header = next(reader)
    except StopIteration:  # pragma: no cover - guarded by the emptiness check
        raise ImportRejected("В файле нет строки заголовка.") from None

    mapping: dict[int, str] = {}
    ignored: list[str] = []
    for index, name in enumerate(header):
        canonical = _normalise_header(name)
        if canonical:
            mapping[index] = canonical
        elif name.strip():
            ignored.append(name.strip())

    if not mapping:
        raise ImportRejected(
            "Ни один столбец не распознан. Ожидаются, например: "
            + ", ".join(sorted({v for v in COLUMN_ALIASES.values()}))
        )

    rows: list[dict[str, str]] = []
    for values in reader:
        # A trailing blank line is normal in an Excel export, not an error.
        if not any(cell.strip() for cell in values):
            continue
        rows.append(
            {
                canonical: (values[index].strip() if index < len(values) else "")
                for index, canonical in mapping.items()
            }
        )
    if not rows:
        raise ImportRejected("В файле нет ни одной строки с данными.")
    return rows, ignored


def parse_number(raw: str) -> float | None:
    """A measurement, or None when the cell is simply empty.

    Empty is a legitimate answer: an analyser that did not report MCH leaves
    the column blank, and that is different from reporting zero.
    """
    text = raw.strip().replace(" ", "").replace(" ", "")
    if not text:
        return None
    try:
        return float(text.replace(",", "."))
    except ValueError:
        raise ValueError(f"«{raw.strip()}» не число") from None


_DATE_FORMATS = ("%Y-%m-%d", "%d.%m.%Y", "%Y-%m-%dT%H:%M:%S", "%d.%m.%Y %H:%M")


def parse_date(raw: str) -> datetime:
    text = raw.strip()
    if not text:
        raise ValueError("дата не указана")
    for fmt in _DATE_FORMATS:
        try:
            # Stored in UTC like every other timestamp here. A date with no
            # time is taken as midnight UTC rather than local, so the same file
            # imports identically on every machine.
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"«{text}» не дата (ожидается ГГГГ-ММ-ДД или ДД.ММ.ГГГГ)")


def _read_measurements(
    raw_row: dict[str, str], row_number: int, errors: list[RowError]
) -> dict[str, float]:
    """The CBC values present in one row, complaining about the unreadable."""

    values: dict[str, float] = {}
    for field_name in CBC_FIELDS:
        if field_name not in raw_row:
            continue
        try:
            number = parse_number(raw_row[field_name])
        except ValueError as error:
            errors.append(RowError(row_number, field_name, str(error)))
            continue
        if number is None:
            continue
        low, high = PLAUSIBLE_RANGES[field_name]
        if not low <= number <= high:
            errors.append(
                RowError(
                    row_number,
                    field_name,
                    # Named as a plausibility check so nobody reads it as a
                    # clinical judgement about the patient.
                    f"{number:g} вне диапазона правдоподобия {low:g}–{high:g}; "
                    "похоже на ошибку ввода или единиц измерения",
                )
            )
            continue
        values[field_name] = number
    return values


def parse_cbc(raw: bytes) -> ParseResult:
    """A blood-count sheet keyed by sample id."""

    rows, ignored = read_table(raw)
    result = ParseResult(ignored_columns=ignored, total_rows=len(rows))

    if "sample_id" not in rows[0]:
        raise ImportRejected(
            "Нет столбца с номером образца (sample_id). Без него строку "
            "не с чем сопоставить."
        )

    seen: dict[str, int] = {}
    for offset, raw_row in enumerate(rows):
        number = offset + 2  # header is row 1
        sample_id = raw_row.get("sample_id", "").strip()
        if not sample_id:
            result.errors.append(RowError(number, "sample_id", "пустой номер образца"))
            continue
        if sample_id in seen:
            # Two different values for one sample is a contradiction we cannot
            # resolve, and picking the last one silently would be a guess.
            result.errors.append(
                RowError(
                    number,
                    "sample_id",
                    f"образец {sample_id} уже встречался в строке {seen[sample_id]}",
                )
            )
            continue
        seen[sample_id] = number

        values = _read_measurements(raw_row, number, result.errors)
        if not values:
            result.errors.append(
                RowError(number, "", "ни одного показателя ОАК — строка ничего не добавит")
            )
            continue
        result.rows.append(CbcRow(row=number, sample_id=sample_id, values=values))

    return result


def parse_prior_studies(raw: bytes) -> ParseResult:
    """Historical laboratory results for patients, with no smear attached."""

    rows, ignored = read_table(raw)
    result = ParseResult(ignored_columns=ignored, total_rows=len(rows))

    missing = [c for c in ("patient_pseudonym", "collected_at") if c not in rows[0]]
    if missing:
        raise ImportRejected(
            "Не хватает обязательных столбцов: "
            + ", ".join(missing)
            + ". Без них результат не привязать ни к пациенту, ни ко времени."
        )

    for offset, raw_row in enumerate(rows):
        number = offset + 2
        pseudonym = raw_row.get("patient_pseudonym", "").strip()
        if not pseudonym:
            result.errors.append(
                RowError(number, "patient_pseudonym", "пустой псевдоним пациента")
            )
            continue
        try:
            collected_at = parse_date(raw_row.get("collected_at", ""))
        except ValueError as error:
            result.errors.append(RowError(number, "collected_at", str(error)))
            continue
        if collected_at > datetime.now(timezone.utc):
            result.errors.append(
                RowError(number, "collected_at", "дата в будущем")
            )
            continue

        values = _read_measurements(raw_row, number, result.errors)
        if not values:
            result.errors.append(
                RowError(number, "", "ни одного показателя ОАК — строка ничего не добавит")
            )
            continue

        result.rows.append(
            PriorStudyRow(
                row=number,
                patient_pseudonym=pseudonym,
                collected_at=collected_at,
                values=values,
                source=raw_row.get("source", "").strip()[:128],
                note=raw_row.get("note", "").strip()[:512],
            )
        )

    return result


# ------------------------------------------------------------------ applying
#
# Everything above is pure: bytes in, records and errors out. Below is the part
# that touches the database, kept separate so the parsing rules can be tested
# without a session and the write rules can be read without the parser.


def _utc(value: datetime) -> datetime:
    """One timezone convention for comparing a parsed date with a stored one.

    PostgreSQL returns `timestamptz` as an aware datetime; SQLite has no such
    type and hands back a naive one. Comparing the two silently never matches,
    so the duplicate check passed every time and the database refused the
    insert instead — the unique constraint catching what this code should have.
    Stored timestamps are UTC by construction, so a naive value is simply
    labelled rather than converted.
    """
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


@dataclass
class ApplyReport:
    """What an import did, or would do when `applied` is false."""

    kind: str
    total_rows: int
    accepted_rows: int
    #: Cases updated, or prior studies created.
    affected: int = 0
    #: Rows that were already present. Not an error — re-uploading the same
    #: export is routine — but the operator must see that nothing happened.
    duplicates: int = 0
    errors: list[RowError] = field(default_factory=list)
    ignored_columns: list[str] = field(default_factory=list)
    applied: bool = False

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "total_rows": self.total_rows,
            "accepted_rows": self.accepted_rows,
            "affected": self.affected,
            "duplicates": self.duplicates,
            "applied": self.applied,
            "ok": self.ok,
            "errors": [e.as_dict() for e in self.errors],
            "ignored_columns": self.ignored_columns,
        }


def apply_cbc(session, *, organization_id, raw: bytes, dry_run: bool) -> ApplyReport:
    """Write blood counts onto the cases that carry the matching sample id.

    A sample photographed twice is two cases with one sample id, and the count
    belongs to the sample, so every case bearing it is updated. Reporting the
    number of cases touched rather than the number of rows read is what makes
    that visible instead of surprising.
    """
    from sqlalchemy import select

    from ..db.enums import CaseLifecycle
    from ..db.models import Case

    parsed = parse_cbc(raw)
    report = ApplyReport(
        kind="cbc",
        total_rows=parsed.total_rows,
        accepted_rows=len(parsed.rows),
        errors=list(parsed.errors),
        ignored_columns=parsed.ignored_columns,
    )

    by_sample: dict[str, list] = {}
    if parsed.rows:
        found = session.execute(
            select(Case).where(
                Case.organization_id == organization_id,
                Case.sample_id.in_([r.sample_id for r in parsed.rows]),
            )
        ).scalars().all()
        for case in found:
            by_sample.setdefault(case.sample_id, []).append(case)

    for row in parsed.rows:
        targets = by_sample.get(row.sample_id, [])
        if not targets:
            report.errors.append(
                RowError(
                    row.row,
                    "sample_id",
                    f"образец {row.sample_id} не найден среди кейсов организации",
                )
            )
            continue
        closed = [c for c in targets if c.lifecycle_status == CaseLifecycle.CLOSED]
        if closed:
            # A closed case has been signed off. Changing the laboratory values
            # underneath a decision someone already made is not an import, it
            # is a rewrite of the record they signed.
            report.errors.append(
                RowError(
                    row.row,
                    "sample_id",
                    f"кейс {closed[0].case_id} закрыт: изменить ОАК подписанного "
                    "кейса нельзя",
                )
            )
            continue
        report.affected += len(targets)

    # Atomic: one bad row and the file changes nothing. Half-applied blood
    # counts leave nobody able to say which values are in the system.
    if report.errors or dry_run:
        return report

    for row in parsed.rows:
        for case in by_sample[row.sample_id]:
            for field_name, value in row.values.items():
                setattr(case, f"cbc_{field_name}", value)
    report.applied = True
    return report


def apply_prior_studies(
    session, *, organization_id, user_id, raw: bytes, dry_run: bool
) -> ApplyReport:
    """Create historical results for patients, skipping ones already loaded."""

    from sqlalchemy import select

    from ..db.models import Patient, PriorStudy
    from . import identifiers

    parsed = parse_prior_studies(raw)
    report = ApplyReport(
        kind="prior_studies",
        total_rows=parsed.total_rows,
        accepted_rows=len(parsed.rows),
        errors=list(parsed.errors),
        ignored_columns=parsed.ignored_columns,
    )

    # Validated exactly as an upload validates it: an import is not a way to
    # get identifiers into the system that the intake form would refuse.
    for row in parsed.rows:
        try:
            identifiers.validate_pseudonym(row.patient_pseudonym)
        except identifiers.IdentifierError as error:
            report.errors.append(RowError(row.row, "patient_pseudonym", str(error)))

    if report.errors:
        return report

    # Read-only lookup. `get_or_create_patient` would insert, and a dry run
    # that creates patient rows is not a dry run — the operator would be
    # deciding whether to import a file that had already changed the database.
    known_patients = {
        pseudonym: pid
        for pseudonym, pid in session.execute(
            select(Patient.pseudonym, Patient.id).where(
                Patient.organization_id == organization_id
            )
        ).all()
    }

    existing = {
        (str(pid), _utc(when), source)
        for pid, when, source in session.execute(
            select(
                PriorStudy.patient_id, PriorStudy.collected_at, PriorStudy.source
            ).where(PriorStudy.organization_id == organization_id)
        ).all()
    }

    planned: list = []
    seen_in_file: set[tuple] = set()
    for row in parsed.rows:
        # A pseudonym with no patient yet cannot collide with a stored study,
        # so it is keyed by name until the row is actually written.
        patient_key = str(known_patients.get(row.patient_pseudonym, ""))
        when = _utc(row.collected_at)
        key = (patient_key or f"new:{row.patient_pseudonym}", when, row.source)
        if (patient_key and (patient_key, when, row.source) in existing) or (
            key in seen_in_file
        ):
            report.duplicates += 1
            continue
        seen_in_file.add(key)
        planned.append(row)

    report.affected = len(planned)
    if dry_run:
        return report

    for row in planned:
        patient = identifiers.get_or_create_patient(
            session, organization_id=organization_id, pseudonym=row.patient_pseudonym
        )
        session.flush()  # a patient created just now has no id before this
        session.add(
            PriorStudy(
                organization_id=organization_id,
                patient_id=patient.id,
                imported_by_user_id=user_id,
                collected_at=row.collected_at,
                cbc_hb=row.values.get("hb"),
                cbc_mcv=row.values.get("mcv"),
                cbc_mch=row.values.get("mch"),
                cbc_wbc=row.values.get("wbc"),
                cbc_plt=row.values.get("plt"),
                source=row.source,
                note=row.note,
            )
        )
    report.applied = True
    return report


#: Downloadable starting points. Given to a laboratory so the first attempt
#: succeeds instead of teaching the format through error messages.
CBC_TEMPLATE = (
    "sample_id,hb,mcv,mch,wbc,plt\n"
    "LAB-2026-00001,92,71,24.1,6.1,220\n"
    "LAB-2026-00002,118,84,28.0,5.4,240\n"
)

PRIOR_STUDIES_TEMPLATE = (
    "patient_pseudonym,collected_at,hb,mcv,mch,wbc,plt,source,note\n"
    "PT-8FA2D,2026-04-11,101,74,25.0,6.3,210,ЛИС,плановый контроль\n"
    "PT-8FA2D,2026-01-19,114,79,26.4,6.5,205,ЛИС,\n"
)
