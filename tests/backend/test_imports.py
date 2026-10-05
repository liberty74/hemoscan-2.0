"""Laboratory CSV imports (Stage 8).

The tests that matter are about files a laboratory actually produces, not the
one we would have designed. Excel on a Russian Windows writes CP1251 with `;`
separators and decimal commas, analysers disagree about whether the column is
`hb` or `Гемоглобин`, and none of that is the operator's fault.

The other half is about refusing to guess. A cell that cannot be read must
become an error with a row number, never a silent `None` — a blood count that
imported as "no data" is worse than one that refused to import.
"""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import CaseLifecycle, UserRole  # noqa: E402
from hemoscan_backend.db.models import Case, Patient, PriorStudy  # noqa: E402
from hemoscan_backend.services import imports  # noqa: E402


def make_case(session, organization, user, *, sample_id: str, lifecycle=CaseLifecycle.READY_FOR_REVIEW):
    """A case row with the image columns filled — they are all NOT NULL."""
    patient = Patient(organization_id=organization.id, pseudonym=f"PT-{uuid.uuid4().hex[:5].upper()}")
    session.add(patient)
    session.flush()
    case = Case(
        organization_id=organization.id,
        patient_id=patient.id,
        created_by_user_id=user.id,
        case_id=f"CASE-{uuid.uuid4().hex[:8].upper()}",
        sample_id=sample_id,
        microscope_id="MIC-01",
        lifecycle_status=lifecycle,
        source_image_key="k",
        source_image_sha256="a" * 64,
        source_image_local_path="/tmp/x.png",
        source_image_media_type="image/png",
        source_image_bytes=1024,
    )
    session.add(case)
    session.flush()
    return case


class TestReadingWhatExcelActuallyWrites:
    def test_cp1251_with_semicolons_and_decimal_commas(self):
        """The default output of Excel on a Russian Windows.

        Every one of these three would break a naive reader, and they arrive
        together far more often than the textbook UTF-8 comma form.
        """
        text = "sample_id;Гемоглобин;MCV\nLAB-2026-00001;92,5;71,2\n"
        result = imports.parse_cbc(text.encode("cp1251"))

        assert result.ok, result.errors
        assert result.rows[0].sample_id == "LAB-2026-00001"
        assert result.rows[0].values == {"hb": 92.5, "mcv": 71.2}

    def test_a_utf8_bom_does_not_become_part_of_the_first_column_name(self):
        raw = "﻿sample_id,hb\nLAB-2026-00001,92\n".encode("utf-8")
        result = imports.parse_cbc(raw)

        assert result.ok, result.errors
        assert result.rows[0].sample_id == "LAB-2026-00001"

    def test_utf8_is_tried_before_cp1251(self):
        """CP1251 decodes any byte, so trying it first would mangle UTF-8.

        Nothing would raise — the file would simply import with Cyrillic
        headers turned to mojibake and every column silently ignored.
        """
        raw = "sample_id,Гемоглобин\nLAB-2026-00001,92\n".encode("utf-8")
        assert imports.parse_cbc(raw).rows[0].values == {"hb": 92.0}

    def test_unrecognised_columns_are_reported_not_fatal(self):
        """An analyser exports twenty columns; we want five.

        They are still listed, because a misspelled `hb` looks exactly like a
        column we chose to ignore.
        """
        raw = b"sample_id,hb,RDW,operator\nLAB-2026-00001,92,13.1,ivanov\n"
        result = imports.parse_cbc(raw)

        assert result.ok
        assert set(result.ignored_columns) == {"RDW", "operator"}

    @pytest.mark.parametrize(
        "raw, message",
        [
            (b"", "пуст"),
            (b"operator,shift\nivanov,1\n", "Ни один столбец не распознан"),
            (b"sample_id,hb\n", "нет ни одной строки"),
        ],
    )
    def test_a_file_that_cannot_be_used_says_why(self, raw, message):
        with pytest.raises(imports.ImportRejected, match=message):
            imports.parse_cbc(raw)

    def test_a_trailing_blank_line_is_not_a_row(self):
        result = imports.parse_cbc(b"sample_id,hb\nLAB-2026-00001,92\n\n")
        assert result.total_rows == 1


class TestRefusingToGuess:
    def test_an_unreadable_value_is_an_error_at_the_row_the_user_sees(self):
        """Row 2, because the header is row 1 — as the spreadsheet shows it."""
        result = imports.parse_cbc(b"sample_id,hb\nLAB-2026-00001,---\n")

        assert not result.ok
        assert result.errors[0].row == 2
        assert result.errors[0].column == "hb"

    def test_an_implausible_value_is_caught_as_a_typo_not_a_diagnosis(self):
        """Hb 5000 is a unit error. The message must not read as clinical.

        These bounds exist to catch a misplaced decimal point, and are far
        wider than any reference interval — this module has no business
        deciding whether a patient's value is medically abnormal.
        """
        result = imports.parse_cbc(b"sample_id,hb\nLAB-2026-00001,5000\n")

        assert not result.ok
        assert "правдоподоб" in result.errors[0].message
        # A real, extreme patient still imports.
        assert imports.parse_cbc(b"sample_id,hb\nLAB-2026-00001,245\n").ok

    def test_an_empty_cell_is_absence_not_zero(self):
        """An analyser that did not report MCH leaves it blank."""
        result = imports.parse_cbc(b"sample_id,hb,mch\nLAB-2026-00001,92,\n")

        assert result.ok
        assert result.rows[0].values == {"hb": 92.0}
        assert "mch" not in result.rows[0].values

    def test_a_row_with_no_measurements_at_all_is_refused(self):
        result = imports.parse_cbc(b"sample_id,hb,mch\nLAB-2026-00001,,\n")
        assert not result.ok

    def test_the_same_sample_twice_is_a_contradiction_not_a_last_wins(self):
        raw = b"sample_id,hb\nLAB-2026-00001,92\nLAB-2026-00001,140\n"
        result = imports.parse_cbc(raw)

        assert not result.ok
        assert "уже встречался" in result.errors[0].message

    @pytest.mark.parametrize("value", ["2026-04-11", "11.04.2026"])
    def test_both_date_conventions_are_read(self, value):
        raw = f"patient_pseudonym,collected_at,hb\nPT-8FA2D,{value},101\n".encode()
        result = imports.parse_prior_studies(raw)

        assert result.ok, result.errors
        assert result.rows[0].collected_at.year == 2026

    def test_a_result_collected_in_the_future_is_refused(self):
        ahead = (datetime.now(timezone.utc) + timedelta(days=2)).strftime("%Y-%m-%d")
        raw = f"patient_pseudonym,collected_at,hb\nPT-8FA2D,{ahead},101\n".encode()

        assert "будущем" in imports.parse_prior_studies(raw).errors[0].message


class TestApplyingBloodCounts:
    def test_a_dry_run_changes_nothing(self, session_factory, organization, make_user):
        user = make_user(UserRole.LAB_TECH)
        with session_factory() as db:
            case = make_case(db, organization, user, sample_id="LAB-2026-00001")
            db.commit()
            case_pk = case.id

        raw = b"sample_id,hb\nLAB-2026-00001,92\n"
        with session_factory() as db:
            report = imports.apply_cbc(
                db, organization_id=organization.id, raw=raw, dry_run=True
            )
            db.commit()

        assert report.ok and report.affected == 1 and report.applied is False
        with session_factory() as db:
            assert db.get(Case, case_pk).cbc_hb is None

    def test_applying_writes_the_values(self, session_factory, organization, make_user):
        user = make_user(UserRole.LAB_TECH)
        with session_factory() as db:
            case = make_case(db, organization, user, sample_id="LAB-2026-00001")
            db.commit()
            case_pk = case.id

        with session_factory() as db:
            report = imports.apply_cbc(
                db,
                organization_id=organization.id,
                raw=b"sample_id,hb,plt\nLAB-2026-00001,92,220\n",
                dry_run=False,
            )
            db.commit()

        assert report.applied and report.affected == 1
        with session_factory() as db:
            stored = db.get(Case, case_pk)
            assert stored.cbc_hb == 92.0
            assert stored.cbc_plt == 220.0

    def test_one_bad_row_stops_the_whole_file(
        self, session_factory, organization, make_user
    ):
        """Atomic on purpose.

        Half-applied blood counts leave a laboratory unable to say which values
        are in the system, and "run it again and see" is not an acceptable
        answer about a patient's haemoglobin.
        """
        user = make_user(UserRole.LAB_TECH)
        with session_factory() as db:
            case = make_case(db, organization, user, sample_id="LAB-2026-00001")
            db.commit()
            case_pk = case.id

        raw = b"sample_id,hb\nLAB-2026-00001,92\nLAB-2026-09999,118\n"
        with session_factory() as db:
            report = imports.apply_cbc(
                db, organization_id=organization.id, raw=raw, dry_run=False
            )
            db.commit()

        assert not report.ok and not report.applied
        assert "не найден" in report.errors[0].message
        with session_factory() as db:
            assert db.get(Case, case_pk).cbc_hb is None

    def test_a_closed_case_cannot_have_its_values_rewritten(
        self, session_factory, organization, make_user
    ):
        """Someone signed that case off against the values it had."""
        user = make_user(UserRole.LAB_TECH)
        with session_factory() as db:
            make_case(
                db,
                organization,
                user,
                sample_id="LAB-2026-00001",
                lifecycle=CaseLifecycle.CLOSED,
            )
            db.commit()

        with session_factory() as db:
            report = imports.apply_cbc(
                db,
                organization_id=organization.id,
                raw=b"sample_id,hb\nLAB-2026-00001,92\n",
                dry_run=False,
            )

        assert not report.ok
        assert "закрыт" in report.errors[0].message

    def test_a_sample_photographed_twice_updates_both_cases(
        self, session_factory, organization, make_user
    ):
        """The count belongs to the sample, not to one photograph of it."""
        user = make_user(UserRole.LAB_TECH)
        with session_factory() as db:
            make_case(db, organization, user, sample_id="LAB-2026-00001")
            make_case(db, organization, user, sample_id="LAB-2026-00001")
            db.commit()

        with session_factory() as db:
            report = imports.apply_cbc(
                db,
                organization_id=organization.id,
                raw=b"sample_id,hb\nLAB-2026-00001,92\n",
                dry_run=False,
            )
            db.commit()

        # Two cases from one row: reported as cases touched, not rows read.
        assert report.affected == 2


class TestApplyingPriorStudies:
    def _raw(self, pseudonym="PT-8FA2D", date="2026-04-11") -> bytes:
        return (
            f"patient_pseudonym,collected_at,hb,mcv,source\n"
            f"{pseudonym},{date},101,74,ЛИС\n"
        ).encode()

    def test_a_dry_run_does_not_create_the_patient(
        self, session_factory, organization, make_user
    ):
        """A dry run that writes is not a dry run.

        `get_or_create_patient` inserts, so calling it while previewing would
        leave the operator deciding whether to import a file that had already
        changed the database.
        """
        user = make_user(UserRole.LAB_TECH)
        with session_factory() as db:
            report = imports.apply_prior_studies(
                db,
                organization_id=organization.id,
                user_id=user.id,
                raw=self._raw(),
                dry_run=True,
            )
            db.commit()

        assert report.ok and report.affected == 1 and not report.applied
        with session_factory() as db:
            assert db.query(Patient).filter_by(pseudonym="PT-8FA2D").count() == 0
            assert db.query(PriorStudy).count() == 0

    def test_applying_creates_the_study(self, session_factory, organization, make_user):
        user = make_user(UserRole.LAB_TECH)
        with session_factory() as db:
            report = imports.apply_prior_studies(
                db,
                organization_id=organization.id,
                user_id=user.id,
                raw=self._raw(),
                dry_run=False,
            )
            db.commit()

        assert report.applied and report.affected == 1
        with session_factory() as db:
            study = db.query(PriorStudy).one()
            assert study.cbc_hb == 101.0
            assert study.source == "ЛИС"

    def test_importing_the_same_export_twice_does_not_double_the_history(
        self, session_factory, organization, make_user
    ):
        """Re-uploading a file is routine; doubling every point is not."""
        user = make_user(UserRole.LAB_TECH)
        for _ in range(2):
            with session_factory() as db:
                report = imports.apply_prior_studies(
                    db,
                    organization_id=organization.id,
                    user_id=user.id,
                    raw=self._raw(),
                    dry_run=False,
                )
                db.commit()

        assert report.duplicates == 1 and report.affected == 0
        with session_factory() as db:
            assert db.query(PriorStudy).count() == 1

    def test_an_import_cannot_smuggle_in_a_pseudonym_intake_would_refuse(
        self, session_factory, organization, make_user
    ):
        """The same identifier rules as the upload form.

        Otherwise the CSV becomes the way a patient name reaches the database.
        """
        user = make_user(UserRole.LAB_TECH)
        with session_factory() as db:
            report = imports.apply_prior_studies(
                db,
                organization_id=organization.id,
                user_id=user.id,
                raw=self._raw(pseudonym="Иванов Иван"),
                dry_run=False,
            )

        assert not report.ok
        assert report.errors[0].column == "patient_pseudonym"


class TestImportEndpoints:
    def test_importing_is_laboratory_work_not_administration(
        self, client, auth_headers
    ):
        """An admin manages accounts and never writes clinical values."""
        for role in (UserRole.ADMIN, UserRole.AUDITOR, UserRole.ML_ENGINEER):
            response = client.post(
                "/api/imports/cbc",
                files={"file": ("cbc.csv", b"sample_id,hb\nX,92\n", "text/csv")},
                headers=auth_headers(role, email=f"{role.value}-import@lab.test"),
            )
            assert response.status_code == 403, role

    def test_a_technician_may_import(self, client, auth_headers, organization):
        response = client.post(
            "/api/imports/cbc?dry_run=true",
            files={"file": ("cbc.csv", b"sample_id,hb\nLAB-2026-00001,92\n", "text/csv")},
            headers=auth_headers(UserRole.LAB_TECH),
        )
        assert response.status_code == 200
        # No such case, so the preview reports it rather than writing anything.
        assert response.json()["ok"] is False

    def test_the_template_opens_in_excel_without_mojibake(self, client, auth_headers):
        """Without a BOM Excel reads UTF-8 as CP1251 and mangles the headers."""
        response = client.get(
            "/api/imports/templates/prior-studies",
            headers=auth_headers(UserRole.LAB_TECH),
        )
        assert response.status_code == 200
        assert response.content.startswith(b"\xef\xbb\xbf")

    def test_an_oversized_file_is_refused_before_it_is_parsed(
        self, client, auth_headers
    ):
        huge = b"sample_id,hb\n" + b"LAB-2026-00001,92\n" * 400_000
        response = client.post(
            "/api/imports/cbc",
            files={"file": ("cbc.csv", huge, "text/csv")},
            headers=auth_headers(UserRole.LAB_TECH),
        )
        assert response.status_code == 413


class TestImportedHistoryIsNeverMistakenForAnalysis:
    def test_the_timeline_marks_an_imported_result_as_unanalysed(
        self, client, auth_headers, session_factory, organization, make_user, completed_case
    ):
        """It has no smear, so it must carry no colour and no cell counts."""
        case, _analysis, _revision = completed_case()
        with session_factory() as db:
            stored = db.get(Case, case.id)
            db.add(
                PriorStudy(
                    organization_id=organization.id,
                    patient_id=stored.patient_id,
                    imported_by_user_id=stored.created_by_user_id,
                    collected_at=datetime(2026, 1, 5, tzinfo=timezone.utc),
                    cbc_hb=114.0,
                    source="ЛИС",
                    note="",
                )
            )
            db.commit()
            pseudonym = db.get(Patient, stored.patient_id).pseudonym

        response = client.get(
            f"/api/analytics/patient-timeline?pseudonym={pseudonym}",
            headers=auth_headers(UserRole.HEMATOLOGIST),
        )
        assert response.status_code == 200
        points = response.json()["points"]

        imported = [p for p in points if p["kind"] == "prior_study"]
        assert len(imported) == 1
        assert imported[0]["case_id"] is None
        assert imported[0]["status"] is None
        assert imported[0]["oval_pct"] is None
        assert imported[0]["hb"] == 114.0
        # Merged into one chronological series, not appended as a block.
        assert [p["date"] for p in points] == sorted(p["date"] for p in points)

    def test_a_patient_known_only_from_imports_appears_in_the_timeline(
        self, client, auth_headers, session_factory, organization, make_user
    ):
        """Roadmap issue #4: an import-only patient used to be invisible."""
        importer = make_user(UserRole.LAB_TECH, email="importer@lab.test")
        with session_factory() as db:
            patient = Patient(organization_id=organization.id, pseudonym="PT-IMPORT")
            db.add(patient)
            db.flush()
            db.add(
                PriorStudy(
                    organization_id=organization.id,
                    patient_id=patient.id,
                    imported_by_user_id=importer.id,
                    collected_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
                    cbc_hb=101.0,
                    source="ЛИС",
                    note="",
                )
            )
            db.commit()

        doctor = client.get("/api/analytics/patient-timeline", headers=auth_headers(UserRole.HEMATOLOGIST))
        assert doctor.status_code == 200
        body = doctor.json()
        assert "PT-IMPORT" in body["available"]
        chosen = client.get(
            "/api/analytics/patient-timeline?pseudonym=PT-IMPORT",
            headers=auth_headers(UserRole.HEMATOLOGIST, email="doc2@lab.test"),
        ).json()
        assert [p["kind"] for p in chosen["points"]] == ["prior_study"]
        assert chosen["points"][0]["status"] is None

    def test_the_history_agent_is_told_which_points_were_analysed(self):
        """An agent that could not tell them apart would describe a trend in
        examinations that never happened."""
        from hemoscan_backend.council import facts as facts_mod

        sheet = facts_mod.history_facts(
            {},
            [
                {"kind": "case", "case_id": "CASE-1", "status": "Green", "hb": 120},
                {"kind": "prior_study", "case_id": None, "status": None, "hb": 101},
            ],
        )
        rendered = sheet.render()

        assert "h.1.kind" in sheet.ids() and "h.2.kind" in sheet.ids()
        assert "мазок проанализирован HemoScan" in rendered
        assert "мазок не анализировался" in rendered
