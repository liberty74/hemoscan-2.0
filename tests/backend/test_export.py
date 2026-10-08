"""Downloading a case as a file (Stage 8).

The property under test is that an export is an *archive*, not a second
opinion: it is rendered from the sealed bundle, it re-runs nothing, and what it
shows is what the case screen showed. The rest is access control — a file that
leaves HemoVault has left it for good.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import UserRole  # noqa: E402
from hemoscan_backend.services import exporting  # noqa: E402


class TestBundleDownload:
    def test_the_file_is_the_sealed_bundle_and_names_its_hash(
        self, client, auth_headers, completed_case
    ):
        completed_case()
        response = client.get(
            "/api/cases/CASE-2026-000001/export/bundle.json",
            headers=auth_headers(UserRole.HEMATOLOGIST),
        )

        assert response.status_code == 200
        assert "attachment" in response.headers["content-disposition"]
        # The hash travels with the file, so a copy on a memory stick can still
        # be checked against HemoVault.
        assert response.headers["x-hemoscan-bundle-sha256"] == "a" * 64
        assert json.loads(response.content)["case_id"] == "CASE-2026-000001"

    def test_a_download_is_audited(self, client, auth_headers, completed_case):
        """A case leaving the vault is exactly what an auditor needs recorded."""
        completed_case()
        client.get(
            "/api/cases/CASE-2026-000001/export/bundle.json",
            headers=auth_headers(UserRole.HEMATOLOGIST),
        )

        audit = client.get(
            "/api/audit?entity_id=CASE-2026-000001",
            headers=auth_headers(UserRole.AUDITOR, email="auditor-export@lab.test"),
        )
        assert audit.status_code == 200
        exports = [e for e in audit.json()["items"] if e["action"] == "case_exported"]
        assert exports and exports[0]["payload"]["format"] == "json"

    def test_a_case_with_no_sealed_bundle_says_so(
        self, client, auth_headers, session_factory, organization, make_user
    ):
        """Nothing to archive yet is not the same as nothing there."""
        from test_imports import make_case

        user = make_user(UserRole.LAB_TECH, email="nobundle@lab.test")
        with session_factory() as db:
            case = make_case(db, organization, user, sample_id="LAB-2026-07777")
            db.commit()
            case_id = case.case_id

        response = client.get(
            f"/api/cases/{case_id}/export/bundle.json",
            headers=auth_headers(UserRole.HEMATOLOGIST),
        )
        assert response.status_code == 404
        assert "Case Bundle" in response.json()["detail"]

    def test_a_case_the_role_cannot_see_is_not_downloadable(
        self, client, auth_headers, completed_case, make_user
    ):
        """404, not 403 — an invisible case must stay indistinguishable."""
        owner = make_user(UserRole.LAB_TECH, email="owner-export@lab.test")
        completed_case(owner=owner)

        response = client.get(
            "/api/cases/CASE-2026-000001/export/bundle.json",
            headers=auth_headers(UserRole.LAB_TECH, email="other-tech@lab.test"),
        )
        assert response.status_code == 404


class TestReportDownload:
    def test_the_report_renders_the_sealed_evidence(
        self, client, auth_headers, completed_case
    ):
        completed_case()
        response = client.get(
            "/api/cases/CASE-2026-000001/export/report.html",
            headers=auth_headers(UserRole.HEMATOLOGIST),
        )

        assert response.status_code == 200
        body = response.text
        assert "CASE-2026-000001" in body
        # The claim boundary travels with the document.
        assert "Research / Clinical Decision Support Use Only" in body
        # `inline`, because the PDF is made by opening this and printing it.
        assert "inline" in response.headers["content-disposition"]

    def test_a_role_that_may_not_open_an_image_is_not_handed_one_in_a_document(
        self, client, auth_headers, completed_case
    ):
        """The ML engineer reads bundles but never identifiable material.

        The report embeds crops, so wrapping them in HTML must not become the
        way around `artifact:read`.
        """
        completed_case()
        headers = auth_headers(UserRole.ML_ENGINEER, email="ml-export@lab.test")

        report = client.get(
            "/api/cases/CASE-2026-000001/export/report.html", headers=headers
        )
        assert report.status_code == 403

        # The bundle itself stays available: it carries no pixels.
        bundle = client.get(
            "/api/cases/CASE-2026-000001/export/bundle.json", headers=headers
        )
        assert bundle.status_code == 200


class TestReportRendering:
    """The renderer alone, with no storage and no HTTP."""

    def _bundle(self, **overrides) -> dict:
        bundle = {
            "case_id": "CASE-2026-000001",
            "sample_id": "LAB-2026-00001",
            "patient_pseudonym": "PT-8FA2D",
            "bundle_revision": 1,
            "integrity": {"bundle_content_sha256": "a" * 64},
            "consensus_summary": {
                "status": "Red",
                "manual_review_required": True,
                "reasons": [
                    {"code": "TB_ALL_LIKE", "severity": "critical", "message": "ALL-like."}
                ],
            },
            "quality_summary": {"cell_counts": {"RBC": 20, "WBC": 1}, "warnings": []},
            "cells_analysis": [
                {
                    "display_id": "#001",
                    "cell_id": "CELL-1",
                    "canonical_type": "WBC",
                    "canonical_bbox_xyxy": [1, 2, 3, 4],
                    "crop_artifact_id": "ART-CROP-1",
                    "fused_cell_status": "candidate",
                    "review_required": True,
                    "expert_assessments": [
                        {
                            "expert_role": "leukemia",
                            "brain_id": "pytorch_brain",
                            "decision": "candidate",
                            "positive_class": "ALL",
                            "scores": {"ALL": 0.91},
                        }
                    ],
                }
            ],
            "artifacts": [
                {
                    "artifact_id": "ART-CROP-1",
                    "kind": "cell_crop",
                    "relative_path": "artifacts/crops/1.png",
                    "media_type": "image/png",
                }
            ],
            "model_runs": [],
        }
        bundle.update(overrides)
        return bundle

    def test_an_unreachable_artifact_leaves_a_labelled_gap_not_a_crash(self):
        """A storage outage costs the pictures, not the evidence.

        The figures are in the bundle and are still true; dropping the row
        would remove evidence because a thumbnail was missing.
        """
        html = exporting.build_html_report(
            self._bundle(), fetch_artifact=lambda _path: None
        )

        assert "изображение недоступно" in html
        assert "#001" in html and "0.910" in html

    def test_hostile_text_in_a_bundle_cannot_become_markup(self):
        """Bundle fields are data, and one of them is operator-supplied.

        `sample_id` is validated at intake, but a renderer that trusts its
        input is one schema change away from an export that runs script when a
        clinician opens it.
        """
        html = exporting.build_html_report(
            self._bundle(sample_id="<script>alert(1)</script>"),
            fetch_artifact=lambda _path: None,
        )

        assert "<script>alert(1)</script>" not in html
        assert "&lt;script&gt;" in html

    def test_a_crop_is_embedded_so_the_file_stands_alone(self):
        png = b"\x89PNG\r\n\x1a\n" + b"0" * 32
        html = exporting.build_html_report(
            self._bundle(), fetch_artifact=lambda _path: (png, "image/png")
        )

        # A data: URI, so the report survives being emailed with nothing else.
        assert "data:image/png;base64," in html
        assert "http://" not in html

    def test_the_report_states_it_did_not_re_run_anything(self):
        """The one sentence that makes it an archive rather than a new opinion."""
        html = exporting.build_html_report(
            self._bundle(), fetch_artifact=lambda _path: None
        )
        assert "без повторного запуска моделей" in html

    def test_the_report_carries_sampling_precision(self):
        """A printed report must say how far its shares can be trusted."""
        html = exporting.build_html_report(
            self._bundle(), fetch_artifact=lambda _path: None
        )
        assert "Точность выборки" in html
        assert "95 % интервал" in html
        # Sampling only: the report states the limitation, not just the number.
        assert "выборочную погрешность" in html

    def test_the_report_carries_the_trust_layer(self):
        """Ambiguous Keras calls are counted, and the status is said to be unchanged."""
        from hemoscan.trust.bundle import conformal_set, load_calibration

        # A P(all) inside both leukemia thresholds under the current calibration
        # (the band moves whenever #12 is retrained, so it is asked, not fixed).
        calibration = load_calibration()
        p = next(k / 1000 for k in range(1, 1000) if len(conformal_set(
            calibration, "leukemia", {"all": k / 1000, "hem": 1 - k / 1000}, calibration["default_alpha"])["labels"]) == 2)
        bundle = self._bundle()
        bundle["cells_analysis"][0]["expert_assessments"].append(
            {
                "brain_id": "keras_brain",
                "expert_role": "leukemia",
                "state": "completed",
                "scores": {"all": p, "hem": 1 - p},
            }
        )
        html = exporting.build_html_report(bundle, fetch_artifact=lambda _path: None)
        assert "Уверенность ИИ · Trust Layer" in html
        assert "<td>ALL-like сигнал</td><td class='mono'>1</td><td class='mono'>1</td>" in html
        assert "Статус кейса этим разделом не меняется" in html

    def test_the_report_carries_an_image_passport_for_the_source(self):
        import io

        from PIL import Image, ImageDraw

        image = Image.new("RGB", (640, 480), (226, 221, 214))
        draw = ImageDraw.Draw(image)
        for x in range(40, 600, 60):
            for y in range(40, 440, 60):
                draw.ellipse((x - 18, y - 18, x + 18, y + 18), fill=(204, 138, 150))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        bundle = self._bundle()
        bundle["artifacts"].append(
            {
                "artifact_id": "ART-SOURCE-IMAGE",
                "kind": "source_image",
                "relative_path": "artifacts/input/source_image.png",
                "media_type": "image/png",
            }
        )
        html = exporting.build_html_report(
            bundle,
            fetch_artifact=lambda path: (buffer.getvalue(), "image/png")
            if path.endswith("source_image.png")
            else None,
        )
        assert "Паспорт снимка" in html
        assert "Снимок пригоден для анализа" in html

    def test_a_missing_source_image_leaves_the_passport_labelled(self):
        html = exporting.build_html_report(
            self._bundle(), fetch_artifact=lambda _path: None
        )
        assert "паспорт не рассчитан" in html
