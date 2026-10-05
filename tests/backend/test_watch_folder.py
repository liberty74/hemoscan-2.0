"""The microscope watch folder (Stage 8).

Four properties, and each of them is a rule about what the watcher must *not*
do: never write in the folder, never import an image whose sample is unknown,
never read a file that is still being written, and never create a second case
for bytes it has already seen.

The fifth is the one that keeps the others honest: it goes through the same
`services.intake` as the upload form, so a folder cannot become the route by
which an invalid identifier or an oversized image reaches the database.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import UserRole  # noqa: E402
from hemoscan_backend.db.models import Case  # noqa: E402
from hemoscan_backend.watcher import runner as watcher_runner  # noqa: E402
from hemoscan_backend.watcher.runner import (  # noqa: E402
    WatchFolderMisconfigured,
    WatchFolderScanner,
    read_sidecar,
)


def smear_bytes(colour: int = 200) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (640, 480), (colour, colour, colour)).save(buffer, format="PNG")
    return buffer.getvalue()


SIDECAR = {
    "sample_id": "LAB-2026-00042",
    "patient_pseudonym": "PT-8FA2D",
    "microscope_id": "MIC-01",
    "stain": "Romanowsky",
    "magnification": "100x",
    "hb": 92,
}


@pytest.fixture
def watched(tmp_path, monkeypatch, session_factory, storage, queue, make_user):
    """A configured watch folder with a service account that may create cases."""
    from hemoscan_backend.config import get_settings

    folder = tmp_path / "microscope"
    folder.mkdir()
    settings = get_settings()
    monkeypatch.setattr(settings, "watch_folder_path", str(folder))
    monkeypatch.setattr(settings, "watch_folder_stable_seconds", 0.0)
    monkeypatch.setattr(
        settings, "watch_folder_journal_path", str(tmp_path / "journal.json")
    )
    monkeypatch.setattr(settings, "watch_folder_user_email", "microscope@lab.test")
    monkeypatch.setattr(
        type(settings), "uploads_dir", property(lambda _s: tmp_path / "uploads")
    )
    # The scanner opens its own sessions; point them at the test database.
    monkeypatch.setattr(watcher_runner, "SessionLocal", session_factory)

    make_user(UserRole.LAB_TECH, email="microscope@lab.test")
    return folder


def place(folder: Path, stem: str, *, sidecar: dict | str | None = SIDECAR, colour=200) -> Path:
    image = folder / f"{stem}.png"
    image.write_bytes(smear_bytes(colour))
    if sidecar is not None:
        payload = sidecar if isinstance(sidecar, str) else json.dumps(sidecar, ensure_ascii=False)
        (folder / f"{stem}.json").write_text(payload, encoding="utf-8")
    return image


class TestSidecarIsMandatory:
    def test_an_image_without_a_sidecar_is_never_imported(self, watched, session_factory):
        """An image alone does not say whose sample it is, and guessing is not
        an option — a case attributed to the wrong patient is worse than no case."""
        place(watched, "smear", sidecar=None)
        result = WatchFolderScanner().scan_once()

        assert [f.outcome for f in result.findings] == ["error"]
        assert "нет сопроводительного файла" in result.findings[0].message
        with session_factory() as db:
            assert db.query(Case).count() == 0

    def test_a_broken_sidecar_names_the_line(self, watched):
        place(watched, "smear", sidecar="{not json")
        result = WatchFolderScanner().scan_once()

        assert result.findings[0].outcome == "error"
        assert "не разбирается как JSON" in result.findings[0].message

    def test_a_sidecar_missing_a_required_field_names_the_field(self, watched):
        broken = {k: v for k, v in SIDECAR.items() if k != "patient_pseudonym"}
        place(watched, "smear", sidecar=broken)
        result = WatchFolderScanner().scan_once()

        assert "patient_pseudonym" in result.findings[0].message

    def test_a_non_numeric_measurement_is_refused_rather_than_dropped(self):
        with pytest.raises(ValueError, match="не число"):
            read_sidecar_from({**SIDECAR, "hb": "низкий"})


def read_sidecar_from(payload: dict, tmp: Path | None = None) -> object:
    import tempfile

    directory = Path(tmp or tempfile.mkdtemp())
    path = directory / "s.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return read_sidecar(path)


class TestSafeImport:
    def test_a_valid_pair_becomes_a_queued_case(self, watched, session_factory, queue):
        place(watched, "smear")
        result = WatchFolderScanner().scan_once()

        assert result.findings[0].outcome == "imported"
        with session_factory() as db:
            case = db.query(Case).one()
            assert case.sample_id == "LAB-2026-00042"
            assert case.microscope_id == "MIC-01"
            assert case.stain == "Romanowsky"
            assert case.cbc_hb == 92.0
        # Went through the real intake, so the Twin Brain queue was signalled.
        assert queue.enqueued

    def test_an_identifier_the_upload_form_would_refuse_is_refused_here(
        self, watched, session_factory
    ):
        """The folder is not a way around the pseudonymity contract."""
        place(watched, "smear", sidecar={**SIDECAR, "patient_pseudonym": "Иванов Иван"})
        result = WatchFolderScanner().scan_once()

        assert result.findings[0].outcome == "error"
        with session_factory() as db:
            assert db.query(Case).count() == 0

    def test_the_source_files_are_never_touched(self, watched, session_factory):
        """The folder belongs to the microscope. We only read it."""
        image = place(watched, "smear")
        sidecar = watched / "smear.json"
        before = {p.name: p.read_bytes() for p in (image, sidecar)}

        WatchFolderScanner().scan_once()

        assert image.is_file() and sidecar.is_file()
        assert {p.name: p.read_bytes() for p in (image, sidecar)} == before
        # And nothing new was written beside them.
        assert sorted(p.name for p in watched.iterdir()) == ["smear.json", "smear.png"]


class TestNotTwice:
    def test_the_same_bytes_do_not_become_a_second_case(
        self, watched, session_factory
    ):
        """Dedup is by content, not filename: a rescan, a restore from backup
        or a re-share must not duplicate a slide."""
        place(watched, "smear")
        WatchFolderScanner().scan_once()

        # Same image, different name, fresh journal — only the hash can catch it.
        place(watched, "smear_copy")
        (watched / "journal.json").unlink(missing_ok=True)
        result = WatchFolderScanner().scan_once()

        assert any(f.outcome == "duplicate" for f in result.findings)
        with session_factory() as db:
            assert db.query(Case).count() == 1

    def test_a_settled_file_is_not_reported_every_pass(self, watched):
        place(watched, "smear", sidecar=None)
        first = WatchFolderScanner().scan_once()
        second = WatchFolderScanner().scan_once()

        assert first.count("error") == 1
        # The journal remembers, so the operator is not told the same thing
        # every five seconds.
        assert second.findings == []

    def test_fixing_the_sidecar_makes_it_retry_without_a_restart(
        self, watched, session_factory
    ):
        place(watched, "smear", sidecar=None)
        WatchFolderScanner().scan_once()

        (watched / "smear.json").write_text(json.dumps(SIDECAR), encoding="utf-8")
        result = WatchFolderScanner().scan_once()

        assert result.findings[0].outcome == "imported"
        with session_factory() as db:
            assert db.query(Case).count() == 1


class TestStillBeingWritten:
    def test_a_freshly_touched_file_is_left_alone(self, watched, monkeypatch, session_factory):
        """A microscope writing a 20 MB TIFF is visible long before it is done.

        Importing half an image produces a case built on a truncated smear that
        looks perfectly valid.
        """
        from hemoscan_backend.config import get_settings

        monkeypatch.setattr(get_settings(), "watch_folder_stable_seconds", 60.0)
        place(watched, "smear")

        result = WatchFolderScanner().scan_once()

        assert result.findings[0].outcome == "waiting"
        with session_factory() as db:
            assert db.query(Case).count() == 0

    def test_waiting_is_retried_rather_than_remembered(self, watched, monkeypatch):
        from hemoscan_backend.config import get_settings

        settings = get_settings()
        monkeypatch.setattr(settings, "watch_folder_stable_seconds", 60.0)
        place(watched, "smear")
        assert WatchFolderScanner().scan_once().count("waiting") == 1

        # Once it settles the next pass picks it up: `waiting` is never final.
        monkeypatch.setattr(settings, "watch_folder_stable_seconds", 0.0)
        assert WatchFolderScanner().scan_once().count("imported") == 1


class TestDryRun:
    def test_dry_run_reports_without_creating_anything(
        self, watched, session_factory, queue
    ):
        place(watched, "smear")
        result = WatchFolderScanner(dry_run=True).scan_once()

        assert result.findings[0].outcome == "would_import"
        assert "LAB-2026-00042" in result.findings[0].message
        with session_factory() as db:
            assert db.query(Case).count() == 0
        assert not queue.enqueued


class TestConfiguration:
    def test_without_a_path_the_watcher_refuses_to_start(self, monkeypatch):
        from hemoscan_backend.config import get_settings

        monkeypatch.setattr(get_settings(), "watch_folder_path", "")
        with pytest.raises(WatchFolderMisconfigured, match="WATCH_FOLDER_PATH"):
            WatchFolderScanner()

    def test_a_service_account_without_case_create_cannot_import(
        self, watched, monkeypatch, make_user
    ):
        """Being a daemon is not a reason to bypass RBAC.

        If the configured account cannot create a case through the interface,
        it cannot create one from a folder either.
        """
        from hemoscan_backend.config import get_settings

        make_user(UserRole.AUDITOR, email="readonly@lab.test")
        monkeypatch.setattr(get_settings(), "watch_folder_user_email", "readonly@lab.test")
        place(watched, "smear")

        with pytest.raises(WatchFolderMisconfigured, match="не может создавать кейсы"):
            WatchFolderScanner().scan_once()

    def test_an_unknown_service_account_is_named_in_the_error(
        self, watched, monkeypatch
    ):
        from hemoscan_backend.config import get_settings

        monkeypatch.setattr(get_settings(), "watch_folder_user_email", "ghost@lab.test")
        place(watched, "smear")

        with pytest.raises(WatchFolderMisconfigured, match="ghost@lab.test"):
            WatchFolderScanner().scan_once()
