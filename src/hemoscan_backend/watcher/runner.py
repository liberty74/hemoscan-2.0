"""Watching a microscope's output folder (Stage 8).

A digital microscope drops images into a directory. This turns them into cases
— through exactly the same intake the upload form uses, so a folder can never
become the route by which an oversized image, an invalid sample id or a
patient's name enters the database.

Four rules shape everything here:

**The folder is read-only to us.** Nothing is deleted, moved or renamed, and
no marker files are written beside the images. A shared drive belongs to the
microscope and to whoever else reads it; a watcher that tidies up is a watcher
that one day deletes a slide nobody had exported yet. State lives in a journal
outside the directory.

**No sidecar, no case.** An image alone does not say which sample it is or
which patient it belongs to, and there is no safe way to guess. `smear.jpg`
is imported only alongside `smear.json`; without it the file is reported and
left where it lies.

**A file is read only once it has stopped changing.** A microscope writing a
20 MB TIFF over a network share is visible in the directory long before it is
complete, and importing half an image produces a case built on a truncated
smear that looks perfectly valid.

**The same bytes are one case.** Dedup is by SHA-256 against the cases already
in the organisation, not by filename — a folder that is rescanned, restored
from backup or re-shared must not produce duplicate cases for one slide.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db.base import SessionLocal
from ..db.enums import ActorType
from ..db.models import User
from ..security import Permission, has_permission
from ..services import identifiers, intake, uploads

logger = logging.getLogger(__name__)

#: Image suffixes the intake accepts. Derived from the configured media types
#: so the folder and the upload form never disagree about what a smear is.
_SUFFIX_BY_TYPE = {
    "image/jpeg": (".jpg", ".jpeg"),
    "image/png": (".png",),
    "image/tiff": (".tif", ".tiff"),
}

#: Sidecar keys. The first three are required — without them the image cannot
#: be attributed to a sample, a patient or an instrument.
REQUIRED_KEYS = ("sample_id", "patient_pseudonym", "microscope_id")
OPTIONAL_KEYS = ("stain", "magnification", "hb", "mcv", "mch", "wbc", "plt")


class WatchFolderMisconfigured(RuntimeError):
    """The watcher cannot start: no path, or no usable service account."""


@dataclass(frozen=True)
class Finding:
    """What the watcher decided about one image, and why."""

    path: Path
    #: imported | would_import | duplicate | waiting | error
    outcome: str
    message: str
    case_id: str | None = None
    sha256: str = ""

    def as_dict(self) -> dict:
        return {
            "path": str(self.path),
            "outcome": self.outcome,
            "message": self.message,
            "case_id": self.case_id,
            "sha256": self.sha256,
        }


@dataclass
class ScanResult:
    findings: list[Finding] = field(default_factory=list)

    def count(self, outcome: str) -> int:
        return sum(1 for f in self.findings if f.outcome == outcome)

    def summary(self) -> str:
        return (
            f"импортировано {self.count('imported') + self.count('would_import')}, "
            f"дубликатов {self.count('duplicate')}, "
            f"ждём дозаписи {self.count('waiting')}, "
            f"ошибок {self.count('error')}"
        )


class Journal:
    """What the watcher already reported on, so it does not repeat itself.

    Kept outside the watched folder. Retried automatically when the image or
    its sidecar changes on disk — which is what makes "fix the sidecar and it
    imports" true without anyone restarting the process.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: dict[str, dict[str, Any]] = {}
        if path.is_file():
            try:
                self.entries = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as error:
                # A corrupt journal must not stop the folder from being read.
                # Losing it costs one round of duplicate log lines; the SHA-256
                # check still prevents duplicate cases.
                logger.warning("Журнал %s нечитаем (%s), начинаем заново.", path, error)
                self.entries = {}

    def stamp(self, image: Path, sidecar: Path | None) -> dict[str, Any]:
        """The fingerprint that decides whether this is the same situation."""
        try:
            image_stat = image.stat()
        except OSError:
            return {}
        return {
            "size": image_stat.st_size,
            "mtime": round(image_stat.st_mtime, 3),
            "sidecar_mtime": (
                round(sidecar.stat().st_mtime, 3)
                if sidecar is not None and sidecar.is_file()
                else None
            ),
        }

    def already_settled(self, image: Path, stamp: dict[str, Any]) -> bool:
        """True when this exact file was already dealt with.

        `waiting` is never settled — it means the file was still being written,
        and the whole point is to come back to it.
        """
        entry = self.entries.get(str(image))
        if not entry or entry.get("outcome") == "waiting":
            return False
        return all(entry.get(key) == value for key, value in stamp.items())

    def record(self, image: Path, stamp: dict[str, Any], finding: Finding) -> None:
        self.entries[str(image)] = {
            **stamp,
            "outcome": finding.outcome,
            "message": finding.message,
            "case_id": finding.case_id,
            "sha256": finding.sha256,
            "at": datetime.now(timezone.utc).isoformat(),
        }

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Written via a temporary file: a half-written journal read on the
            # next start would look corrupt and lose every "already imported".
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(self.entries, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            temporary.replace(self.path)
        except OSError as error:
            logger.warning("Не удалось сохранить журнал %s: %s", self.path, error)


def read_sidecar(path: Path) -> intake.SmearContext:
    """Turn `smear.json` into a validated intake context.

    Raises ValueError with a message an operator can act on: they are looking
    at the file, and "invalid input" tells them nothing about which line to fix.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path.name}: не разбирается как JSON ({error.msg}, строка {error.lineno})") from error
    except OSError as error:
        raise ValueError(f"{path.name}: не читается ({error})") from error

    if not isinstance(raw, dict):
        raise ValueError(f"{path.name}: ожидается JSON-объект, а не {type(raw).__name__}")

    missing = [key for key in REQUIRED_KEYS if not str(raw.get(key) or "").strip()]
    if missing:
        raise ValueError(f"{path.name}: не заполнены обязательные поля: {', '.join(missing)}")

    numbers: dict[str, float | None] = {}
    for key in ("hb", "mcv", "mch", "wbc", "plt"):
        value = raw.get(key)
        if value in (None, ""):
            numbers[key] = None
            continue
        try:
            numbers[key] = float(str(value).replace(",", "."))
        except (TypeError, ValueError):
            raise ValueError(f"{path.name}: поле {key} = {value!r} не число") from None

    return intake.SmearContext(
        sample_id=str(raw["sample_id"]).strip(),
        patient_pseudonym=str(raw["patient_pseudonym"]).strip(),
        microscope_id=str(raw["microscope_id"]).strip(),
        stain=(str(raw["stain"]).strip() if raw.get("stain") else None),
        magnification=(str(raw["magnification"]).strip() if raw.get("magnification") else None),
        **numbers,
    )


class WatchFolderScanner:
    """One folder, scanned repeatedly, never written to."""

    def __init__(self, *, dry_run: bool = False) -> None:
        self.settings = get_settings()
        self.dry_run = dry_run
        self._stop = threading.Event()

        directory = self.settings.watch_folder_dir
        if directory is None:
            raise WatchFolderMisconfigured(
                "Не задан HEMOSCAN_WATCH_FOLDER_PATH — следить не за чем."
            )
        self.directory = directory
        self.journal = Journal(self.settings.watch_folder_journal)

        suffixes: list[str] = []
        for media_type in self.settings.allowed_upload_types:
            suffixes.extend(_SUFFIX_BY_TYPE.get(media_type, ()))
        self.suffixes = tuple(suffixes)

    def request_stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------- account

    def _service_user(self, session: Session) -> User:
        """The account cases are created under, checked like any other.

        The watcher does not get to bypass RBAC because it is a daemon: if the
        configured account cannot create cases through the interface, it cannot
        create them from a folder either.
        """
        email = self.settings.watch_folder_user_email.strip().lower()
        if not email:
            raise WatchFolderMisconfigured(
                "Не задан HEMOSCAN_WATCH_FOLDER_USER_EMAIL — не от чьего имени "
                "создавать кейсы."
            )
        user = session.execute(
            select(User).where(User.email == email)
        ).scalars().first()
        if user is None:
            raise WatchFolderMisconfigured(
                f"Учётная запись {email} не найдена. Создайте её или измените "
                "HEMOSCAN_WATCH_FOLDER_USER_EMAIL."
            )
        if not user.is_active:
            raise WatchFolderMisconfigured(f"Учётная запись {email} отключена.")
        if not has_permission(user.role, Permission.CASE_CREATE):
            raise WatchFolderMisconfigured(
                f"Роль «{user.role.value}» у {email} не может создавать кейсы. "
                "Watch-folder работает через тот же intake и те же права."
            )
        return user

    # ---------------------------------------------------------------- scan

    def _images(self) -> list[Path]:
        if not self.directory.is_dir():
            raise WatchFolderMisconfigured(
                f"Папка {self.directory} не существует или недоступна."
            )
        return sorted(
            path
            for path in self.directory.iterdir()
            if path.is_file() and path.suffix.lower() in self.suffixes
        )

    def _is_stable(self, image: Path, stamp: dict[str, Any]) -> bool:
        """Has the file stopped changing.

        Two signals, because either alone is fooled by a slow copy: the file
        must be older than the settling window *and* the same size it was on
        the previous scan.
        """
        window = self.settings.watch_folder_stable_seconds
        if time.time() - stamp.get("mtime", 0) < window:
            return False
        previous = self.journal.entries.get(str(image))
        if previous and previous.get("outcome") == "waiting":
            return previous.get("size") == stamp.get("size")
        return True

    def scan_once(self) -> ScanResult:
        """One pass over the folder. Never raises for a single bad file."""

        result = ScanResult()
        images = self._images()
        if not images:
            return result

        with SessionLocal() as session:
            user = self._service_user(session)
            for image in images:
                sidecar = image.with_suffix(".json")
                stamp = self.journal.stamp(image, sidecar)
                if not stamp:
                    # Vanished between listing and stat: nothing to report.
                    continue
                if self.journal.already_settled(image, stamp):
                    continue

                finding = self._handle(session, user, image, sidecar, stamp)
                result.findings.append(finding)
                self.journal.record(image, stamp, finding)

        self.journal.save()
        return result

    def _handle(
        self,
        session: Session,
        user: User,
        image: Path,
        sidecar: Path,
        stamp: dict[str, Any],
    ) -> Finding:
        if not self._is_stable(image, stamp):
            return Finding(image, "waiting", "файл ещё дозаписывается")

        if not sidecar.is_file():
            return Finding(
                image,
                "error",
                f"нет сопроводительного файла {sidecar.name}: непонятно, чей это "
                "образец. Импорт не выполняется.",
            )

        try:
            payload = image.read_bytes()
        except OSError as error:
            return Finding(image, "error", f"не читается: {error}")

        digest = hashlib.sha256(payload).hexdigest()
        existing = intake.find_by_image_hash(
            session, organization_id=user.organization_id, sha256=digest
        )
        if existing is not None:
            return Finding(
                image,
                "duplicate",
                f"эти же байты уже загружены как {existing.case_id}",
                case_id=existing.case_id,
                sha256=digest,
            )

        try:
            context = read_sidecar(sidecar)
        except ValueError as error:
            return Finding(image, "error", str(error), sha256=digest)

        if self.dry_run:
            return Finding(
                image,
                "would_import",
                f"образец {context.sample_id}, пациент {context.patient_pseudonym}",
                sha256=digest,
            )

        try:
            case, _analysis = intake.accept_smear(
                session,
                user=user,
                image_bytes=payload,
                declared_media_type=None,
                context=context,
                ip_address=None,
                # A folder import is the system acting, even though it is
                # attributed to a service account. The audit log should not
                # claim a person uploaded this.
                actor_type=ActorType.SERVICE,
            )
        except (uploads.UploadRejected, identifiers.IdentifierError) as error:
            session.rollback()
            return Finding(image, "error", str(error), sha256=digest)
        except intake.IntakeUnavailable as error:
            session.rollback()
            # Infrastructure, not the file. Reported as `waiting` so the next
            # pass retries instead of blacklisting a perfectly good slide.
            return Finding(image, "waiting", f"инфраструктура недоступна: {error}", sha256=digest)

        return Finding(
            image,
            "imported",
            f"создан кейс {case.case_id}",
            case_id=case.case_id,
            sha256=digest,
        )

    # ---------------------------------------------------------------- loop

    def run_forever(self) -> None:
        logger.info(
            "Watch-folder: %s, опрос каждые %.1f c%s",
            self.directory,
            self.settings.watch_folder_poll_seconds,
            " (dry-run)" if self.dry_run else "",
        )
        while not self._stop.is_set():
            try:
                result = self.scan_once()
                for finding in result.findings:
                    level = logging.ERROR if finding.outcome == "error" else logging.INFO
                    logger.log(level, "%s — %s: %s", finding.path.name, finding.outcome, finding.message)
                if result.findings:
                    logger.info("Проход завершён: %s", result.summary())
            except WatchFolderMisconfigured:
                raise
            except Exception:  # one bad pass must not kill the watcher
                logger.exception("Сбой при обходе папки; повторим на следующем проходе.")
            self._stop.wait(self.settings.watch_folder_poll_seconds)
