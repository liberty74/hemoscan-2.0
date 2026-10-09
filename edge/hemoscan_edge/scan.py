"""Smear scanning: plan a serpentine of overlapping fields, focus each one,
capture, check and spool it.

Units: the robot works in steps, people think in micrometres. A
``StageCalibration`` converts between them and must be measured on the real
microscope with a stage micrometer (see edge/README.md).
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .camera import Camera
from .cells import count_wbc
from .focus import FocusConfig, autofocus
from .quality import quick_check
from .robot import RobotClient, RobotError
from .smart_stop import StopRule
from .spool import Spool


# Scale at which the detector (#0/#8) sees cells as it learned them: a red cell
# of about 7.5 um spans about 64 px (reports/evaluation_external/frame_scale.md).
DETECTOR_UM_PER_PX = 0.117


@dataclass(frozen=True)
class StageCalibration:
    steps_per_um_x: float = 2.0
    steps_per_um_y: float = 2.0
    um_per_px: float = 0.25          # camera scale; measured with the stage micrometer
    frame_px: tuple[int, int] = (640, 480)
    # Scale of the frames sent for analysis; 0 keeps the camera's own scale.
    # Set it to DETECTOR_UM_PER_PX when the camera's cells are much smaller or
    # larger than the detector's (audit D09): each accepted frame is resampled
    # before it is counted and spooled, so the spooled frame, its SHA-256 and
    # the um_per_px in its passport all describe the same picture.
    analysis_um_per_px: float = 0.0

    @property
    def field_um(self) -> tuple[float, float]:
        return self.frame_px[0] * self.um_per_px, self.frame_px[1] * self.um_per_px

    @property
    def frame_um_per_px(self) -> float:
        """Micrometres per pixel of the frames that leave the deck."""
        return self.analysis_um_per_px or self.um_per_px

    @property
    def analysis_scale(self) -> float:
        return self.um_per_px / self.analysis_um_per_px if self.analysis_um_per_px else 1.0

    @classmethod
    def load(cls, path: str | Path) -> "StageCalibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["frame_px"] = tuple(d.get("frame_px", (640, 480)))
        return cls(**d)


def to_analysis_scale(image: np.ndarray, calib: StageCalibration) -> np.ndarray:
    """Resample a captured frame to the analysis scale (identity when off or ~1)."""
    scale = calib.analysis_scale
    if abs(scale - 1.0) < 0.02:
        return image
    from PIL import Image

    h, w = image.shape[:2]
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    method = Image.Resampling.BICUBIC if scale > 1 else Image.Resampling.LANCZOS
    return np.asarray(Image.fromarray(image).resize(size, method))


@dataclass(frozen=True)
class Field:
    row: int
    col: int
    x: int
    y: int


def plan_serpentine(origin: tuple[int, int], area_um: tuple[float, float], calib: StageCalibration,
                    overlap: float = 0.1) -> list[Field]:
    """Rows left→right, then right→left, so the stage never jumps back across
    the slide. Neighbouring fields overlap by ``overlap`` of a frame, and the
    grid always covers the whole area (the last row/column may stick out)."""

    if not 0 <= overlap < 0.9:
        raise ValueError("overlap must be in [0, 0.9)")
    fw, fh = calib.field_um
    pitch_x, pitch_y = fw * (1 - overlap), fh * (1 - overlap)
    cols = max(1, math.ceil((area_um[0] - fw) / pitch_x - 1e-9) + 1)
    rows = max(1, math.ceil((area_um[1] - fh) / pitch_y - 1e-9) + 1)
    out: list[Field] = []
    for r in range(rows):
        order = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        for c in order:
            out.append(Field(r, c, origin[0] + round(c * pitch_x * calib.steps_per_um_x),
                             origin[1] + round(r * pitch_y * calib.steps_per_um_y)))
    return out


@dataclass
class ScanConfig:
    origin: tuple[int, int] = (2000, 2000)
    area_um: tuple[float, float] = (800.0, 600.0)
    overlap: float = 0.1
    max_fields: int = 50
    z_start: int = 3000
    retries: int = 1
    focus: FocusConfig = field(default_factory=FocusConfig)


@dataclass
class ScanSummary:
    scan_id: str
    status: str = "scanning"
    planned: int = 0
    captured: int = 0
    accepted: int = 0
    rejected: int = 0
    refocus_retries: int = 0
    seconds: float = 0.0
    error: str = ""
    z_path: list[int] = field(default_factory=list)
    # Smart stop: WBC counted on accepted fields, the target (0 = off), why the scan ended.
    wbc_counted: int = 0
    wbc_target: int = 0
    stop_reason: str = ""


class Scanner:
    def __init__(self, robot: RobotClient, camera: Camera, spool: Spool, calib: StageCalibration,
                 device_id: str = "DECK-01") -> None:
        self.robot, self.camera, self.spool, self.calib, self.device_id = robot, camera, spool, calib, device_id
        self.stop_event = threading.Event()

    def request_stop(self) -> None:
        self.stop_event.set()

    def run(self, cfg: ScanConfig, sample: dict | None = None,
            stop_when: Callable[[ScanSummary], bool] | None = None,
            on_field: Callable[[ScanSummary], None] | None = None,
            rule: StopRule | None = None,
            counter: Callable[[np.ndarray], int] | None = None) -> ScanSummary:
        """``rule`` turns on smart stop: accepted fields are counted for WBC
        (``counter``, by default the stain-colour counter) until the rule's
        target is met."""

        t0 = time.monotonic()
        meta = {"calibration": asdict(self.calib), "config": _cfg_dict(cfg), "sample": sample or {}}
        if rule:
            meta["smart_stop"] = {**asdict(rule), "wbc_target": rule.wbc_target}
        scan_id = self.spool.start_scan(self.device_id, meta)
        summary = ScanSummary(scan_id=scan_id, wbc_target=rule.wbc_target if rule else 0)
        if rule and counter is None:
            def counter(image: np.ndarray) -> int:
                return count_wbc(image, self.calib.frame_um_per_px).wbc
        try:
            self.robot.home()
            plan = plan_serpentine(cfg.origin, cfg.area_um, self.calib, cfg.overlap)[: cfg.max_fields]
            summary.planned = len(plan)
            if on_field:            # first report: the plan is known, nothing captured yet
                on_field(summary)
            first = plan[0]
            fr = autofocus(self.robot, self.camera, first.x, first.y, cfg.z_start, cfg.focus)
            if not fr.ok:  # widen once: the slide may sit higher or lower than expected
                wide = FocusConfig(**{**asdict(cfg.focus), "coarse_range": cfg.focus.coarse_range * 2})
                fr = autofocus(self.robot, self.camera, first.x, first.y, cfg.z_start, wide)
            if not fr.ok:
                summary.status, summary.error, summary.stop_reason = "failed_focus", fr.reason, "failed_focus"
                self.spool.finish_scan(scan_id, summary.status)
                return summary
            z = fr.z
            for f in plan:
                if self.stop_event.is_set():
                    summary.status, summary.stop_reason = "stopped", "operator"
                    self.robot.stop_quietly()
                    break
                # refine around the previous field's focus: follows a tilted slide
                fr = autofocus(self.robot, self.camera, f.x, f.y, z, cfg.focus, fine_only=True)
                img = self.camera.capture()
                v = quick_check(img, reference_sharpness=fr.score)
                tries = 0
                while not (v.ok and fr.ok) and tries < cfg.retries:
                    tries += 1
                    summary.refocus_retries += 1
                    fr = autofocus(self.robot, self.camera, f.x, f.y, fr.z, cfg.focus)
                    img = self.camera.capture()
                    v = quick_check(img, reference_sharpness=fr.score)
                accepted = v.ok and fr.ok
                if fr.ok:
                    z = fr.z
                img = to_analysis_scale(img, self.calib)
                wbc = counter(img) if (counter and accepted) else None
                self.spool.add_frame(
                    scan_id, f.row, f.col, (f.x, f.y, fr.z), img, v.sharpness, accepted,
                    meta={"reasons": list(v.reasons), "focus_ok": fr.ok, "focus_reason": fr.reason,
                          "focus_score": fr.score, "mean_luma": v.mean_luma, "clipped": v.clipped,
                          "device_id": self.device_id, "wbc_count": wbc},
                )
                summary.wbc_counted += wbc or 0
                summary.captured += 1
                summary.accepted += int(accepted)
                summary.rejected += int(not accepted)
                summary.z_path.append(fr.z)
                if rule and rule.reached(summary.accepted, summary.wbc_counted):
                    summary.stop_reason = "target_reached"
                if on_field:
                    on_field(summary)
                if summary.stop_reason == "target_reached":
                    break
                if stop_when and stop_when(summary):
                    summary.stop_reason = summary.stop_reason or "stop_when"
                    break
            if summary.status == "scanning":
                summary.status = "complete"
                # every planned field was used; with smart stop on, the target was not met
                summary.stop_reason = summary.stop_reason or ("plan_exhausted" if rule else "plan_complete")
        except RobotError as e:
            summary.status, summary.error, summary.stop_reason = "aborted", e.error, "robot_error"
        finally:
            summary.seconds = round(time.monotonic() - t0, 2)
            self.spool.finish_scan(scan_id, summary.status)
        return summary


def _cfg_dict(cfg: ScanConfig) -> dict:
    d = asdict(cfg)
    d["origin"], d["area_um"] = list(cfg.origin), list(cfg.area_um)
    return d
