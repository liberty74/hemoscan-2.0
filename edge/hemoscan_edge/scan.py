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

from .camera import Camera
from .focus import FocusConfig, autofocus
from .quality import quick_check
from .robot import RobotClient, RobotError
from .spool import Spool


@dataclass(frozen=True)
class StageCalibration:
    steps_per_um_x: float = 2.0
    steps_per_um_y: float = 2.0
    um_per_px: float = 0.25          # camera scale; measured with the stage micrometer
    frame_px: tuple[int, int] = (640, 480)

    @property
    def field_um(self) -> tuple[float, float]:
        return self.frame_px[0] * self.um_per_px, self.frame_px[1] * self.um_per_px

    @classmethod
    def load(cls, path: str | Path) -> "StageCalibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["frame_px"] = tuple(d.get("frame_px", (640, 480)))
        return cls(**d)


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


class Scanner:
    def __init__(self, robot: RobotClient, camera: Camera, spool: Spool, calib: StageCalibration,
                 device_id: str = "DECK-01") -> None:
        self.robot, self.camera, self.spool, self.calib, self.device_id = robot, camera, spool, calib, device_id
        self.stop_event = threading.Event()

    def request_stop(self) -> None:
        self.stop_event.set()

    def run(self, cfg: ScanConfig, sample: dict | None = None,
            stop_when: Callable[[ScanSummary], bool] | None = None,
            on_field: Callable[[ScanSummary], None] | None = None) -> ScanSummary:
        t0 = time.monotonic()
        meta = {"calibration": asdict(self.calib), "config": _cfg_dict(cfg), "sample": sample or {}}
        scan_id = self.spool.start_scan(self.device_id, meta)
        summary = ScanSummary(scan_id=scan_id)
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
                summary.status, summary.error = "failed_focus", fr.reason
                self.spool.finish_scan(scan_id, summary.status)
                return summary
            z = fr.z
            for f in plan:
                if self.stop_event.is_set():
                    summary.status = "stopped"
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
                self.spool.add_frame(
                    scan_id, f.row, f.col, (f.x, f.y, fr.z), img, v.sharpness, accepted,
                    meta={"reasons": list(v.reasons), "focus_ok": fr.ok, "focus_reason": fr.reason,
                          "focus_score": fr.score, "mean_luma": v.mean_luma, "clipped": v.clipped,
                          "device_id": self.device_id},
                )
                summary.captured += 1
                summary.accepted += int(accepted)
                summary.rejected += int(not accepted)
                summary.z_path.append(fr.z)
                if on_field:
                    on_field(summary)
                if stop_when and stop_when(summary):
                    break
            if summary.status == "scanning":
                summary.status = "complete"
        except RobotError as e:
            summary.status, summary.error = "aborted", e.error
        finally:
            summary.seconds = round(time.monotonic() - t0, 2)
            self.spool.finish_scan(scan_id, summary.status)
        return summary


def _cfg_dict(cfg: ScanConfig) -> dict:
    d = asdict(cfg)
    d["origin"], d["area_um"] = list(cfg.origin), list(cfg.area_um)
    return d
