"""Autofocus: sweep Z, score each frame's sharpness, keep the best.

Z grows towards the slide. Every sweep starts below its range and only moves
upwards, so gear backlash is taken up the same way each time and the best
position found is the position reached.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import Camera
from .robot import RobotClient


def _gray_small(rgb: np.ndarray, width: int = 320) -> np.ndarray:
    g = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    step = max(1, g.shape[1] // width)
    return g[::step, ::step]


def sharpness(rgb: np.ndarray) -> float:
    """Variance of the Laplacian on a downscaled grey frame. Higher is sharper;
    only comparable between frames of the same scene and camera settings."""

    g = _gray_small(rgb)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


@dataclass
class FocusResult:
    z: int
    score: float
    ok: bool                         # False when the curve has no clear peak
    curve: list[tuple[int, float]] = field(default_factory=list)
    reason: str = ""


@dataclass
class FocusConfig:
    coarse_range: int = 400
    coarse_step: int = 80
    fine_range: int = 80
    fine_step: int = 10
    backlash: int = 60
    min_peak_ratio: float = 1.25     # best score / median of the sweep
    z_limits: tuple[int, int] = (100, 8000)


def _sweep(robot: RobotClient, camera: Camera, x: int, y: int, lo: int, hi: int, step: int,
           cfg: FocusConfig, curve: list[tuple[int, float]]) -> list[tuple[int, float]]:
    zmin, zmax = cfg.z_limits
    lo, hi = max(zmin, lo), min(zmax, hi)
    pts: list[tuple[int, float]] = []
    robot.move_abs(x, y, max(zmin, lo - cfg.backlash))
    z = lo
    while z <= hi:
        robot.move_abs(x, y, z)
        s = sharpness(camera.capture())
        pts.append((z, s))
        curve.append((z, s))
        z += step
    return pts


def autofocus(robot: RobotClient, camera: Camera, x: int, y: int, z_center: int,
              cfg: FocusConfig | None = None, fine_only: bool = False) -> FocusResult:
    cfg = cfg or FocusConfig()
    curve: list[tuple[int, float]] = []
    if fine_only:
        best_z = z_center
    else:
        coarse = _sweep(robot, camera, x, y, z_center - cfg.coarse_range, z_center + cfg.coarse_range,
                        cfg.coarse_step, cfg, curve)
        best_z = max(coarse, key=lambda p: p[1])[0]
    fine = _sweep(robot, camera, x, y, best_z - cfg.fine_range, best_z + cfg.fine_range, cfg.fine_step, cfg, curve)
    best_z, best_s = max(fine, key=lambda p: p[1])
    scores = np.array([s for _, s in curve])
    ratio = best_s / max(float(np.median(scores)), 1e-9)
    edge = best_z in (fine[0][0], fine[-1][0]) and len(fine) > 2
    ok, reason = True, ""
    if ratio < cfg.min_peak_ratio:
        ok, reason = False, "flat_curve"         # nothing in focus anywhere: empty field, no slide
    elif edge and not fine_only:
        ok, reason = False, "peak_at_edge"       # the true focus is outside the searched range
    # settle on the best position, approaching from below like the sweep did
    zmin = cfg.z_limits[0]
    robot.move_abs(x, y, max(zmin, best_z - cfg.backlash))
    robot.move_abs(x, y, best_z)
    return FocusResult(z=int(best_z), score=float(best_s), ok=ok, curve=curve, reason=reason)
