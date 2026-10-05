"""Robot self-test with the camera as the measuring instrument.

Cycle: HOME → MOVE_ABS to one point → capture. The first capture is the
reference; every later one is registered against it by phase correlation, so
the report shows how far the stage really returns, in pixels and micrometres,
instead of trusting the step counter.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .camera import Camera
from .robot import RobotClient, RobotError


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Translation (dx, dy) in pixels that maps frame ``a`` onto frame ``b``."""

    ga = a.astype(np.float32).mean(axis=2) if a.ndim == 3 else a.astype(np.float32)
    gb = b.astype(np.float32).mean(axis=2) if b.ndim == 3 else b.astype(np.float32)
    win = np.outer(np.hanning(ga.shape[0]), np.hanning(ga.shape[1])).astype(np.float32)
    fa, fb = np.fft.fft2((ga - ga.mean()) * win), np.fft.fft2((gb - gb.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    corr = np.fft.ifft2(r).real
    dy, dx = np.unravel_index(int(np.argmax(corr)), corr.shape)
    h, w = corr.shape
    if dy > h // 2:
        dy -= h
    if dx > w // 2:
        dx -= w
    return float(dx), float(dy)


@dataclass
class SelfTestReport:
    cycles: int
    completed: int = 0
    failures: list[str] = field(default_factory=list)
    shifts_px: list[tuple[float, float]] = field(default_factory=list)
    um_per_px: float = 0.0
    seconds: float = 0.0

    @property
    def max_shift_px(self) -> float:
        return max((float(np.hypot(*s)) for s in self.shifts_px), default=0.0)

    @property
    def max_shift_um(self) -> float:
        return self.max_shift_px * self.um_per_px

    def text(self) -> str:
        ok = not self.failures
        lines = [
            f"Циклов: {self.completed} из {self.cycles}, ошибок: {len(self.failures)}, время {self.seconds:.1f} с",
            f"Максимальный уход от первой точки: {self.max_shift_px:.1f} пикс ≈ {self.max_shift_um:.1f} мкм",
            "Итог: " + ("ПРОЙДЕНО" if ok else "ЕСТЬ ОШИБКИ: " + ", ".join(self.failures[:5])),
        ]
        return "\n".join(lines)


def repeatability(robot: RobotClient, camera: Camera, point: tuple[int, int, int], cycles: int = 100,
                  um_per_px: float = 0.25) -> SelfTestReport:
    rep = SelfTestReport(cycles=cycles, um_per_px=um_per_px)
    t0 = time.monotonic()
    ref = None
    for i in range(cycles):
        try:
            robot.home()
            robot.move_abs(*point)
        except RobotError as e:
            rep.failures.append(f"цикл {i + 1}: {e.error}")
            continue
        img = camera.capture()
        if ref is None:
            ref = img
            rep.shifts_px.append((0.0, 0.0))
        else:
            rep.shifts_px.append(phase_shift(ref, img))
        rep.completed += 1
    rep.seconds = time.monotonic() - t0
    return rep
