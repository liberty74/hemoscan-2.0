"""Is this capillary video good enough to measure? (PRODUCT_PLAN.md §7.4)

The flow analysis returns a number for almost any clip. This module says
whether the clip deserved one: frame rate, length, exposure, focus, shake,
whether a vessel was found and stands out, and whether the flow is too fast
for the camera. Every check names its value, its limits and what to change
at the rig, so a bad verdict is an instruction, not just a red light.

Focus is measured as a ratio — fine detail over coarse detail of the
time-averaged frame — so it does not depend on brightness, contrast or
sensor noise (moving cells and noise average out over the clip; the vessel
wall stays). Thresholds live in configs/live_video_quality.json and are
simulator-only until real clips are labelled.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

POLICY_PATH = Path(__file__).resolve().parents[3] / "configs" / "live_video_quality.json"

MESSAGES = {
    "frame_rate": ("Частота кадров {value:.0f}/с", "Для скорости в капилляре нужно ≥ 60 кадров/с, лучше 100+: включите быстрый режим камеры."),
    "duration_s": ("Длина клипа {value:.1f} с", "Снимайте не меньше 2–3 секунд без движения пальца."),
    "mean_luma": ("Средняя яркость {value:.0f}", "Темно: прибавьте зелёный свет или выдержку, проверьте масло на кутикуле."),
    "saturated_fraction": ("Пересвечено {value:.1%} кадра", "Уменьшите свет или выдержку: в пересвете поток не виден."),
    "focus_ratio": ("Резкость {value:.2f}", "Сосуд не в фокусе: подкрутите фокус до чёткой стенки капилляра."),
    "shake_step_px": ("Рывок между кадрами {value:.0f} px", "Палец дёргается: используйте упор для пальца и не давите."),
    "drift_px": ("Сдвиг за клип {value:.0f} px", "Палец уплывает почти за предел стабилизации: зафиксируйте упор."),
    "vessel_contrast": ("Контраст сосуда {value:.2f}", "Сосуд плохо отличается от фона: зелёный свет ≈ 530 нм и масло на кутикуле."),
    "vessel_length_px": ("Длина найденного сосуда {value:.0f} px", "Видна лишь часть капилляра: сдвиньте поле или увеличьте зум."),
    "flow_sharpness": ("Сигнал потока {value:.1f}", "Поток не выделяется из шума: проверьте фокус, свет и что сосуд действительно в кадре."),
    "speed_px_per_frame": ("Скорость {value:.1f} px/кадр", "Поток слишком быстрый для этой частоты кадров: нужна камера быстрее или меньше увеличение."),
}

VERDICT_TEXT = {
    "good": "Видео пригодно для измерения.",
    "usable": "Измерение есть, но с оговорками — см. предупреждения.",
    "retake": "Видео нужно переснять: измерение на нём ненадёжно.",
}


def load_policy(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or POLICY_PATH).read_text(encoding="utf-8"))


def _box_blur(image: np.ndarray, radius: int) -> np.ndarray:
    k = 2 * radius + 1
    padded = np.pad(image, radius, mode="edge")
    c = np.pad(np.cumsum(np.cumsum(padded, axis=0), axis=1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def focus_ratio(mean_frame: np.ndarray) -> float:
    fine = np.abs(mean_frame - _box_blur(mean_frame, 1)).mean()
    coarse = np.abs(mean_frame - _box_blur(mean_frame, 4)).mean()
    return float(fine / coarse) if coarse > 1e-9 else 0.0


def vessel_contrast(mean_frame: np.ndarray, centerline: np.ndarray) -> float:
    """How much darker the lumen is than the frame (haemoglobin absorbs green)."""

    if centerline.shape[0] == 0:
        return 0.0
    h, w = mean_frame.shape
    xs = np.clip(np.round(centerline[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(centerline[:, 1]).astype(int), 0, h - 1)
    background = float(np.median(mean_frame))
    return float((background - mean_frame[ys, xs].mean()) / background) if background > 1e-9 else 0.0


def _status(value: float, rule: dict[str, Any]) -> str:
    if rule["direction"] == "below":
        return "fail" if value < rule["fail"] else "warn" if value < rule["warn"] else "ok"
    return "fail" if value > rule["fail"] else "warn" if value > rule["warn"] else "ok"


def assess(
    *,
    gray: np.ndarray,
    mean_frame: np.ndarray,
    shifts: np.ndarray,
    centerline: np.ndarray,
    fps: float,
    flow_sharpness: float,
    speed_px_per_frame: float,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Grade one clip. ``gray`` is the unstabilised (T, H, W) brightness."""

    policy = policy or load_policy()
    steps = np.abs(np.diff(shifts, axis=0)).max() if shifts.shape[0] > 1 else 0
    values = {
        "frame_rate": float(fps),
        "duration_s": gray.shape[0] / fps,
        "mean_luma": float(gray.mean()),
        "saturated_fraction": float((gray >= 250).mean()),
        "focus_ratio": focus_ratio(mean_frame),
        "shake_step_px": float(steps),
        "drift_px": float(np.abs(shifts).max()) if shifts.size else 0.0,
        "vessel_contrast": vessel_contrast(mean_frame, centerline),
        "vessel_length_px": float(centerline.shape[0]),
        "flow_sharpness": float(flow_sharpness),
        "speed_px_per_frame": float(abs(speed_px_per_frame)),
    }
    checks = []
    for code, rule in policy["checks"].items():
        value = values[code]
        status = _status(value, rule)
        title, advice = MESSAGES[code]
        checks.append(
            {
                "code": code,
                "value": round(value, 4),
                "warn": rule["warn"],
                "fail": rule["fail"],
                "direction": rule["direction"],
                "status": status,
                "message": title.format(value=value) + ("" if status == "ok" else f". {advice}"),
            }
        )
    statuses = {c["status"] for c in checks}
    verdict = "retake" if "fail" in statuses else "usable" if "warn" in statuses else "good"
    return {
        "verdict": verdict,
        "summary": VERDICT_TEXT[verdict],
        "checks": checks,
        "policy_version": policy["policy_version"],
        "policy_status": policy["status"],
    }
