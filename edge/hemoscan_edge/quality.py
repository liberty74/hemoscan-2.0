"""Frame checks on the deck, before anything leaves it.

``quick_check`` is cheap and camera-agnostic: exposure, clipping and
sharpness relative to the best focus seen on this slide. When the server's
Quality Gate package (``hemoscan.quality``) is importable on the deck,
``full_gate`` runs the very same policy the server uses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .focus import sharpness


@dataclass(frozen=True)
class FrameVerdict:
    ok: bool
    reasons: tuple[str, ...]
    sharpness: float
    mean_luma: float
    clipped: float


def quick_check(rgb: np.ndarray, reference_sharpness: float | None = None,
                min_relative_sharpness: float = 0.6) -> FrameVerdict:
    luma = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    mean = float(luma.mean())
    clipped = float(((luma >= 250) | (luma <= 5)).mean())
    s = sharpness(rgb)
    reasons = []
    if mean < 60:
        reasons.append("too_dark")
    if mean > 240:
        reasons.append("too_bright")
    if clipped > 0.02:
        reasons.append("clipped")
    if reference_sharpness and s < min_relative_sharpness * reference_sharpness:
        reasons.append("defocused")
    return FrameVerdict(ok=not reasons, reasons=tuple(reasons), sharpness=s, mean_luma=mean, clipped=clipped)


def full_gate(rgb: np.ndarray) -> dict | None:
    """Server Quality Gate verdict, or None when the package is not installed."""

    try:
        from hemoscan.quality.gate import assess_rgb
    except ImportError:
        return None
    return assess_rgb(rgb)
