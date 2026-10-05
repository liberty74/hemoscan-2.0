"""Counting white cells on the CyberDeck, without a model (smart stop, plan §2.3).

The deck does not classify cells — the server does. To decide when a scan
has enough white cells it only needs to count them, and in a Romanowsky
(Giemsa / Wright) stain that is a colour problem: a WBC nucleus is the most
blue-violet thing in the field. Red cells are pink (blue ≈ green), the
background is near-grey, the nucleus has much more blue than green.

1. Stain index = (B − G) / (R + G + B) per pixel.
2. Threshold by Otsu on the field, never below ``min_index`` (a field without
   nuclei must not turn its faintest pink into "nucleus").
3. Close small gaps so the lobes of one neutrophil become one blob.
4. Connected blobs, sized in µm² with the stage calibration: platelets are
   2–3 µm and fall below ``min_nucleus_um2``; anything huge is a stain
   artefact and is reported separately, not counted.

This is a counter for a stop rule, not a diagnostic count: it can merge two
touching nuclei or miss a pale lymphocyte. The server's detector gives the
counts that reach the report.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CounterConfig:
    min_index: float = 0.12
    close_um: float = 1.5
    min_nucleus_um2: float = 12.0
    max_nucleus_um2: float = 400.0


@dataclass(frozen=True)
class FieldCount:
    wbc: int
    artefacts: int
    nucleus_fraction: float
    threshold: float


def stain_index(rgb: np.ndarray) -> np.ndarray:
    f = rgb[..., :3].astype(np.float32)
    total = f.sum(axis=2) + 1.0
    return (f[..., 2] - f[..., 1]) / total


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=128)
    centres = (edges[:-1] + edges[1:]) / 2
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * centres) / np.maximum(w1, 1)
    m2 = (np.cumsum((hist * centres)[::-1]) / np.maximum(w2[::-1], 1))[::-1]
    between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return float(centres[:-1][int(np.argmax(between))])


def _box_count(mask: np.ndarray, radius: int) -> np.ndarray:
    k = 2 * radius + 1
    padded = np.pad(mask.astype(np.int32), radius)
    c = np.pad(np.cumsum(np.cumsum(padded, axis=0), axis=1), ((1, 0), (1, 0)))
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def _close(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    dilated = _box_count(mask, radius) > 0
    return _box_count(dilated, radius) == (2 * radius + 1) ** 2


def _component_sizes(mask: np.ndarray) -> list[int]:
    """Sizes of 8-connected blobs; the mask is sparse, so a plain flood fill will do."""

    ys, xs = np.nonzero(mask)
    remaining = set(zip(ys.tolist(), xs.tolist()))
    sizes = []
    while remaining:
        stack = [remaining.pop()]
        size = 0
        while stack:
            y, x = stack.pop()
            size += 1
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    p = (y + dy, x + dx)
                    if p in remaining:
                        remaining.remove(p)
                        stack.append(p)
        sizes.append(size)
    return sizes


def count_wbc(rgb: np.ndarray, um_per_px: float, cfg: CounterConfig = CounterConfig()) -> FieldCount:
    index = stain_index(rgb)
    threshold = max(cfg.min_index, _otsu(index))
    mask = _close(index > threshold, max(1, round(cfg.close_um / um_per_px)))
    px_area = um_per_px**2
    wbc = artefacts = 0
    for size in _component_sizes(mask):
        area = size * px_area
        if area > cfg.max_nucleus_um2:
            artefacts += 1
        elif area >= cfg.min_nucleus_um2:
            wbc += 1
    return FieldCount(wbc=wbc, artefacts=artefacts, nucleus_fraction=float(mask.mean()), threshold=threshold)
