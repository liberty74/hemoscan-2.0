"""Write cross-implementation vectors for the Smear Quality Gate.

Frames are generated procedurally with integer-exact arithmetic (an LCG, disc
rasterisation, integer box blur), so the TypeScript check in
`frontend/scripts/check-quality-gate.ts` reproduces the very same pixels
without shipping image files. The Python gate's metrics for each frame are
stored as the expected values; the browser gate must match them.

    python scripts/export_quality_gate_vectors.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.quality import assess_rgb  # noqa: E402

OUTPUT = PROJECT_ROOT / "configs" / "quality_gate_vectors.json"
WIDTH, HEIGHT = 640, 480

CASES = [
    {"name": "clean_monolayer", "seed": 11, "cells": 60, "blur_passes": 1, "noise": 0, "gain": 100, "cast": [100, 100, 100], "grey": False},
    {"name": "defocused", "seed": 11, "cells": 60, "blur_passes": 14, "noise": 0, "gain": 100, "cast": [100, 100, 100], "grey": False},
    {"name": "overexposed", "seed": 12, "cells": 60, "blur_passes": 1, "noise": 0, "gain": 160, "cast": [100, 100, 100], "grey": False},
    {"name": "noisy", "seed": 13, "cells": 60, "blur_passes": 1, "noise": 30, "gain": 100, "cast": [100, 100, 100], "grey": False},
    {"name": "empty_glass", "seed": 14, "cells": 0, "blur_passes": 1, "noise": 0, "gain": 100, "cast": [100, 100, 100], "grey": False},
    {"name": "greyscale", "seed": 15, "cells": 60, "blur_passes": 1, "noise": 0, "gain": 100, "cast": [100, 100, 100], "grey": True},
    {"name": "colour_cast", "seed": 16, "cells": 60, "blur_passes": 1, "noise": 0, "gain": 100, "cast": [100, 80, 120], "grey": False},
    {"name": "crowded", "seed": 17, "cells": 900, "blur_passes": 1, "noise": 0, "gain": 100, "cast": [100, 100, 100], "grey": False},
]


class Lcg:
    """Numerical Recipes LCG; identical in JavaScript via Math.imul."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def next(self) -> int:
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state


def _disc(image: np.ndarray, cx: int, cy: int, r: int, colour) -> None:
    ys, xs = np.ogrid[:HEIGHT, :WIDTH]
    mask = (xs - cx) ** 2 + (ys - cy) ** 2 <= r * r
    image[mask] = colour


def _box_blur(image: np.ndarray) -> np.ndarray:
    """3x3 mean with in-bounds counts and floor division, per channel."""

    padded = np.pad(image.astype(np.int64), ((1, 1), (1, 1), (0, 0)))
    ones = np.pad(np.ones((HEIGHT, WIDTH), dtype=np.int64), 1)
    total = np.zeros((HEIGHT, WIDTH, 3), dtype=np.int64)
    count = np.zeros((HEIGHT, WIDTH), dtype=np.int64)
    for dy in range(3):
        for dx in range(3):
            total += padded[dy : dy + HEIGHT, dx : dx + WIDTH]
            count += ones[dy : dy + HEIGHT, dx : dx + WIDTH]
    return (total // count[..., None]).astype(np.int64)


def generate(case: dict) -> np.ndarray:
    rng = Lcg(case["seed"])
    image = np.empty((HEIGHT, WIDTH, 3), dtype=np.int64)
    image[:] = (226, 221, 214)
    for _ in range(case["cells"]):
        cx = rng.next() % WIDTH
        cy = rng.next() % HEIGHT
        r = 17 + rng.next() % 7
        _disc(image, cx, cy, r, (204, 138, 150))
        _disc(image, cx, cy, r // 2, (218, 170, 176))
    if case["cells"]:
        _disc(image, 320, 240, 24, (112, 70, 160))
    for _ in range(case["blur_passes"]):
        image = _box_blur(image)
    if case["gain"] != 100:
        image = np.minimum(255, (image * case["gain"]) // 100)
    cast = np.array(case["cast"], dtype=np.int64)
    if (cast != 100).any():
        image = np.minimum(255, (image * cast) // 100)
    if case["grey"]:
        grey = (299 * image[..., 0] + 587 * image[..., 1] + 114 * image[..., 2]) // 1000
        image = np.repeat(grey[..., None], 3, axis=2)
    amplitude = case["noise"]
    if amplitude:
        span = 2 * amplitude + 1
        flat = image.reshape(-1)
        noise = np.fromiter(
            ((rng.next() % span) - amplitude for _ in range(flat.size)),
            dtype=np.int64,
            count=flat.size,
        )
        image = np.clip(flat + noise, 0, 255).reshape(HEIGHT, WIDTH, 3)
    return image.astype(np.uint8)


def main() -> int:
    vectors = []
    for case in CASES:
        report = assess_rgb(generate(case))
        vectors.append(
            {
                "case": case,
                "expected": {
                    "verdict": report["verdict"],
                    "score": report["score"],
                    "field_zone": report["field_zone"],
                    "codes": sorted(f["code"] for f in report["findings"]),
                    "metrics": {
                        key: value
                        for key, value in report["metrics"].items()
                        if isinstance(value, float)
                    },
                },
            }
        )
        print(f"{case['name']:16s} {report['verdict']:20s} {report['score']:3d}", sorted(f["code"] for f in report["findings"]))
    OUTPUT.write_text(
        json.dumps(
            {
                "description": (
                    "Procedural frames and the Python Quality Gate's verdicts on "
                    "them. Regenerate with scripts/export_quality_gate_vectors.py; "
                    "frontend/scripts/check-quality-gate.ts must reproduce them."
                ),
                "width": WIDTH,
                "height": HEIGHT,
                "metric_tolerance": 1e-6,
                "vectors": vectors,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
