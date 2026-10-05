"""Regression: an RGBA PNG source must pass the bundle's own validation.

On 24 September 2026 an RGBA PNG upload (CASE-2026-000002) failed to publish:
the builder recorded the 3-channel tensor the models saw, the validator
re-read the file with IMREAD_UNCHANGED and got 4 channels, so geometry and
pixel hash never matched and the case stayed unpublished.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.case_bundle import validator  # noqa: E402


def _write_rgba_png(path: Path) -> None:
    rgba = np.zeros((40, 60, 4), dtype=np.uint8)
    rgba[..., 0] = 200
    rgba[..., 1] = 120
    rgba[..., 2] = 150
    rgba[..., 3] = np.linspace(0, 255, 60, dtype=np.uint8)[None, :]
    Image.fromarray(rgba).save(path)


def test_colour_artifact_is_decoded_like_the_builder(tmp_path):
    path = tmp_path / "source.png"
    _write_rgba_png(path)

    builder_view = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    validator_view = validator._decode_image(path, "BGR")

    assert validator_view.shape == builder_view.shape == (40, 60, 3)
    assert np.array_equal(validator_view, builder_view)
    assert validator._pixel_tensor_sha256(validator_view) == validator._pixel_tensor_sha256(
        builder_view
    )


def test_rgb_and_gray_metadata_are_honoured(tmp_path):
    path = tmp_path / "source.png"
    _write_rgba_png(path)

    bgr = validator._decode_image(path, "BGR")
    rgb = validator._decode_image(path, "RGB")
    gray = validator._decode_image(path, "GRAY")

    assert np.array_equal(rgb, bgr[..., ::-1])
    assert gray.ndim == 2 and gray.shape == (40, 60)


def test_unknown_colour_space_keeps_the_file_as_is(tmp_path):
    path = tmp_path / "source.png"
    _write_rgba_png(path)
    assert validator._decode_image(path).shape == (40, 60, 4)
