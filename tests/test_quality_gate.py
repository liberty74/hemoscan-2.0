"""Smear Quality Gate: published metrics, verdicts and the shared policy."""

from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.quality import (  # noqa: E402
    VERDICT_ACCEPT,
    VERDICT_RETAKE_RECOMMENDED,
    VERDICT_RETAKE_REQUIRED,
    QualityGateError,
    assess_image_bytes,
    assess_rgb,
    colourfulness,
    crete_blur,
    immerkaer_noise,
    load_policy,
)

REAL_SMEAR = PROJECT_ROOT / "frontend" / "public" / "demo" / "smear.jpg"


def synthetic_smear(seed: int = 3, *, cells: int = 55, size=(640, 480)) -> np.ndarray:
    """A stained-smear-like frame: pink discs with pallor, one purple nucleus."""

    rng = random.Random(seed)
    image = Image.new("RGB", size, (226, 221, 214))
    draw = ImageDraw.Draw(image)
    for _ in range(cells):
        x, y = rng.randint(20, size[0] - 20), rng.randint(20, size[1] - 20)
        r = rng.randint(17, 23)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(204, 138, 150))
        p = r // 2
        draw.ellipse((x - p, y - p, x + p, y + p), fill=(218, 170, 176))
    draw.ellipse((300, 200, 350, 250), fill=(112, 70, 160))
    image = image.filter(ImageFilter.GaussianBlur(0.6))
    return np.asarray(image, dtype=np.uint8)


def codes(report) -> set[str]:
    return {finding["code"] for finding in report["findings"]}


def test_synthetic_smear_is_accepted():
    report = assess_rgb(synthetic_smear())
    assert report["verdict"] == VERDICT_ACCEPT, report["findings"]
    assert report["score"] == 100
    assert report["field_zone"] == "monolayer_like"


def test_real_bccd_frame_is_accepted():
    if not REAL_SMEAR.is_file():
        pytest.skip("Demo smear is not present in this checkout.")
    report = assess_image_bytes(REAL_SMEAR.read_bytes())
    assert report["verdict"] == VERDICT_ACCEPT, report["findings"]


def test_defocus_is_rejected():
    blurred = np.asarray(
        Image.fromarray(synthetic_smear()).filter(ImageFilter.GaussianBlur(4)), dtype=np.uint8
    )
    report = assess_rgb(blurred)
    assert "BLUR_SEVERE" in codes(report)
    assert report["verdict"] == VERDICT_RETAKE_REQUIRED
    assert report["score"] <= 49


def test_blur_metric_increases_with_defocus():
    base = synthetic_smear()

    def blur_at(sigma: float) -> float:
        frame = Image.fromarray(base).filter(ImageFilter.GaussianBlur(sigma)).convert("L")
        return crete_blur(np.asarray(frame, dtype=float))

    # Monotone across the working range where the thresholds sit...
    working = [blur_at(s) for s in (0.1, 0.8, 1.5, 2.2)]
    assert working == sorted(working)
    # ...and saturated, but always beyond the rejection threshold, past it.
    fail_above = load_policy()["blur"]["fail_above"]
    assert all(fail_above < blur_at(s) <= 1.0 for s in (3.0, 6.0, 10.0))


def test_overexposure_is_rejected():
    bright = np.clip(synthetic_smear().astype(float) * 1.6, 0, 255).astype(np.uint8)
    report = assess_rgb(bright)
    assert "OVEREXPOSED" in codes(report)
    assert report["verdict"] == VERDICT_RETAKE_REQUIRED


def test_empty_glass_is_rejected():
    blank = np.full((480, 640, 3), (220, 216, 210), dtype=np.uint8)
    report = assess_rgb(blank)
    assert {"FIELD_EMPTY", "NO_CONTRAST"} <= codes(report)
    assert report["field_zone"] == "empty"


def test_unstained_or_greyscale_frame_is_flagged():
    grey = np.asarray(Image.fromarray(synthetic_smear()).convert("L").convert("RGB"))
    report = assess_rgb(grey)
    assert "STAIN_NOT_DETECTED" in codes(report)
    assert colourfulness(grey) == pytest.approx(0.0, abs=1e-6)


def test_noise_is_measured_and_masks_blur_honestly():
    rng = np.random.default_rng(1)
    base = synthetic_smear().astype(float)
    luma_sigma = 15.0
    noisy = np.clip(base + rng.normal(0, luma_sigma, base.shape[:2])[..., None], 0, 255)
    report = assess_rgb(noisy.astype(np.uint8))
    assert report["metrics"]["immerkaer_sigma"] == pytest.approx(luma_sigma, rel=0.2)
    assert "NOISE_SEVERE" in codes(report)
    assert "BLUR_UNRELIABLE" in codes(report)
    assert report["metrics"]["blur_reliable"] is False


def test_immerkaer_is_zero_on_flat_image():
    assert immerkaer_noise(np.full((50, 50), 128.0)) == pytest.approx(0.0)


def test_white_balance_cast_is_flagged():
    tinted = np.clip(synthetic_smear().astype(float) * [1.0, 0.8, 1.2], 0, 255).astype(np.uint8)
    assert "WHITE_BALANCE_CAST" in codes(assess_rgb(tinted))


def test_tiny_image_is_rejected():
    small = np.asarray(Image.fromarray(synthetic_smear()).resize((200, 150)))
    report = assess_rgb(small)
    assert "IMAGE_TOO_SMALL" in codes(report)
    assert report["verdict"] == VERDICT_RETAKE_REQUIRED


def test_crowded_thick_zone_is_flagged():
    report = assess_rgb(synthetic_smear(cells=700))
    assert report["field_zone"] == "crowded"
    assert report["verdict"] in {VERDICT_RETAKE_RECOMMENDED, VERDICT_RETAKE_REQUIRED}


def test_decoding_rejects_non_images():
    with pytest.raises(QualityGateError):
        assess_image_bytes(b"definitely not an image")


def test_png_bytes_round_trip():
    buffer = io.BytesIO()
    Image.fromarray(synthetic_smear()).save(buffer, format="PNG")
    report = assess_image_bytes(buffer.getvalue())
    assert report["image"] == {"width_px": 640, "height_px": 480}
    json.dumps(report)  # must be serialisable for the API


def test_verdict_and_score_never_disagree():
    for image in (
        synthetic_smear(),
        np.full((480, 640, 3), 30, dtype=np.uint8),
        np.clip(synthetic_smear().astype(float) * 1.3, 0, 255).astype(np.uint8),
    ):
        report = assess_rgb(image)
        ceiling = {VERDICT_ACCEPT: 100, VERDICT_RETAKE_RECOMMENDED: 79, VERDICT_RETAKE_REQUIRED: 49}
        assert report["score"] <= ceiling[report["verdict"]]


def test_frontend_policy_copy_is_identical():
    """The browser gate must judge with exactly the server's thresholds."""

    frontend_copy = PROJECT_ROOT / "frontend" / "src" / "lib" / "qualityGatePolicy.json"
    assert json.loads(frontend_copy.read_text(encoding="utf-8")) == load_policy()


def test_cross_implementation_vectors_are_current():
    """configs/quality_gate_vectors.json must reflect the gate as it is now.

    The TypeScript gate is checked against these stored verdicts
    (frontend/scripts/check-quality-gate.ts); a stale file would let the two
    implementations drift while both suites stay green.
    """

    import importlib.util

    script = PROJECT_ROOT / "scripts" / "export_quality_gate_vectors.py"
    spec = importlib.util.spec_from_file_location("export_quality_gate_vectors", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    stored = json.loads(
        (PROJECT_ROOT / "configs" / "quality_gate_vectors.json").read_text(encoding="utf-8")
    )
    for vector in stored["vectors"]:
        report = assess_rgb(module.generate(vector["case"]))
        expected = vector["expected"]
        assert report["verdict"] == expected["verdict"], vector["case"]["name"]
        assert report["score"] == expected["score"], vector["case"]["name"]
        assert sorted(f["code"] for f in report["findings"]) == expected["codes"]
        for key, value in expected["metrics"].items():
            assert report["metrics"][key] == pytest.approx(value, rel=1e-9, abs=1e-12)
