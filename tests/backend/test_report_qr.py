"""The report's seal QR: a standard code any phone or OpenCV reads back exactly.

services/qr.py is written here rather than imported, so it is checked against
an independent decoder for every version it can produce, with ASCII and
Kazakh (multi-byte UTF-8) text filling each version to capacity.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hemoscan_backend.services import exporting  # noqa: E402
from hemoscan_backend.services.qr import _BLOCKS_M, _data_capacity, qr_matrix, qr_svg  # noqa: E402

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


def _decode(text: str) -> str:
    matrix = np.array(qr_matrix(text), dtype=np.uint8)
    image = np.full((len(matrix) + 8, len(matrix) + 8), 255, np.uint8)
    image[4:-4, 4:-4] = np.where(matrix, 0, 255)
    image = cv2.resize(image, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    # Two independent OpenCV decoders: the classic detector misses some valid
    # mask patterns that the ArUco-based one reads (and the other way round).
    for detector in (cv2.QRCodeDetector(), cv2.QRCodeDetectorAruco()):
        decoded = detector.detectAndDecode(image)[0]
        if decoded:
            return decoded
    return ""


@pytest.mark.parametrize("version", sorted(_BLOCKS_M))
def test_every_version_decodes_to_the_same_text(version):
    count_bits = 8 if version <= 9 else 16
    capacity = (_data_capacity(version) * 8 - 4 - count_bits) // 8
    ascii_text = ("hemoscan:CASE-2026-000001:r1:sha256:" + "0123456789abcdef" * 8)[:capacity]
    kazakh = ("Қан жағындысы ӘҒҚҢӨҰҮҺІ " * 20).encode("utf-8")[:capacity].decode("utf-8", "ignore")
    for text in (ascii_text, kazakh):
        matrix = qr_matrix(text)
        assert len(matrix) == 17 + 4 * version or len(text.encode()) < capacity
        assert _decode(text) == text


def test_too_long_a_payload_is_refused_not_truncated():
    with pytest.raises(ValueError):
        qr_matrix("x" * 300)


def test_the_svg_is_self_contained():
    svg = qr_svg("hemoscan:test")
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "<script" not in svg and "href" not in svg and "http" not in svg


def test_the_report_carries_a_seal_of_case_revision_and_hash():
    bundle = {
        "case_id": "CASE-2026-000001",
        "bundle_revision": 2,
        "integrity": {"bundle_content_sha256": "b" * 64},
    }
    html = exporting.build_html_report(bundle, fetch_artifact=lambda _path: None)
    seal = f"hemoscan:CASE-2026-000001:r2:sha256:{'b' * 64}"
    assert seal in html
    assert html.count("<svg") == 2  # header and integrity section
    assert _decode(seal) == seal


def test_a_bundle_without_a_hash_gets_no_seal():
    html = exporting.build_html_report({"case_id": "CASE-1", "integrity": {}}, fetch_artifact=lambda _path: None)
    assert "<svg" not in html and "hemoscan:CASE-1" not in html
