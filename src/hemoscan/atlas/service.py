"""HemoAtlas on one smear: every white cell compared with the atlas of confirmed cells (plan 15.1).

The pipeline hands over the smear and the canonical white-cell boxes; for each
cell the service returns how unlike the atlas it is, which type the atlas
puts it with, and the nearest confirmed reference cells — only the parts
that passed their pre-registered gate (``parts`` in configs/hemoatlas.json).

Everything is checked before use: the weights and the bank by SHA-256 against
the config, the config against the gate report it was built from. A missing or
disabled config means the step is skipped; it never stops an analysis, and its
output never lowers a status (the consensus engine only reads it).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .bank import ReferenceBank
from .backbone import embed, load_backbone, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "hemoatlas.json"
PARTS = ("unknown_object_flag", "case_rule", "second_opinion", "similar_cells")


@dataclass(frozen=True)
class AtlasConfig:
    model_id: str
    version: str
    weights_path: Path
    weights_sha256: str
    bank_path: Path
    bank_sha256: str
    threshold: float
    k_novelty: int
    k_vote: int
    k_similar: int
    crop_padding: float
    crop_size: int
    parts: dict[str, bool]

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG) -> "AtlasConfig | None":
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        parts = {name: bool(raw.get("parts", {}).get(name, False)) for name in PARTS}
        if not raw.get("enabled", False) or not any(parts.values()):
            return None
        root = path.resolve().parents[1]
        return cls(
            model_id=str(raw["model_id"]), version=str(raw["version"]),
            weights_path=root / raw["weights_path"], weights_sha256=str(raw["weights_sha256"]),
            bank_path=root / raw["bank_path"], bank_sha256=str(raw["bank_sha256"]),
            threshold=float(raw["threshold"]), k_novelty=int(raw["k"]["novelty"]),
            k_vote=int(raw["k"]["vote"]), k_similar=int(raw["k"]["similar"]),
            crop_padding=float(raw["crop"]["padding"]), crop_size=int(raw["crop"]["size"]),
            parts=parts,
        )


def white_cell_crop(image_bgr: np.ndarray, bbox: Sequence[int], padding: float, size: int) -> np.ndarray | None:
    """The product's white-cell crop, as RGB.

    Byte for byte the crop of pipeline_supervisor.crop_detection (box + margin,
    squared by reflecting the border, area or cubic resize) — the crop the
    bank and the gate were computed on; tests/test_hemoatlas.py compares the two.
    """
    left, top, right, bottom = (int(v) for v in bbox)
    pad = max(2, round(max(right - left, bottom - top) * padding))
    crop = image_bgr[max(0, top - pad):min(image_bgr.shape[0], bottom + pad),
                     max(0, left - pad):min(image_bgr.shape[1], right + pad)]
    if crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if min(h, w) < 3:
        return None
    side = max(h, w)
    y0, x0 = (side - h) // 2, (side - w) // 2
    square = cv2.copyMakeBorder(crop, y0, side - h - y0, x0, side - w - x0, cv2.BORDER_REFLECT_101)
    square = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC)
    return cv2.cvtColor(square, cv2.COLOR_BGR2RGB)


class ReferenceSimilarityService:
    def __init__(self, config: AtlasConfig) -> None:
        for path, expected in ((config.weights_path, config.weights_sha256), (config.bank_path, config.bank_sha256)):
            actual = sha256_file(path)
            if actual != expected:
                raise RuntimeError(f"{path.name}: SHA-256 {actual} differs from the config ({expected})")
        self.config = config
        self.model = load_backbone(config.weights_path, config.weights_sha256)
        data = np.load(config.bank_path, allow_pickle=False)
        self.bank = ReferenceBank(data["features"].astype(np.float32), tuple(str(x) for x in data["labels"]),
                                  tuple(str(x) for x in data["ids"]))

    def assess(self, image_bgr: np.ndarray, cells: Sequence[tuple[str, Sequence[int]]]) -> dict[str, Any]:
        """Per white cell: novelty and, by enabled part, flag, the atlas's class, similar cells."""
        cfg = self.config
        ids, crops = [], []
        for cell_id, bbox in cells:
            crop = white_cell_crop(image_bgr, bbox, cfg.crop_padding, cfg.crop_size)
            if crop is not None:
                ids.append(cell_id)
                crops.append(crop)
        result: dict[str, Any] = {
            "model_id": cfg.model_id, "version": cfg.version, "weights_sha256": cfg.weights_sha256,
            "bank_sha256": cfg.bank_sha256, "threshold": cfg.threshold, "parts": dict(cfg.parts),
            "cells": {},
        }
        if not crops:
            return result
        features = embed(self.model, crops)
        sims, idx = self.bank.neighbours(features, max(cfg.k_novelty, cfg.k_vote, cfg.k_similar))
        votes = self.bank.vote(features, cfg.k_vote)
        for row, cell_id in enumerate(ids):
            novelty = float(1.0 - sims[row, :cfg.k_novelty].mean())
            entry: dict[str, Any] = {"novelty": round(novelty, 5)}
            if cfg.parts["unknown_object_flag"]:
                entry["unknown_object"] = novelty > cfg.threshold
            if cfg.parts["second_opinion"]:
                entry["atlas_class"] = votes[row]
            if cfg.parts["similar_cells"]:
                entry["similar"] = [
                    {"reference_id": self.bank.ids[i], "label": self.bank.labels[i], "similarity": round(float(s), 4)}
                    for s, i in zip(sims[row, :cfg.k_similar], idx[row, :cfg.k_similar])
                ]
            result["cells"][cell_id] = entry
        return result


_SERVICE: ReferenceSimilarityService | None = None
_LOADED = False


def get_service(config_path: Path = DEFAULT_CONFIG) -> ReferenceSimilarityService | None:
    """One service per process; None when the step is not configured or switched off."""
    global _SERVICE, _LOADED
    if not _LOADED:
        config = AtlasConfig.load(config_path)
        _SERVICE = ReferenceSimilarityService(config) if config else None
        _LOADED = True
    return _SERVICE


def white_cells(pytorch_report: Mapping[str, Any]) -> list[tuple[str, list[int]]]:
    cells = pytorch_report.get("detector", {}).get("cells", [])
    return [(str(c["cell_id"]), [int(v) for v in c["bbox_xyxy"]]) for c in cells if c.get("class_name") == "WBC"]
