"""Put HemoAtlas into the product (plan 15.1), parts as the gate decided.

    python scripts/release/2026-10-10_hemoatlas.py [--owner-decision "..."]

Reads the gate report (reports/evaluation_hemoatlas/hemoatlas_gate.json) and
switches on only the parts it passed. Item E (speed) failed before the quality
check, so nothing is switched on without the product owner's recorded decision
(--owner-decision, written into the config and the gate document's history).

Writes:
  models/hemoatlas/bank_ku_train.npz             features (float32, unit), labels, ids of the bank
  models/hemoatlas/reference_cells.zip           one 96 px JPEG per bank cell, named by id
  models/hemoatlas/bank_manifest.json            id -> source crop, counts, SHA-256s
  configs/hemoatlas.json                         what the pipeline and the API read
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hemoscan.atlas import EXPECTED_SHA256, sha256_file  # noqa: E402

FEATURES = ROOT / "data/processed/hemoatlas_features/ku_train.npz"
GATE = ROOT / "reports/evaluation_hemoatlas/hemoatlas_gate.json"
FOLDER = ROOT / "models/hemoatlas"
CONFIG = ROOT / "configs/hemoatlas.json"
PART_OF = {"A_unknown_object_flag": "unknown_object_flag", "B_case_rule": "case_rule",
           "C_second_opinion": "second_opinion", "D_similar_cells": "similar_cells"}


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner-decision", default="", help="the product owner's words, if item E (speed) is overridden")
    args = ap.parse_args()

    gate = json.loads(GATE.read_text(encoding="utf-8"))
    parts = {PART_OF[k]: bool(v) for k, v in gate["passed"].items() if k in PART_OF}
    speed_ok = bool(gate["passed"].get("E_speed"))
    enabled = any(parts.values()) and (speed_ok or bool(args.owner_decision.strip()))

    data = np.load(FEATURES, allow_pickle=False)
    if str(data["weights_sha256"]) != EXPECTED_SHA256 or gate["weights_sha256"] != EXPECTED_SHA256:
        raise SystemExit("features or gate report come from other weights")
    labels = [str(x) for x in data["labels"]]
    sources = [str(x) for x in data["paths"]]
    ids = [f"ku{i:05d}" for i in range(len(labels))]

    bank = FOLDER / "bank_ku_train.npz"
    np.savez_compressed(bank, features=data["features"].astype(np.float32), labels=np.array(labels), ids=np.array(ids))

    thumbs = FOLDER / "reference_cells.zip"
    with zipfile.ZipFile(thumbs, "w", compression=zipfile.ZIP_STORED) as zf:
        for cell_id, source in zip(ids, sources):
            with Image.open(ROOT / source) as image:
                buffer = io.BytesIO()
                image.convert("RGB").resize((96, 96), Image.BILINEAR).save(buffer, "JPEG", quality=85)
            info = zipfile.ZipInfo(f"{cell_id}.jpg", date_time=(2026, 10, 10, 0, 0, 0))
            zf.writestr(info, buffer.getvalue())

    manifest = {
        "bank": "KU-Optofil train split, product-path crops (data/processed/wbc_crops/ku/train)",
        "source": "KU-Optofil PBC, Zenodo 17333317, CC BY 4.0",
        "counts": dict(sorted(Counter(labels).items())),
        "ids": dict(zip(ids, sources)),
        "bank_sha256": sha256_file(bank),
        "thumbnails_sha256": sha256_file(thumbs),
    }
    (FOLDER / "bank_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    config = {
        "schema_version": "1.0.0",
        "enabled": enabled,
        "model_id": "hemoatlas",
        "name": "HemoAtlas — атлас эталонных клеток HemoScan",
        "version": "1.0.0",
        "backbone": {"name": "DinoBloom-S", "authors": "Koch et al., MICCAI 2024",
                     "source": "huggingface.co/MarrLab/DinoBloom, revision e025b68", "license": "Apache-2.0",
                     "notice": "models/hemoatlas/backbone/NOTICE.md", "weights_changed": False},
        "weights_path": rel(FOLDER / "backbone" / "pytorch_model_s.bin"),
        "weights_sha256": sha256_file(FOLDER / "backbone" / "pytorch_model_s.bin"),
        "bank_path": rel(bank),
        "bank_sha256": manifest["bank_sha256"],
        "thumbnails": {"path": rel(thumbs), "sha256": manifest["thumbnails_sha256"],
                       "source": manifest["source"], "license": "CC BY 4.0"},
        "threshold": gate["threshold_cosine_distance"],
        "percentile": gate["percentile"],
        "k": gate["k"],
        "crop": {"padding": 0.08, "size": 128, "same_as": "pipeline_supervisor.crop_detection (white cell)"},
        "parts": parts,
        "gate": {"rule": "docs/hemoscan_2_0/RETRAINING_GATES.md, HemoAtlas (DinoBloom section)",
                 "report": rel(GATE), "report_sha256": sha256_file(GATE), "passed": gate["passed"]},
        "owner_decision": args.owner_decision.strip() or None,
        "changes_status": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    CONFIG.write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"enabled": enabled, "parts": parts, "bank_cells": len(ids)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
