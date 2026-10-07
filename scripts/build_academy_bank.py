"""Cell bank for the Academy (plan §13): real cells with expert labels from open datasets.

    python scripts/build_academy_bank.py

writes 30 cells per class to src/hemoscan_backend/academy_bank/ (served by
/api/academy, the answer stays on the server) and 6 per class to
frontend/public/demo/academy/ (the demo site checks answers in the browser).

Sources, both CC BY 4.0 (attribution in academy_bank/ATTRIBUTION.md):
  PBC, Barcelona            data/raw/pbc/<class>/*.jpg        eight classes
  KU-Optofil PBC            data/processed/wbc_formula_v2/    blasts, reactive lymphocytes and
                                                              a third of every other class
Get them with scripts/fetch_open_datasets.py and scripts/prepare_wbc_formula_v2.py.

Subtypes the source labels (band vs segmented neutrophil; promyelocyte,
myelocyte, metamyelocyte) are sampled evenly and kept, so the feedback can
say which one it was. KU cells are spread over as many patients as possible.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PBC = ROOT / "data" / "raw" / "pbc"
KU = ROOT / "data" / "processed" / "wbc_formula_v2"
BANK = ROOT / "src" / "hemoscan_backend" / "academy_bank"
DEMO = ROOT / "frontend" / "public" / "demo" / "academy"

SOURCES = {
    "pbc": {
        "title": "PBC dataset normal DIB (Hospital Clinic de Barcelona)",
        "citation": "Acevedo A. et al. A dataset of microscopic peripheral blood cell images for development "
                    "of automatic recognition systems. Data in Brief 30 (2020) 105474. doi:10.17632/snkd93bnjr.1",
        "license": "CC BY 4.0",
    },
    "ku": {
        "title": "KU-Optofil peripheral blood cell dataset",
        "citation": "KU-Optofil PBC dataset, Zenodo record 17333317, https://zenodo.org/records/17333317",
        "license": "CC BY 4.0",
    },
}
# bank cell code -> where its cells come from. Blasts and reactive lymphocytes
# exist only in KU-Optofil, whose stain looks different; the other classes take
# a third of their cells from KU too, so the look of a lab never gives the answer.
CELLS = {
    "neutrophil": [("pbc", "neutrophil"), ("ku", "Neutrophil")],
    "eosinophil": [("pbc", "eosinophil"), ("ku", "Eosinophil")],
    "basophil": [("pbc", "basophil"), ("ku", "Basophil")],
    "lymphocyte": [("pbc", "lymphocyte"), ("ku", "Lymphocyte")],
    "monocyte": [("pbc", "monocyte"), ("ku", "Monocyte")],
    "ig": [("pbc", "ig"), ("ku", "ImmatureGranulocyte")],
    "erythroblast": [("pbc", "erythroblast"), ("ku", "Erythroblast")],
    "platelet": [("pbc", "platelet")],
    "blast": [("ku", "Blast")],
    "reactive_lymphocyte": [("ku", "ReactiveLymphocyte")],
}
KU_SHARE = 1 / 3
# PBC file-name prefixes that name a subtype; files with a bare class prefix are left out
SUBTYPES = {"SNE": "segmented", "BNE": "band", "PMY": "promyelocyte", "MY": "myelocyte", "MMY": "metamyelocyte"}
UNSPECIFIED = {"NEUTROPHIL", "IG"}
SIZE = 240


def _candidates(source: str, folder: str) -> list[tuple[Path, str | None]]:
    if source == "pbc":
        out = []
        for path in sorted((PBC / folder).glob("*.jpg")):
            prefix = path.name.split("_")[0]
            if prefix not in UNSPECIFIED:
                out.append((path, SUBTYPES.get(prefix)))
        return out
    return [(path, None) for path in sorted(KU.glob(f"*/{folder}/*.jpg"))]


def _pick(source: str, folder: str, count: int, rng: random.Random) -> list[tuple[Path, str | None]]:
    # Round-robin over groups so each is represented: subtypes for PBC, patients
    # for KU (its file names start with the patient id; blasts come from few patients).
    groups: dict[str | None, list] = {}
    for item in _candidates(source, folder):
        key = item[0].name.split("_")[0] if source == "ku" else item[1]
        groups.setdefault(key, []).append(item)
    for members in groups.values():
        rng.shuffle(members)
    picked, keys = [], sorted(groups, key=str)
    rng.shuffle(keys)
    while len(picked) < count and any(groups.values()):
        for key in keys:
            if groups[key] and len(picked) < count:
                picked.append(groups[key].pop())
    return picked


def _pick_cell(cell: str, count: int, rng: random.Random) -> list[tuple[str, Path, str | None]]:
    sources = CELLS[cell]
    ku = round(count * KU_SHARE)
    counts = [count] if len(sources) == 1 else [count - ku, ku]      # (pbc, ku)
    picked = []
    for (source, folder), n in zip(sources, counts):
        picked += [(source, path, subtype) for path, subtype in _pick(source, folder, n, rng)]
    rng.shuffle(picked)
    return picked


def _encode(path: Path) -> bytes:
    image = Image.open(path).convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    if side > SIZE:
        image = image.resize((SIZE, SIZE), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85, optimize=True)
    return buffer.getvalue()


def _attribution() -> str:
    lines = ["# Academy cell bank: sources", "",
             "Cells for the training quiz (plan §13). Labels are the source datasets' expert labels.", ""]
    for key, src in SOURCES.items():
        lines += [f"## {src['title']} (`{key}`)", "", src["citation"], "", f"License: {src['license']}. "
                  "Images were centre-cropped, resized and re-encoded as JPEG; no other changes.", ""]
    return "\n".join(lines)


def build(per_class: int, demo_per_class: int, seed: int) -> dict:
    missing = [f"{s}/{f}" for c in CELLS for s, f in CELLS[c] if not _candidates(s, f)]
    if missing:
        raise SystemExit(f"no source images for {missing}; see the module docstring")
    rng = random.Random(seed)
    for target in (BANK / "images", DEMO):
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
    items, demo_items = [], []
    for cell in CELLS:
        for n, (source, path, subtype) in enumerate(_pick_cell(cell, per_class, rng)):
            data = _encode(path)
            item_id = hashlib.sha256(data).hexdigest()[:16]
            (BANK / "images" / f"{item_id}.jpg").write_bytes(data)
            item = {"id": item_id, "cell": cell, "subtype": subtype, "source": source}
            items.append({**item, "origin": path.name})
            if n < demo_per_class:
                (DEMO / f"{item_id}.jpg").write_bytes(data)
                demo_items.append(item)
    bank = {"seed": seed, "per_class": per_class, "sources": SOURCES, "items": items}
    (BANK / "bank.json").write_text(json.dumps(bank, ensure_ascii=False, indent=1), encoding="utf-8")
    (BANK / "ATTRIBUTION.md").write_text(_attribution(), encoding="utf-8")
    (DEMO / "bank.json").write_text(json.dumps({"sources": SOURCES, "items": demo_items}, indent=1),
                                    encoding="utf-8")
    return {"items": len(items), "demo": len(demo_items)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=30)
    parser.add_argument("--demo-per-class", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    print(build(args.per_class, args.demo_per_class, args.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
