"""HemoAtlas portraits (backbone features) for every cell set of the gate (computed once, cached).

    python scripts/hemoatlas_features.py            # all sets; a set already on disk is skipped

Sets (product-path crops, see scripts/build_product_crops.py and
scripts/build_hemoatlas_probes.py):

  ku_train, ku_val, ku_test    KU-Optofil patient split, nine classes
  pbc_external, pbc_dev        PBC (Barcelona), never seen by the backbone or the atlas
  zenodo_external              Zenodo 15676241 white cells
  probe_rbc, probe_platelet, probe_background, probe_ku_platelet   not white cells

Writes data/processed/hemoatlas_features/<set>.npz: features (N, 384, unit
length), labels, paths (relative to the project), plus the weights' SHA-256.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hemoscan.atlas import embed, load_backbone, sha256_file  # noqa: E402

WEIGHTS = ROOT / "models/hemoatlas/backbone/pytorch_model_s.bin"
CROPS = ROOT / "data/processed/wbc_crops"
PROBES = ROOT / "data/processed/hemoatlas_probes"
OUT = ROOT / "data/processed/hemoatlas_features"

SETS = {
    "ku_val": (CROPS / "ku" / "val", True),
    "probe_rbc": (PROBES / "rbc", False),
    "probe_platelet": (PROBES / "platelet", False),
    "probe_background": (PROBES / "background", False),
    "probe_ku_platelet": (PROBES / "ku_platelet", False),
    "zenodo_external": (CROPS / "zenodo" / "external", True),
    "pbc_external": (CROPS / "pbc" / "external", True),
    "ku_test": (CROPS / "ku" / "test", True),
    "ku_train": (CROPS / "ku" / "train", True),
    "pbc_dev": (CROPS / "pbc" / "dev", True),
}


def listing(folder: Path, by_class: bool) -> tuple[list[Path], list[str]]:
    if by_class:
        paths = sorted(folder.glob("*/*.jpg"))
        return paths, [p.parent.name for p in paths]
    paths = sorted(folder.glob("*.jpg"))
    return paths, [folder.name] * len(paths)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    weights_sha = sha256_file(WEIGHTS)
    model = load_backbone(WEIGHTS)
    only = set(sys.argv[1:])
    for name, (folder, by_class) in SETS.items():
        target = OUT / f"{name}.npz"
        if (only and name not in only) or target.exists():
            continue
        paths, labels = listing(folder, by_class)
        start = time.perf_counter()
        features = []
        for i in range(0, len(paths), 256):
            crops = [np.asarray(Image.open(p).convert("RGB")) for p in paths[i:i + 256]]
            features.append(embed(model, crops, batch_size=32))
            print(f"{name}: {min(i + 256, len(paths))}/{len(paths)}", flush=True)
        features = np.concatenate(features) if features else np.zeros((0, 384), np.float32)
        np.savez_compressed(target, features=features.astype(np.float32), labels=np.array(labels),
                            paths=np.array([p.relative_to(ROOT).as_posix() for p in paths]),
                            weights_sha256=weights_sha)
        print(f"{name}: {len(paths)} cells, {1000 * (time.perf_counter() - start) / max(1, len(paths)):.0f} ms per cell",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
