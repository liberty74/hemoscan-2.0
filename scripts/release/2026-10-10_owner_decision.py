"""Release of 10 October 2026 by the product owner's decision (below the pre-registered gates).

    python scripts/release/2026-10-10_owner_decision.py

The owner approved both after seeing the figures (docs/hemoscan_2_0/RETRAINING_GATES.md):
  - detector #0/#8 2.1.0 (D11): sickle cells found on the Uganda test pictures
    53.8 % vs 28.0 % (gate 60 %); BCCD 0.904, Zenodo 0.955; export equal;
  - sickle #1/#9 2.0.0: PyTorch passed every item; Keras failed item 1
    (71.9 % < 80 %); as a pair in the product 87.7 % found vs 75.4 %, false
    flags 0.1 % vs 2.3 %, Elsafty 4.5 % vs 9.4 %; end to end with the new
    detector 48.3 % vs 20.8 % of the authors' cells, negative pictures Yellow
    0 % vs 20 %.
Each swap is transactional (scripts/swap_registered_model.py): a failure puts
that slot back. The sickle Yellow line (1 %) ships in the same commit.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SWAP = ROOT / "scripts" / "swap_registered_model.py"

DETECTOR_GATE = (
    "Owner decision 10 Oct 2026 (docs/hemoscan_2_0/RETRAINING_GATES.md, D11 detector): released below gate item 1 - "
    "sickle cells found on the Uganda test pictures 53.8 % vs 28.0 % for 2.0.0, gate 60 %; item 2 passed (BCCD 0.904 "
    ">= 0.892, Zenodo 0.955 >= 0.929); item 3 passed (export equal to 0.000)"
)
SICKLE_GATE = (
    "Owner decision 10 Oct 2026 (docs/hemoscan_2_0/RETRAINING_GATES.md, sickle, Uganda set): pair released below rule 5 - "
    "PyTorch 1_sickle_uganda passed items 1-4; Keras 9_sickle_uganda_v2 failed item 1 (71.9 % < 80 %). As a pair in the "
    "product: 87.7 % found vs 75.4 %, false flags on negative pictures 0.1 % vs 2.3 %, Elsafty 4.5 % vs 9.4 %; end to end "
    "with detector 2.1.0: 48.3 % vs 20.8 % of the authors' cells, negative pictures Yellow 0 % vs 20 %"
)
SICKLE_LIMITS = [
    "Released by the product owner below the pre-registered pair rule (the Keras twin found 71.9 % of sickle cells, rule 80 %).",
    "Trained and tested on the Uganda pictures (Kaggle, Tushabe et al., ODbL; two stains, phone camera through the eyepiece); "
    "no patient ids, so pictures are split in blocks of 10 consecutive numbers; the authors may not have boxed every sickle cell.",
    "Elsafty (another laboratory, no sickle cells): teardrops and fragments are the shapes most often called sickle.",
    "Most sickle cells are still missed by the detector before this model sees them (audit D11).",
    "Ships with the sickle Yellow line of 1 % of red cells (other shapes keep 5 %).",
]

SWAPS = [
    ["--number", "0", "--checkpoint", "models/checkpoints/candidates/0_detector_sickle/weights/best.pt",
     "--metadata", "models/checkpoints/candidates/0_detector_sickle/args.yaml",
     "--evaluation", "models/checkpoints/candidates/0_detector_sickle/results.csv",
     "--dataset-manifest", "reports/dataset_manifests/detector_sickle.json",
     "--training-dataset", "BCCD (official split) + Zenodo 15676241 fields + Uganda sickle-cell pictures (train blocks; "
                           "authors' sickle boxes, other cells pseudo-labelled by 2.0.0), 640 px tiles at 1.6x",
     "--training-dataset-path", "data/processed/detector_sickle", "--version", "2.1.0", "--gate", DETECTOR_GATE,
     "--limitation", "Released by the product owner below the pre-registered gate: finds 53.8 % of the authors' boxed sickle "
                     "cells on the Uganda test pictures (2.0.0: 28.0 %; gate 60 %); the rest never reach the sickle classifier (D11).",
     "--limitation", "Held-out tests (square 640 letterbox): BCCD official test mAP50 0.904 (2.0.0: 0.912; red cells 0.791 vs "
                     "0.817), Zenodo 15676241 held-out fields 0.955 (split by field without slide numbers, may be optimistic).",
     "--limitation", "Non-sickle cells of the Uganda pictures were labelled by detector 2.0.0 (pseudo-labels); the authors' "
                     "sickle boxes are wider than the cells, so sickle boxes may be wide.",
     "--limitation", "Frames must reach the detector at its scale (red cell about 64 px at 640); the CyberDeck resamples to "
                     "analysis_um_per_px and the PyTorch brain adds frame_scale_too_small when a 2x probe finds many more cells."],
    ["--number", "8", "--checkpoint", "models/checkpoints_keras/candidates/8_detector_sickle/saved_model",
     "--metadata", "models/checkpoints_keras/candidates/8_detector_sickle/metadata.json",
     "--evaluation", "reports/evaluation_keras/candidates_8_detector_sickle/export_manifest.json",
     "--dataset-manifest", "reports/dataset_manifests/detector_sickle.json",
     "--training-dataset", "TensorFlow export of detector #0 v2.1.0", "--training-dataset-path", "data/processed/detector_sickle",
     "--version", "2.1.0", "--gate", DETECTOR_GATE,
     "--limitation", "TensorFlow SavedModel export of #0 v2.1.0; mAP50 equal to the PyTorch source on both held-out tests "
                     "(0.904 BCCD, 0.955 Zenodo). Agreement of #0 and #8 is the same detector twice, not independent confirmation.",
     "--limitation", "Released by the product owner below the D11 gate, like #0 (sickle cells found 53.8 %, gate 60 %)."],
    ["--number", "1", "--checkpoint", "models/checkpoints/candidates/1_sickle_uganda/best.pt",
     "--metadata", "models/checkpoints/candidates/1_sickle_uganda/training_config.json",
     "--evaluation", "reports/registry_evaluations/pt_1_sickle_uganda.json",
     "--dataset-manifest", "reports/dataset_manifests/sickle_uganda.json",
     "--training-dataset", "Uganda sickle-cell pictures (Kaggle, Tushabe et al., ODbL), product-path crops of detector #0 1.0.0",
     "--training-dataset-path", "data/processed/sickle_uganda", "--version", "2.0.0", "--gate", SICKLE_GATE,
     *[arg for limit in SICKLE_LIMITS for arg in ("--limitation", limit)]],
    ["--number", "9", "--checkpoint", "models/checkpoints_keras/candidates/9_sickle_uganda_v2_ordered/best.keras",
     "--metadata", "models/checkpoints_keras/candidates/9_sickle_uganda_v2_ordered/metadata.json",
     "--evaluation", "reports/registry_evaluations/keras_9_sickle_uganda_v2.json",
     "--dataset-manifest", "reports/dataset_manifests/sickle_uganda.json",
     "--training-dataset", "Uganda sickle-cell pictures (Kaggle, Tushabe et al., ODbL), product-path crops of detector #0 1.0.0; "
                           "backbone of registered #9, class weights square-rooted",
     "--training-dataset-path", "data/processed/sickle_uganda", "--version", "2.0.0", "--gate", SICKLE_GATE,
     *[arg for limit in SICKLE_LIMITS for arg in ("--limitation", limit)]],
]


def main() -> int:
    for args in SWAPS:
        result = subprocess.run([sys.executable, str(SWAP), *args], cwd=ROOT, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        print((result.stdout or result.stderr).strip().splitlines()[-1] if (result.stdout or result.stderr) else "")
        if result.returncode != 0:
            print(result.stderr[-3000:], file=sys.stderr)
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
