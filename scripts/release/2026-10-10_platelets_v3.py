"""Release of the platelet pair #6/#14 2.0.0: the third candidate passed its pre-registered gate.

    python scripts/release/2026-10-10_platelets_v3.py

Gate written before the data were prepared (docs/hemoscan_2_0/RETRAINING_GATES.md,
platelets, third candidate); results in reports/evaluation_platelets/platelets_candidates_v3.md:
  1. Raabin-WBC, a fourth laboratory never trained on: 0 of 31 normal platelets
     called outliers by either model (gate <= 10 %);
  2. held-out normal platelets of the three training laboratories: BCCD 0 / 0 %,
     Zenodo 0.4 / 0.7 %, PBC 0 / 0 % (gate <= 5 %);
  3. Zenodo schistocytes: 89.3 / 89.9 % (gate >= 50 %);
  4. both models pass, so the pair is released.
The threshold is part of the model: PyTorch keeps it in the checkpoint, Keras
in threshold.json beside the model; both go into the registry too. Each swap is
transactional (scripts/swap_registered_model.py).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SWAP = ROOT / "scripts" / "swap_registered_model.py"
PT = "models/checkpoints/candidates/6_platelets_v3"
KERAS = "models/checkpoints_keras/candidates/14_platelets_v3"

PT_THRESHOLD = json.loads((ROOT / "reports/evaluation/candidates_6_platelets_v3/metrics.json").read_text(encoding="utf-8"))["anomaly_threshold"]
KERAS_THRESHOLD = json.loads((ROOT / KERAS / "threshold.json").read_text(encoding="utf-8"))["value"]

GATE = (
    "Pre-registered gate passed (docs/hemoscan_2_0/RETRAINING_GATES.md, platelets, third candidate; "
    "reports/evaluation_platelets/platelets_candidates_v3.md): 1) Raabin-WBC, unseen fourth laboratory, 0/31 outliers "
    "for both (gate <= 10 %); 2) held-out BCCD 0/0 %, Zenodo 0.4/0.7 %, PBC 0/0 % (gate <= 5 %); 3) schistocytes "
    "89.3/89.9 % (gate >= 50 %); 4) pair"
)
DATASET = ("Normal platelets of three laboratories, product crops (box + 25 %, 64 px): BCCD (official split), "
           "Zenodo 15676241 (split by field), PBC by TXL-PBC boxes (TXL-PBC split); distorted copies balanced by laboratory")
LIMITS = [
    "One-class outlier detector with no abnormal ground truth in training; not a bleeding, aggregation or "
    "thrombocytopenia test. An outlier means 'unlike the reference platelets', not a diagnosis.",
    "Unseen laboratory checked on 31 platelets only (Raabin-WBC, 0 outliers): the 95 % upper bound of the false-alarm "
    "rate there is about 11 %. A new camera still needs its own check before trusting the flag.",
    "PBC is now part of the reference, so it is no longer an external test; held-out PBC has 28 platelets.",
    "Abnormal platelets of a fifth laboratory (KU-Optofil): clusters 66-67 % flagged, giant platelets only 13-16 %. "
    "Giant platelets are mostly not flagged.",
    "Threshold is the 99th percentile of the validation reference (2 994 crops), estimated on the split that also "
    "chose the checkpoint.",
]

SWAPS = [
    ["--number", "6", "--checkpoint", f"{PT}/best.pt", "--metadata", f"{PT}/training_config.json",
     "--evaluation", "reports/evaluation/candidates_6_platelets_v3/metrics.json",
     "--dataset-manifest", "reports/dataset_manifests/platelet_crops_v3_aug.json",
     "--training-dataset", DATASET, "--training-dataset-path", "data/processed/platelet_crops_v3_aug",
     "--version", "2.0.0", "--gate", GATE, "--threshold", f"reconstruction_mse={PT_THRESHOLD}",
     *[arg for limit in LIMITS for arg in ("--limitation", limit)]],
    ["--number", "14", "--checkpoint", f"{KERAS}/best.keras", "--metadata", f"{KERAS}/metadata.json",
     "--evaluation", "reports/evaluation_keras/candidates_14_platelets_v3/evaluation.json",
     "--dataset-manifest", "reports/dataset_manifests/platelet_crops_v3_aug.json",
     "--training-dataset", DATASET, "--training-dataset-path", "data/processed/platelet_crops_v3_aug",
     "--version", "2.0.0", "--gate", GATE, "--threshold", f"reconstruction_mse={KERAS_THRESHOLD}",
     "--extra-file", f"{KERAS}/threshold.json",
     *[arg for limit in LIMITS for arg in ("--limitation", limit)]],
]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    registry = json.loads((ROOT / "configs" / "model_registry.json").read_text(encoding="utf-8"))
    released = {m["model_number"] for m in registry["models"] if m["version"] == "2.0.0"}
    for args in SWAPS:
        if int(args[1]) in released:  # re-run after a partial release: skip slots already swapped
            print(f"#{args[1]} already 2.0.0")
            continue
        result = subprocess.run([sys.executable, str(SWAP), *args], cwd=ROOT, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        print((result.stdout or result.stderr).strip().splitlines()[-1] if (result.stdout or result.stderr) else "")
        if result.returncode != 0:
            print(result.stderr[-3000:], file=sys.stderr)
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
