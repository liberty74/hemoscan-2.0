"""Train Keras model #12: ALL-like versus HEM reference WBC crops."""

from __future__ import annotations

import sys

try:
    from .keras_training_common import ClassifierSpec, PROJECT_ROOT, run_classifier_cli
except ImportError:
    from keras_training_common import ClassifierSpec, PROJECT_ROOT, run_classifier_cli


SPEC = ClassifierSpec(
    model_number=12,
    run_name="12_leukemia_densenet121",
    data_root=PROJECT_ROOT / "data" / "processed" / "leukemia_classification",
    class_names=("all", "hem"),
    architecture="densenet121",
    image_size=128,
    batch_size=16,
    epochs=20,
    learning_rate=7e-5,
    fine_tune_layers=24,
    dropout=0.40,
    clinical_note=(
        "Research-only C-NMC classifier. Output index 0 is P(ALL-like) and index 1 "
        "is P(hem); neither output confirms or excludes leukemia."
    ),
)


if __name__ == "__main__":
    sys.exit(run_classifier_cli(SPEC))
