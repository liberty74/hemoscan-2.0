"""Train Keras model #13: five-class normal WBC differential."""

from __future__ import annotations

import sys

try:
    from .keras_training_common import ClassifierSpec, PROJECT_ROOT, run_classifier_cli
except ImportError:
    from keras_training_common import ClassifierSpec, PROJECT_ROOT, run_classifier_cli


SPEC = ClassifierSpec(
    model_number=13,
    run_name="13_wbc_formula_mobilenetv3_large",
    data_root=PROJECT_ROOT / "data" / "processed" / "wbc_formula",
    class_names=(
        "Basophil",
        "Eosinophil",
        "Lymphocyte",
        "Monocyte",
        "Neutrophil",
    ),
    architecture="mobilenet_v3_large",
    image_size=128,
    batch_size=32,
    epochs=25,
    learning_rate=1e-4,
    fine_tune_layers=30,
    dropout=0.35,
    clinical_note=(
        "Research-only closed-set five-class crop classifier. Percentages derived from "
        "its outputs are not a clinical CBC differential."
    ),
)


if __name__ == "__main__":
    sys.exit(run_classifier_cli(SPEC))
