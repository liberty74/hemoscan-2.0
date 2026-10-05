"""Train Keras model #9: normal versus sickle-like RBC crops."""

from __future__ import annotations

import sys

try:
    from .keras_training_common import ClassifierSpec, PROJECT_ROOT, run_classifier_cli
except ImportError:
    from keras_training_common import ClassifierSpec, PROJECT_ROOT, run_classifier_cli


SPEC = ClassifierSpec(
    model_number=9,
    run_name="9_sickle_mobilenetv3_large",
    data_root=PROJECT_ROOT / "data" / "processed" / "rbc_shape_classification",
    class_names=("normal", "sickle"),
    architecture="mobilenet_v3_large",
    image_size=128,
    batch_size=32,
    epochs=20,
    learning_rate=1e-4,
    fine_tune_layers=24,
    dropout=0.30,
    clinical_note=(
        "Research-only morphology classifier. A sickle-like crop is not a confirmed "
        "diagnosis of sickle-cell disease."
    ),
)


if __name__ == "__main__":
    sys.exit(run_classifier_cli(SPEC))
