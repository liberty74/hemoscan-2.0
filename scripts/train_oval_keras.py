"""Train Keras model #10: normal versus oval-like RBC crops."""

from __future__ import annotations

import sys

try:
    from .keras_training_common import ClassifierSpec, PROJECT_ROOT, run_classifier_cli
except ImportError:
    from keras_training_common import ClassifierSpec, PROJECT_ROOT, run_classifier_cli


SPEC = ClassifierSpec(
    model_number=10,
    run_name="10_oval_mobilenetv3_large",
    data_root=(
        PROJECT_ROOT / "data" / "processed" / "rbc_normal_oval_classification"
    ),
    class_names=("normal", "oval"),
    architecture="mobilenet_v3_large",
    image_size=128,
    batch_size=32,
    epochs=25,
    learning_rate=1e-4,
    fine_tune_layers=24,
    dropout=0.30,
    clinical_note=(
        "Research-only morphology classifier. Training classes come from different "
        "image domains; an oval-like crop is not a confirmed hereditary diagnosis."
    ),
)


if __name__ == "__main__":
    sys.exit(run_classifier_cli(SPEC))
