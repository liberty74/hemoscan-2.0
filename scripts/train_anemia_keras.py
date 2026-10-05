"""Train Keras model #11: binary Anemic versus Healthy patch classifier."""

from __future__ import annotations

import sys

try:
    from .keras_training_common import ClassifierSpec, PROJECT_ROOT, run_classifier_cli
except ImportError:
    from keras_training_common import ClassifierSpec, PROJECT_ROOT, run_classifier_cli


SPEC = ClassifierSpec(
    model_number=11,
    run_name="11_anemia_keras",
    data_root=PROJECT_ROOT / "data" / "processed" / "anemia_classification",
    class_names=("Anemic", "Healthy"),
    architecture="mobilenet_v3_small",
    loss_name="binary_crossentropy",
    default_cpu=True,
    image_size=128,
    batch_size=32,
    epochs=20,
    learning_rate=1e-4,
    fine_tune_layers=18,
    dropout=0.30,
    clinical_note=(
        "Research-only binary AneRBC patch classifier. Output index 0 is Anemic and "
        "index 1 is Healthy; morphology alone does not establish a clinical anemia "
        "diagnosis or severity."
    ),
)


if __name__ == "__main__":
    sys.exit(run_classifier_cli(SPEC))
