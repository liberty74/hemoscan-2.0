"""HemoScan 2.0 Trust Layer: calibration and conformal prediction sets.

Read-only context for the reviewer. Nothing in this package changes a model
output, a threshold or a consensus status.
"""

from .calibration import Reliability, ReliabilityBin, apply_temperature, fit_temperature, reliability
from .conformal import (
    ConformalCalibration,
    calibrate,
    class_thresholds,
    conformal_threshold,
    min_calibration_size,
    prediction_set,
    prediction_sets,
    split_indices,
)

__all__ = [
    "ConformalCalibration",
    "Reliability",
    "ReliabilityBin",
    "apply_temperature",
    "calibrate",
    "class_thresholds",
    "conformal_threshold",
    "fit_temperature",
    "min_calibration_size",
    "prediction_set",
    "prediction_sets",
    "reliability",
    "split_indices",
]
