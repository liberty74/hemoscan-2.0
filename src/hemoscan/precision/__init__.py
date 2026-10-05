"""Precision Engine: sampling uncertainty for every number HemoScan shows."""

from .intervals import (
    DEFAULT_CONFIDENCE,
    beta_quantile,
    clopper_pearson_interval,
    detection_sample_size,
    gamma_quantile,
    half_width,
    max_undetected_prevalence,
    poisson_interval,
    regularized_incomplete_beta,
    regularized_lower_gamma,
    required_sample_size,
    wilson_interval,
    z_value,
)
from .report import (
    DEFAULT_TARGET_HALF_WIDTH,
    MANUAL_DIFFERENTIAL_CELLS,
    SCHEMA_VERSION,
    precision_report,
)

__all__ = [
    "DEFAULT_CONFIDENCE",
    "DEFAULT_TARGET_HALF_WIDTH",
    "MANUAL_DIFFERENTIAL_CELLS",
    "SCHEMA_VERSION",
    "beta_quantile",
    "clopper_pearson_interval",
    "detection_sample_size",
    "gamma_quantile",
    "half_width",
    "max_undetected_prevalence",
    "poisson_interval",
    "precision_report",
    "regularized_incomplete_beta",
    "regularized_lower_gamma",
    "required_sample_size",
    "wilson_interval",
    "z_value",
]
