"""Smart stop: scan until the smear has given enough white cells (plan §2.3, §6).

The question the scan answers is "how many WBC do we need?", and the server's
Precision Engine already answers it: a formula share is reported with a
Wilson interval, so the target is the number of cells at which that interval
is narrow enough. The same arithmetic is repeated here — the deck runs without
the server's package — and a test keeps the two in step.

Two targets, the larger wins:

* ``target_half_width``: any formula share known to ±this (worst case, a 50 %
  share). ±10 % at 95 % = 93 cells, close to the customary 100-cell count.
* ``detect_prevalence``: enough cells to see at least one cell of a population
  this rare with ``confidence`` probability (1 % → 299 cells).

The scan never stops before ``min_fields`` accepted fields: cells are not
spread evenly over a smear, and a target met on two neighbouring fields
describes those fields, not the slide.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist


def _z(confidence: float) -> float:
    return NormalDist().inv_cdf(0.5 + confidence / 2.0)


def wilson_half_width(k: float, n: int, confidence: float = 0.95) -> float:
    if n <= 0:
        return 0.5
    z = _z(confidence)
    p = k / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    low, high = max(0.0, centre - spread), min(1.0, centre + spread)
    return (high - low) / 2.0


def required_cells(proportion: float, target_half_width: float, confidence: float = 0.95) -> int:
    """Smallest n whose Wilson interval around ``proportion`` is narrow enough."""

    def width(n: int) -> float:
        return wilson_half_width(proportion * n, n, confidence)

    low, high = 1, 1
    while width(high) > target_half_width:
        high *= 2
    while low < high:
        middle = (low + high) // 2
        if width(middle) <= target_half_width:
            high = middle
        else:
            low = middle + 1
    return low


def detection_cells(prevalence: float, confidence: float = 0.95) -> int:
    return math.ceil(math.log(1.0 - confidence) / math.log1p(-prevalence))


@dataclass(frozen=True)
class StopRule:
    target_half_width: float = 0.10
    detect_prevalence: float | None = None
    confidence: float = 0.95
    min_fields: int = 5

    def __post_init__(self) -> None:
        if not 0.0 < self.target_half_width < 0.5:
            raise ValueError("target_half_width must be in (0, 0.5)")
        if self.detect_prevalence is not None and not 0.0 < self.detect_prevalence < 1.0:
            raise ValueError("detect_prevalence must be in (0, 1)")
        if not 0.5 <= self.confidence < 1.0:
            raise ValueError("confidence must be in [0.5, 1)")

    @property
    def wbc_target(self) -> int:
        target = required_cells(0.5, self.target_half_width, self.confidence)
        if self.detect_prevalence:
            target = max(target, detection_cells(self.detect_prevalence, self.confidence))
        return target

    def reached(self, accepted_fields: int, wbc: int) -> bool:
        return accepted_fields >= self.min_fields and wbc >= self.wbc_target

    def describe(self) -> str:
        parts = [f"формула ±{self.target_half_width:.0%}: "
                 f"{required_cells(0.5, self.target_half_width, self.confidence)}"]
        if self.detect_prevalence:
            parts.append(f"популяция {self.detect_prevalence:.0%} видна с вероятностью {self.confidence:.0%}: "
                         f"{detection_cells(self.detect_prevalence, self.confidence)}")
        return f"Цель: {self.wbc_target} лейкоцитов ({'; '.join(parts)}), не меньше {self.min_fields} полей."

    @classmethod
    def from_params(cls, params: dict | bool | None) -> "StopRule | None":
        """``True`` → defaults; a dict → overrides; falsy → no smart stop."""

        if not params:
            return None
        if params is True:
            return cls()
        allowed = {"target_half_width", "detect_prevalence", "confidence", "min_fields"}
        return cls(**{k: v for k, v in dict(params).items() if k in allowed})
