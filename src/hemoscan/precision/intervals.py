"""Confidence intervals and sample-size planning for cell counts.

Everything here is closed-form or solved by bisection on a monotone function,
with no SciPy dependency: the worker, the API and the offline scripts all
import it, and none of them should pull a numerical stack in just to say how
far a percentage can be trusted.

The numbers describe *sampling* uncertainty only — how much an estimate made
from N counted cells could move if another N cells from the same smear had
been counted. They say nothing about whether a model classified those cells
correctly. A narrow interval around a biased classifier is still biased; the
report that uses these functions says so in words.
"""

from __future__ import annotations

import math
from statistics import NormalDist

DEFAULT_CONFIDENCE = 0.95

_EPS = 1e-15
_MAX_ITERATIONS = 300


def _check_confidence(confidence: float) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1.")


def _check_counts(k: float, n: float) -> None:
    if n < 0 or k < 0:
        raise ValueError("Counts cannot be negative.")
    if k > n:
        raise ValueError("Successes cannot exceed trials.")


def z_value(confidence: float = DEFAULT_CONFIDENCE) -> float:
    """Two-sided standard normal quantile, e.g. 1.959964 for 95 %."""

    _check_confidence(confidence)
    return NormalDist().inv_cdf(0.5 + confidence / 2.0)


# --------------------------------------------------------------- proportions


def wilson_interval(
    k: float, n: float, confidence: float = DEFAULT_CONFIDENCE
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion, as fractions in [0, 1].

    Chosen as the display interval because it keeps honest coverage at the
    small counts a single microscope field produces, where the textbook
    Wald interval collapses to zero width at 0 % and 100 %.
    """

    _check_confidence(confidence)
    _check_counts(k, n)
    if n == 0:
        return 0.0, 1.0
    z = z_value(confidence)
    p = k / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    spread = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    low = (centre - spread) / denominator
    high = (centre + spread) / denominator
    # Pin the exact edges: floating error must never print "-0.0 %".
    if k == 0:
        low = 0.0
    if k == n:
        high = 1.0
    return max(0.0, low), min(1.0, high)


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Lentz evaluation of the incomplete-beta continued fraction."""

    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, _MAX_ITERATIONS + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-16:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """I_x(a, b): the Beta(a, b) cumulative distribution at x."""

    if a <= 0 or b <= 0:
        raise ValueError("Beta parameters must be positive.")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = a * math.log(x) + b * math.log1p(-x) - _log_beta(a, b)
    front = math.exp(log_front)
    # The continued fraction converges fast only on one side of the mean.
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _bisect_increasing(
    function, target: float, low: float, high: float, *, tolerance: float = 1e-12
) -> float:
    """Solve function(x) = target for a non-decreasing function."""

    for _ in range(_MAX_ITERATIONS):
        middle = 0.5 * (low + high)
        if function(middle) < target:
            low = middle
        else:
            high = middle
        if high - low < tolerance:
            break
    return 0.5 * (low + high)


def beta_quantile(q: float, a: float, b: float) -> float:
    if not 0.0 <= q <= 1.0:
        raise ValueError("Quantile level must lie in [0, 1].")
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return 1.0
    return _bisect_increasing(
        lambda x: regularized_incomplete_beta(a, b, x), q, 0.0, 1.0
    )


def clopper_pearson_interval(
    k: int, n: int, confidence: float = DEFAULT_CONFIDENCE
) -> tuple[float, float]:
    """Exact (conservative) binomial interval, as fractions in [0, 1]."""

    _check_confidence(confidence)
    _check_counts(k, n)
    if n == 0:
        return 0.0, 1.0
    alpha = 1.0 - confidence
    low = 0.0 if k == 0 else beta_quantile(alpha / 2.0, k, n - k + 1)
    high = 1.0 if k == n else beta_quantile(1.0 - alpha / 2.0, k + 1, n - k)
    return low, high


# -------------------------------------------------------------------- counts


def regularized_lower_gamma(a: float, x: float) -> float:
    """P(a, x): the Gamma(a, 1) cumulative distribution at x."""

    if a <= 0:
        raise ValueError("Gamma shape must be positive.")
    if x <= 0:
        return 0.0
    log_front = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        # Series representation.
        term = 1.0 / a
        total = term
        denominator = a
        for _ in range(_MAX_ITERATIONS * 10):
            denominator += 1.0
            term *= x / denominator
            total += term
            if abs(term) < abs(total) * 1e-16:
                break
        return min(1.0, total * math.exp(log_front))
    # Continued fraction for the upper tail.
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, _MAX_ITERATIONS * 10):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-16:
            break
    return max(0.0, 1.0 - math.exp(log_front) * h)


def gamma_quantile(q: float, shape: float) -> float:
    if not 0.0 < q < 1.0:
        raise ValueError("Quantile level must lie strictly in (0, 1).")
    high = max(10.0, shape * 4.0 + 40.0)
    while regularized_lower_gamma(shape, high) < q:
        high *= 2.0
    return _bisect_increasing(
        lambda x: regularized_lower_gamma(shape, x), q, 0.0, high, tolerance=1e-10
    )


def poisson_interval(
    k: int, confidence: float = DEFAULT_CONFIDENCE
) -> tuple[float, float]:
    """Exact (Garwood) interval for the mean of a Poisson count."""

    _check_confidence(confidence)
    if k < 0:
        raise ValueError("Counts cannot be negative.")
    alpha = 1.0 - confidence
    low = 0.0 if k == 0 else gamma_quantile(alpha / 2.0, k)
    high = gamma_quantile(1.0 - alpha / 2.0, k + 1)
    return low, high


# ---------------------------------------------------------- planning helpers


def half_width(interval: tuple[float, float]) -> float:
    return (interval[1] - interval[0]) / 2.0


def required_sample_size(
    proportion: float,
    target_half_width: float,
    confidence: float = DEFAULT_CONFIDENCE,
    *,
    limit: int = 10_000_000,
) -> int:
    """Smallest N whose Wilson interval around `proportion` is narrow enough.

    Uses the same interval the screen displays, so "count N cells" and the bar
    that appears after counting them agree with each other.
    """

    _check_confidence(confidence)
    if not 0.0 <= proportion <= 1.0:
        raise ValueError("proportion must lie in [0, 1].")
    if not 0.0 < target_half_width < 0.5:
        raise ValueError("target_half_width must lie in (0, 0.5).")

    def width(n: int) -> float:
        return half_width(wilson_interval(proportion * n, n, confidence))

    low, high = 1, 1
    while width(high) > target_half_width:
        high *= 2
        if high > limit:
            return limit
    while low < high:
        middle = (low + high) // 2
        if width(middle) <= target_half_width:
            high = middle
        else:
            low = middle + 1
    return low


def detection_sample_size(
    prevalence: float, confidence: float = DEFAULT_CONFIDENCE
) -> int:
    """Cells to examine to see at least one of a kind with the given probability."""

    _check_confidence(confidence)
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must lie strictly in (0, 1).")
    return math.ceil(math.log(1.0 - confidence) / math.log1p(-prevalence))


def max_undetected_prevalence(
    n: int, confidence: float = DEFAULT_CONFIDENCE
) -> float:
    """Largest prevalence still compatible with seeing zero cells of a kind.

    The generalised "rule of three": after 300 negative cells, anything
    present in more than ~1 % of cells would very probably have shown up.
    """

    _check_confidence(confidence)
    if n <= 0:
        return 1.0
    return 1.0 - (1.0 - confidence) ** (1.0 / n)
