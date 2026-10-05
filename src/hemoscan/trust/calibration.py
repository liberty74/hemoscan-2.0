"""Calibration of classifier probabilities (HemoScan 2.0 Trust Layer).

A probability is only useful to a reviewer if it means what it says: of all the
cells a model scores at 0.9, about 90 % should be what it claims. This module
measures that on held-out predictions and nothing else.

* ``reliability`` — top-label reliability curve, expected and maximum
  calibration error (Guo et al., 2017), multi-class Brier score (Brier, 1950)
  and negative log-likelihood.
* ``fit_temperature`` / ``apply_temperature`` — temperature scaling (Guo et
  al., 2017): one scalar, fitted on a calibration split, that sharpens or
  softens the whole distribution without changing the argmax.

Temperature is *reported*, never applied to a production output: the models,
their thresholds and the Consensus Engine are unchanged.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float


@dataclass(frozen=True)
class Reliability:
    n: int
    accuracy: float
    ece: float
    mce: float
    brier: float
    nll: float
    bins: tuple[ReliabilityBin, ...]

    def to_dict(self, digits: int = 4) -> dict:
        out = asdict(self)
        for key in ("accuracy", "ece", "mce", "brier", "nll"):
            out[key] = round(out[key], digits)
        out["bins"] = [
            {k: (round(v, digits) if isinstance(v, float) else v) for k, v in b.items()}
            for b in out["bins"]
        ]
        return out


def _check(probs: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError("probs must be (n, k) with k >= 2")
    if labels.shape != (probs.shape[0],):
        raise ValueError("labels must be (n,)")
    if probs.shape[0] == 0:
        raise ValueError("no predictions")
    if labels.min() < 0 or labels.max() >= probs.shape[1]:
        raise ValueError("label index out of range")
    return probs, labels


def reliability(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Reliability:
    """Top-label reliability with ``n_bins`` equal-width confidence bins.

    Bin ``i`` holds confidences in ``(i/n, (i+1)/n]``; the first bin also takes
    an exact 0. ECE is the count-weighted mean gap between accuracy and
    confidence, MCE the largest gap over non-empty bins.
    """
    probs, labels = _check(probs, labels)
    n, k = probs.shape
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.ceil(confidence * n_bins).astype(np.int64) - 1, 0, n_bins - 1)
    bins: list[ReliabilityBin] = []
    ece = 0.0
    mce = 0.0
    for b in range(n_bins):
        mask = index == b
        count = int(mask.sum())
        if count == 0:
            bins.append(ReliabilityBin(float(edges[b]), float(edges[b + 1]), 0, 0.0, 0.0))
            continue
        conf = float(confidence[mask].mean())
        acc = float(correct[mask].mean())
        gap = abs(acc - conf)
        ece += count / n * gap
        mce = max(mce, gap)
        bins.append(ReliabilityBin(float(edges[b]), float(edges[b + 1]), count, conf, acc))

    onehot = np.zeros_like(probs)
    onehot[np.arange(n), labels] = 1.0
    brier = float(((probs - onehot) ** 2).sum(axis=1).mean())
    nll = float(-np.log(np.clip(probs[np.arange(n), labels], EPS, 1.0)).mean())
    return Reliability(
        n=n,
        accuracy=float(correct.mean()),
        ece=float(ece),
        mce=float(mce),
        brier=brier,
        nll=nll,
        bins=tuple(bins),
    )


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Re-scale a probability vector as ``softmax(log p / T)``.

    The stored outputs are probabilities, not logits; ``log p`` recovers the
    logits up to an additive constant per row, which softmax ignores.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = np.log(np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def _nll(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], EPS, 1.0)).mean())


def fit_temperature(
    probs: np.ndarray,
    labels: np.ndarray,
    lower: float = 0.05,
    upper: float = 20.0,
    iterations: int = 80,
) -> float:
    """Temperature minimising NLL on ``(probs, labels)``, by golden section on log T."""
    probs, labels = _check(probs, labels)
    a, b = math.log(lower), math.log(upper)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - ratio * (b - a)
    d = a + ratio * (b - a)
    fc = _nll(apply_temperature(probs, math.exp(c)), labels)
    fd = _nll(apply_temperature(probs, math.exp(d)), labels)
    for _ in range(iterations):
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = _nll(apply_temperature(probs, math.exp(c)), labels)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = _nll(apply_temperature(probs, math.exp(d)), labels)
    return float(math.exp((a + b) / 2.0))
