"""Split conformal prediction sets (HemoScan 2.0 Trust Layer).

Turns a classifier's probability vector into a *set* of labels that contains
the true label with probability at least ``1 - alpha`` (Vovk, Gammerman &
Shafer, 2005; Angelopoulos & Bates, 2021, "A Gentle Introduction to Conformal
Prediction and Distribution-Free Uncertainty Quantification").

Score: ``s = 1 - p_true`` (least ambiguous set-valued classifier, Sadinle, Lei
& Wasserman, 2019). Thresholds are class-conditional ("Mondrian", Vovk et al.
2005, ch. 4): for each class ``j`` the threshold ``q_j`` is the
``ceil((n_j + 1)(1 - alpha))``-th smallest score among calibration cells whose
true class is ``j``, and a cell's set is every label with ``p_j >= 1 - q_j``.
That makes the guarantee hold for every true class separately — a rare, critical
class cannot be sacrificed to a good average. The top label is always kept, so
a set is never empty; that only adds labels, so coverage can only go up.

How to read a set:
    one label   — a confident call at this level;
    two or more — the model cannot separate these labels at this level; the
                  cell needs a human look.

What the guarantee is and is not:
    * per true class, on average over cells of that class — not for any one
      cell. A class with fewer calibration cells than the level needs
      (19 at 95 %) cannot carry its own guarantee; it falls back to the pooled
      threshold of all classes and is listed in ``pooled_classes`` so the
      report never claims a per-class guarantee it does not have;
    * valid only for cells exchangeable with the calibration data, i.e. the
      public test split the model was evaluated on. A new microscope, stain or
      population needs its own calibration set.

Nothing here changes a model output, a threshold or a consensus status.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile of nonconformity ``scores``.

    Returns 1.0 (every label passes) when there are too few calibration points
    for the requested level, which is the honest answer rather than an error.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    n = scores.size
    if n == 0:
        raise ValueError("no calibration scores")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return 1.0
    return float(scores[k - 1])


def min_calibration_size(alpha: float) -> int:
    """Fewest calibration scores for which the ``1 - alpha`` quantile exists."""
    n = 1
    while math.ceil((n + 1) * (1.0 - alpha)) > n:
        n += 1
    return n


def class_thresholds(
    probs: np.ndarray, labels: np.ndarray, alpha: float
) -> tuple[np.ndarray, list[int]]:
    """Per-class thresholds ``q_j`` and the classes that had to be pooled.

    A class with too few calibration cells takes the pooled threshold over all
    calibration cells instead of ``q_j = 1`` (which would put it in every set
    and make every cell look ambiguous).
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    pooled_q = conformal_threshold(1.0 - probs[np.arange(labels.size), labels], alpha)
    need = min_calibration_size(alpha)
    out = np.full(probs.shape[1], pooled_q, dtype=np.float64)
    pooled: list[int] = []
    for j in range(probs.shape[1]):
        scores = 1.0 - probs[labels == j, j]
        if scores.size >= need:
            out[j] = conformal_threshold(scores, alpha)
        else:
            pooled.append(j)
    return out, pooled


def prediction_set(probs: np.ndarray, qhat: np.ndarray | float) -> list[int]:
    """Indices of labels in the conformal set for one probability vector.

    ``qhat`` is one threshold per class (or a single shared one).
    """
    probs = np.asarray(probs, dtype=np.float64)
    keep = {int(j) for j in np.flatnonzero(probs >= 1.0 - np.asarray(qhat, dtype=np.float64))}
    keep.add(int(probs.argmax()))
    return sorted(keep)


def prediction_sets(probs: np.ndarray, qhat: np.ndarray | float) -> np.ndarray:
    """Boolean membership matrix ``(n, k)`` for many vectors at once."""
    probs = np.asarray(probs, dtype=np.float64)
    member = probs >= 1.0 - np.asarray(qhat, dtype=np.float64)[None, ...]
    member[np.arange(probs.shape[0]), probs.argmax(axis=1)] = True
    return member


@dataclass(frozen=True)
class ConformalCalibration:
    alpha: float
    qhat: dict[str, float]
    n_calibration: int
    n_calibration_per_class: dict[str, int]
    pooled_classes: list[str]
    n_evaluation: int
    coverage: float
    mean_set_size: float
    singleton_rate: float
    class_coverage: dict[str, float]
    set_size_counts: dict[str, int]
    repeated_split_coverage_mean: float
    repeated_split_coverage_p05: float
    repeated_split_worst_class_mean: float
    repeated_splits: int

    def to_dict(self, digits: int = 4) -> dict:
        out = asdict(self)
        for key, value in out.items():
            if key == "qhat":
                continue  # shipped at full precision so every consumer gets the same sets
            if isinstance(value, float):
                out[key] = round(value, digits)
        out["class_coverage"] = {k: round(v, digits) for k, v in self.class_coverage.items()}
        return out


def split_indices(n: int, cal_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.random.default_rng(seed).permutation(n)
    cut = int(round(n * cal_fraction))
    if cut < 1 or cut >= n:
        raise ValueError("calibration split leaves an empty side")
    return order[:cut], order[cut:]


def _coverage(probs: np.ndarray, labels: np.ndarray, qhat: np.ndarray) -> np.ndarray:
    member = prediction_sets(probs, qhat)
    return member[np.arange(labels.size), labels]


def calibrate(
    probs: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    alpha: float,
    seed: int,
    cal_fraction: float = 0.5,
    repeats: int = 200,
) -> ConformalCalibration:
    """Fit per-class ``q_j`` on one split and measure them on the other.

    ``repeats`` further random splits estimate how much the realised coverage
    moves with the particular split — the guarantee is an average over them.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    cal, ev = split_indices(labels.size, cal_fraction, seed)
    qhat, pooled = class_thresholds(probs[cal], labels[cal], alpha)

    member = prediction_sets(probs[ev], qhat)
    covered = member[np.arange(ev.size), labels[ev]]
    sizes = member.sum(axis=1)
    class_coverage = {
        name: float(covered[labels[ev] == j].mean())
        for j, name in enumerate(classes)
        if (labels[ev] == j).any()
    }
    size_counts = {str(s): int((sizes == s).sum()) for s in range(1, len(classes) + 1)}

    rng = np.random.default_rng(seed + 1)
    realised = []
    worst = []
    for _ in range(repeats):
        order = rng.permutation(labels.size)
        c, e = order[: cal.size], order[cal.size :]
        hit = _coverage(probs[e], labels[e], class_thresholds(probs[c], labels[c], alpha)[0])
        realised.append(float(hit.mean()))
        worst.append(min(float(hit[labels[e] == j].mean()) for j in np.unique(labels[e])))

    return ConformalCalibration(
        alpha=alpha,
        qhat={name: float(qhat[j]) for j, name in enumerate(classes)},
        n_calibration=int(cal.size),
        n_calibration_per_class={name: int((labels[cal] == j).sum()) for j, name in enumerate(classes)},
        pooled_classes=[classes[j] for j in pooled],
        n_evaluation=int(ev.size),
        coverage=float(covered.mean()),
        mean_set_size=float(sizes.mean()),
        singleton_rate=float((sizes == 1).mean()),
        class_coverage=class_coverage,
        set_size_counts=size_counts,
        repeated_split_coverage_mean=float(np.mean(realised)) if realised else float("nan"),
        repeated_split_coverage_p05=float(np.percentile(realised, 5)) if realised else float("nan"),
        repeated_split_worst_class_mean=float(np.mean(worst)) if worst else float("nan"),
        repeated_splits=repeats,
    )
