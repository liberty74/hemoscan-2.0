"""The HemoAtlas reference bank: labelled cells as portraits in the backbone's feature space.

Three questions are answered by comparing a cell's feature vector with the
bank (every vector has unit length, so a dot product is a cosine similarity):

    novelty    mean cosine distance (1 - similarity) to the k nearest bank
               cells; above a calibrated threshold the cell is unlike anything
               the bank holds — an "unknown object" for a human to look at;
    vote       the most common label among the k nearest cells, ties broken by
               the larger summed similarity — the atlas's opinion of the type;
    neighbours the nearest bank cells themselves, shown to the doctor as
               confirmed examples next to a doubtful cell.

The threshold is a percentile of novelty on calibration cells that are not in
the bank, so it says how unusual a cell is compared with ordinary cells of the
same kind — not a probability of disease.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

CHUNK = 1024


@dataclass(frozen=True)
class ReferenceBank:
    features: np.ndarray     # (N, D) float32, unit rows
    labels: tuple[str, ...]
    ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.features.ndim != 2 or len(self.features) != len(self.labels) or len(self.labels) != len(self.ids):
            raise ValueError("bank features, labels and ids must have the same length")

    def neighbours(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(similarities, indices) of the k nearest bank cells, nearest first."""
        k = min(k, len(self.features))
        sims = np.empty((len(queries), k), dtype=np.float32)
        idx = np.empty((len(queries), k), dtype=np.int64)
        bank = self.features.astype(np.float32, copy=False)
        for start in range(0, len(queries), CHUNK):
            block = queries[start:start + CHUNK].astype(np.float32, copy=False) @ bank.T
            top = np.argpartition(-block, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(block, top, axis=1), axis=1)
            top = np.take_along_axis(top, order, axis=1)
            idx[start:start + CHUNK] = top
            sims[start:start + CHUNK] = np.take_along_axis(block, top, axis=1)
        return sims, idx

    def novelty(self, queries: np.ndarray, k: int) -> np.ndarray:
        sims, _ = self.neighbours(queries, k)
        return 1.0 - sims.mean(axis=1)

    def vote(self, queries: np.ndarray, k: int) -> list[str]:
        sims, idx = self.neighbours(queries, k)
        out = []
        for row_sims, row_idx in zip(sims, idx):
            count: dict[str, int] = defaultdict(int)
            weight: dict[str, float] = defaultdict(float)
            for s, i in zip(row_sims, row_idx):
                count[self.labels[i]] += 1
                weight[self.labels[i]] += float(s)
            out.append(max(count, key=lambda name: (count[name], weight[name])))
        return out


def percentile_threshold(scores: np.ndarray, percentile: float) -> float:
    """The calibration score at the given percentile (the higher value on a tie between ranks)."""
    if len(scores) == 0:
        raise ValueError("no calibration scores")
    return float(np.percentile(scores, percentile, method="higher"))
