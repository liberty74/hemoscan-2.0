"""Trust Layer: calibration metrics and class-conditional conformal sets."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.trust import (  # noqa: E402
    apply_temperature,
    calibrate,
    class_thresholds,
    conformal_threshold,
    fit_temperature,
    min_calibration_size,
    prediction_set,
    prediction_sets,
    reliability,
)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _calibrated_sample(n: int, k: int, seed: int, scale: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities and labels drawn from those same probabilities: calibrated by construction."""
    rng = np.random.default_rng(seed)
    probs = _softmax(rng.normal(0.0, scale, size=(n, k)))
    labels = (rng.random(n)[:, None] > np.cumsum(probs, axis=1)).sum(axis=1)
    return probs, np.minimum(labels, k - 1)


# ------------------------------------------------------------------ conformal


def test_threshold_is_the_finite_sample_order_statistic():
    scores = np.arange(1, 101) / 100.0  # 0.01 … 1.00
    # ceil(101 * 0.9) = 91 -> the 91st smallest score
    assert conformal_threshold(scores, 0.10) == pytest.approx(0.91)
    # ceil(101 * 0.95) = 96
    assert conformal_threshold(scores[::-1], 0.05) == pytest.approx(0.96)


def test_too_few_scores_means_every_label_passes():
    assert conformal_threshold(np.array([0.1, 0.2, 0.3]), 0.05) == 1.0


def test_minimum_calibration_size_matches_the_quantile_rule():
    assert min_calibration_size(0.05) == 19
    assert min_calibration_size(0.10) == 9
    for alpha in (0.05, 0.10, 0.2):
        n = min_calibration_size(alpha)
        assert math.ceil((n + 1) * (1 - alpha)) <= n
        assert math.ceil(n * (1 - alpha)) > n - 1


def test_set_is_never_empty_and_keeps_the_top_label():
    probs = np.array([0.5, 0.3, 0.2])
    assert prediction_set(probs, 0.0) == [0]
    assert prediction_set(probs, np.array([0.0, 0.0, 0.0])) == [0]


def test_larger_threshold_gives_a_superset():
    probs, _ = _calibrated_sample(500, 4, seed=3)
    small = prediction_sets(probs, 0.3)
    large = prediction_sets(probs, 0.6)
    assert np.all(large | ~small)  # small ⊆ large
    assert large.sum() > small.sum()


def test_per_class_thresholds_apply_per_label():
    probs = np.array([0.55, 0.45])
    # label 1 passes only under its own looser threshold
    assert prediction_set(probs, np.array([0.1, 0.6])) == [0, 1]
    assert prediction_set(probs, np.array([0.6, 0.1])) == [0]


@pytest.mark.parametrize("alpha", [0.05, 0.10])
def test_class_conditional_coverage_holds_on_exchangeable_data(alpha):
    probs, labels = _calibrated_sample(6000, 3, seed=11)
    result = calibrate(probs, labels, ["a", "b", "c"], alpha, seed=5, repeats=100)
    # The guarantee is an average over splits; allow Monte-Carlo slack only.
    assert result.repeated_split_coverage_mean >= 1 - alpha - 0.005
    assert result.repeated_split_worst_class_mean >= 1 - alpha - 0.015
    assert result.pooled_classes == []
    assert 1.0 <= result.mean_set_size <= 3.0


def test_a_rare_class_falls_back_to_the_pooled_threshold_and_is_named():
    probs, labels = _calibrated_sample(3000, 3, seed=2)
    rare = np.flatnonzero(labels == 2)[10:]  # leave only 10 calibration cells of class 2
    keep = np.setdiff1d(np.arange(labels.size), rare)
    q, pooled = class_thresholds(probs[keep], labels[keep], 0.05)
    assert pooled == [2]
    marginal = conformal_threshold(1 - probs[keep][np.arange(keep.size), labels[keep]], 0.05)
    assert q[2] == pytest.approx(marginal)
    assert q[2] < 1.0  # not "always in the set"


# ---------------------------------------------------------------- calibration


def test_calibrated_probabilities_have_small_ece():
    probs, labels = _calibrated_sample(40000, 4, seed=1)
    rel = reliability(probs, labels, n_bins=10)
    assert rel.ece < 0.015
    assert sum(b.count for b in rel.bins) == 40000


def test_overconfident_probabilities_have_large_ece():
    probs, labels = _calibrated_sample(40000, 4, seed=1)
    sharpened = apply_temperature(probs, 0.4)
    assert reliability(sharpened, labels).ece > reliability(probs, labels).ece + 0.05


def test_brier_and_nll_on_a_hand_example():
    probs = np.array([[0.8, 0.2], [0.4, 0.6]])
    labels = np.array([0, 0])
    rel = reliability(probs, labels, n_bins=10)
    assert rel.brier == pytest.approx(((0.2**2 + 0.2**2) + (0.6**2 + 0.6**2)) / 2)
    assert rel.nll == pytest.approx(-(math.log(0.8) + math.log(0.4)) / 2)
    assert rel.accuracy == pytest.approx(0.5)


def test_temperature_scaling_recovers_a_known_overconfidence():
    rng = np.random.default_rng(4)
    logits = rng.normal(0.0, 1.5, size=(20000, 3))
    true = _softmax(logits)
    labels = np.minimum((rng.random(20000)[:, None] > np.cumsum(true, axis=1)).sum(axis=1), 2)
    observed = _softmax(logits * 2.0)  # the model is twice as confident as it should be
    assert fit_temperature(observed, labels) == pytest.approx(2.0, rel=0.08)


def test_temperature_one_is_identity_and_argmax_never_moves():
    probs, _ = _calibrated_sample(200, 5, seed=9)
    assert np.allclose(apply_temperature(probs, 1.0), probs)
    for t in (0.3, 3.0):
        assert np.array_equal(apply_temperature(probs, t).argmax(1), probs.argmax(1))


# ------------------------------------------------------------ shipped artefact

CSV_ROOT = PROJECT_ROOT / "reports" / "evaluation_keras"
HAVE_CSVS = all(
    (CSV_ROOT / run / "test_predictions.csv").exists()
    for run in (
        "13_wbc_formula_mobilenetv3_large",
        "12_leukemia_densenet121",
        "11_anemia_keras",
        "9_sickle_mobilenetv3_large",
        "10_oval_mobilenetv3_large",
    )
)


@pytest.mark.skipif(not HAVE_CSVS, reason="held-out Keras predictions not present")
def test_shipped_calibration_is_reproducible_from_the_predictions():
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import build_trust_calibration as builder

    config, vectors = builder.build()
    shipped = json.loads((PROJECT_ROOT / "configs" / "trust_calibration.json").read_text(encoding="utf-8"))
    assert shipped == json.loads(json.dumps(config, ensure_ascii=False))
    shipped_vectors = json.loads((PROJECT_ROOT / "configs" / "trust_vectors.json").read_text(encoding="utf-8"))
    assert shipped_vectors == json.loads(json.dumps(vectors, ensure_ascii=False))


def test_browser_copy_is_byte_identical():
    a = (PROJECT_ROOT / "configs" / "trust_calibration.json").read_bytes()
    b = (PROJECT_ROOT / "frontend" / "src" / "lib" / "trustCalibration.json").read_bytes()
    assert a == b


def test_shipped_calibration_meets_its_own_level():
    shipped = json.loads((PROJECT_ROOT / "configs" / "trust_calibration.json").read_text(encoding="utf-8"))
    for role, model in shipped["models"].items():
        for key, level in model["conformal"].items():
            alpha = float(key)
            # Averaged over 200 splits the marginal coverage must meet the level.
            assert level["repeated_split_coverage_mean"] >= 1 - alpha - 0.01, role
            assert set(level["qhat"]) == set(model["classes"])
            assert all(0.0 <= q <= 1.0 for q in level["qhat"].values())
