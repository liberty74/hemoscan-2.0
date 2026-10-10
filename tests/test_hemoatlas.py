"""HemoAtlas: nearest cells, novelty, vote, threshold, backbone weight check, product crop."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hemoscan.atlas import DinoV2Small, ReferenceBank, embed, load_backbone, percentile_threshold, preprocess


def unit(rows) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


@pytest.fixture()
def bank() -> ReferenceBank:
    features = unit([[1, 0, 0], [0.9, 0.1, 0], [0.8, 0.2, 0], [0, 1, 0], [0, 0.9, 0.1]])
    return ReferenceBank(features, ("Neutrophil", "Neutrophil", "Neutrophil", "Lymphocyte", "Lymphocyte"),
                         ("n1", "n2", "n3", "l1", "l2"))


def test_neighbours_are_sorted_nearest_first(bank: ReferenceBank) -> None:
    sims, idx = bank.neighbours(unit([[1, 0, 0]]), 3)
    assert list(idx[0]) == [0, 1, 2]
    assert sims[0][0] == pytest.approx(1.0) and sims[0][0] >= sims[0][1] >= sims[0][2]


def test_a_cell_far_from_the_bank_is_more_novel(bank: ReferenceBank) -> None:
    near, far = bank.novelty(unit([[1, 0.05, 0], [0, 0, 1]]), 2)
    assert near < 0.05 < 0.5 < far


def test_vote_takes_the_majority_and_breaks_ties_by_similarity(bank: ReferenceBank) -> None:
    assert bank.vote(unit([[0.95, 0.05, 0]]), 3) == ["Neutrophil"]
    # two neighbours, one of each class: the closer one wins the tie
    assert bank.vote(unit([[0.1, 1, 0]]), 1) == ["Lymphocyte"]
    two = ReferenceBank(unit([[1, 0, 0], [0, 1, 0]]), ("A", "B"), ("a", "b"))
    assert two.vote(unit([[0.6, 0.4, 0]]), 2) == ["A"]


def test_threshold_is_a_calibration_percentile() -> None:
    scores = np.arange(1, 101, dtype=np.float32) / 100
    assert percentile_threshold(scores, 95) == pytest.approx(0.95, abs=0.011)
    with pytest.raises(ValueError):
        percentile_threshold(np.array([]), 95)


def test_bank_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        ReferenceBank(unit([[1, 0, 0]]), ("A", "B"), ("a",))


def test_network_shapes_and_unit_features() -> None:
    model = DinoV2Small().eval()
    crops = [np.random.default_rng(i).integers(0, 255, (128, 128, 3), dtype=np.uint8) for i in range(3)]
    assert preprocess(crops).shape == (3, 3, 224, 224)
    features = embed(model, crops, batch_size=2)
    assert features.shape == (3, 384)
    assert np.allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-5)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 3, 112, 112))


def test_weights_with_another_hash_are_refused(tmp_path) -> None:
    path = tmp_path / "pytorch_model_s.bin"
    torch.save(DinoV2Small().state_dict(), path)
    with pytest.raises(RuntimeError, match="SHA-256"):
        load_backbone(path)


def test_service_crop_is_the_product_white_cell_crop() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import pipeline_supervisor as ps

    from hemoscan.atlas.service import white_cell_crop

    image = np.random.default_rng(7).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    for box in [(50, 60, 120, 110), (0, 0, 40, 90), (380, 250, 399, 299), (100, 100, 300, 140)]:
        expected = ps.crop_detection(image, box, 0.08, 128)
        assert np.array_equal(white_cell_crop(image, box, 0.08, 128), expected[:, :, ::-1])
