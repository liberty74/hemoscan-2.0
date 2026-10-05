"""PyTorch test-probability export: format must be what the Trust Layer builder reads."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


exporter = _load("export_pytorch_test_predictions")
builder = _load("build_trust_calibration")


def _tiny_checkpoint(path: Path, classes):
    torch.manual_seed(0)
    model = exporter.build_model("mobilenet_v3_small", len(classes))
    torch.save({
        "architecture": "mobilenet_v3_small", "model_state_dict": model.state_dict(), "class_names": classes,
        "image_size": 64, "normalization": {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
        "training_data": "C:/somewhere/data/processed/toy_task",
    }, path)


def _toy_data(root: Path, classes, per_class=6):
    from PIL import Image

    rng = np.random.default_rng(0)
    for k, c in enumerate(classes):
        d = root / "toy_task" / "test" / c
        d.mkdir(parents=True)
        for i in range(per_class):
            arr = (rng.random((40, 40, 3)) * 80 + 60 * k).astype(np.uint8)
            Image.fromarray(arr).save(d / f"{i}.png")


def test_export_writes_builder_compatible_files(tmp_path):
    classes = ["all", "hem"]
    ckpt = tmp_path / "best.pt"
    _tiny_checkpoint(ckpt, classes)
    _toy_data(tmp_path / "data", classes)
    _, ck = exporter.load_checkpoint(ckpt)
    assert exporter.dataset_name(ck) == "toy_task"

    out = tmp_path / "eval" / "4_leukemia_mobilenetv3_small"
    ev = exporter.export_one(ckpt, tmp_path / "data" / "toy_task" / "test", out, model_number=4)
    assert ev["n"] == 12 and ev["class_names"] == classes
    assert ev["checkpoint"]["sha256"] == exporter.sha256_file(ckpt)
    assert sum(map(sum, ev["confusion_matrix"])) == 12

    rows = list(csv.DictReader((out / "test_predictions.csv").open(encoding="utf-8")))
    assert len(rows) == 12
    for r in rows:
        assert abs(float(r["p_all"]) + float(r["p_hem"]) - 1.0) < 1e-5
        assert r["predicted_class"] == classes[int(r["predicted_index"])]

    probs, labels, cls, evaluation, _ = builder.load_predictions(out.name, out.parent)
    assert probs.shape == (12, 2) and cls == classes and labels.tolist() == [0] * 6 + [1] * 6
    assert evaluation["model_number"] == 4


def test_pytorch_stack_is_registered_without_touching_the_keras_outputs():
    spec = builder.STACKS["pytorch"]
    assert spec["browser_copy"] is False
    assert spec["out_config"].name == "trust_calibration_pytorch.json"
    assert [m[0] for m in spec["models"]] == [m[0] for m in builder.MODELS]
    lim = builder._limitations("pytorch")
    assert not any("только для Keras" in x for x in lim)
    assert builder._limitations("keras") == builder.LIMITATIONS


def test_exporter_refuses_unknown_architecture():
    with pytest.raises(ValueError):
        exporter.build_model("resnet9000", 2)


def test_registry_paths_point_at_real_checkpoints():
    registry = json.loads((ROOT / "configs" / "model_registry.json").read_text(encoding="utf-8"))
    for m in registry["models"]:
        if m["stack"] == "pytorch" and m["model_number"] in exporter.ROLES:
            assert (ROOT / m["checkpoint_path"]).is_file(), m["checkpoint_path"]
