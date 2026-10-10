"""Reorder a Keras classifier's outputs to a slot's class contract, without retraining.

    python scripts/permute_keras_classes.py --model models/checkpoints_keras/candidates/9_sickle_uganda_v2 \
        --order normal,sickle --out models/checkpoints_keras/candidates/9_sickle_uganda_v2_ordered

The Keras supervisor checks each model's class names in a fixed order (for #9:
normal, sickle). A model trained with --group lists its classes in the order
the groups were given; renaming them in the metadata would swap the meaning of
the probabilities. Here a fixed permutation (a Dense layer with a 0/1 matrix,
no bias, frozen) is appended to the softmax, so each probability moves to its
class's place. The script checks on the model's own test crops that every
probability is unchanged after the reorder, and writes best.keras and
metadata.json (class_names, class_to_index, the permutation recorded).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True, help="folder with best.keras and metadata.json")
    ap.add_argument("--order", required=True, help="comma-separated class names in the slot's order")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", type=Path, default=ROOT / "data/processed/sickle_uganda/test/sickle",
                    help="folder of crops for the equality check")
    args = ap.parse_args(argv)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    keras = tf.keras
    meta = json.loads((args.model / "metadata.json").read_text(encoding="utf-8"))
    old = list(meta["class_names"])
    new = args.order.split(",")
    if sorted(old) != sorted(new):
        raise SystemExit(f"classes differ: {old} vs {new}")
    matrix = np.zeros((len(old), len(new)), dtype=np.float32)
    for j, name in enumerate(new):
        matrix[old.index(name), j] = 1.0

    source = keras.models.load_model(str(args.model / "best.keras"), compile=False)
    reorder = keras.layers.Dense(len(new), use_bias=False, trainable=False, name="class_order", dtype="float32")
    outputs = reorder(source.output)
    reorder.set_weights([matrix])
    model = keras.Model(source.input, outputs, name=source.name)

    files = sorted(args.check.glob("*.png"))[:64]
    size = int(meta.get("image_size", 128))
    batch = np.stack([tf.image.resize(tf.io.decode_image(tf.io.read_file(str(f)), channels=3, expand_animations=False),
                                      (size, size)).numpy() for f in files]).astype(np.float32)
    before, after = source.predict(batch, verbose=0), model.predict(batch, verbose=0)
    for j, name in enumerate(new):
        if not np.allclose(before[:, old.index(name)], after[:, j], atol=1e-6):
            raise SystemExit(f"probability of {name} changed after the reorder")

    args.out.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out / "best.keras"))
    reloaded = keras.models.load_model(str(args.out / "best.keras"), compile=False)
    if not np.allclose(reloaded.predict(batch, verbose=0), after, atol=1e-6):
        raise SystemExit("saved model does not reproduce the reordered outputs")
    meta["class_names"] = new
    meta["class_to_index"] = {name: i for i, name in enumerate(new)}
    meta["class_order_permutation"] = {"from": old, "to": new, "checked_on": len(files),
                                       "source": (args.model / "best.keras").resolve().relative_to(ROOT).as_posix()}
    meta.pop("checkpoint", None)
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for extra in ("metrics.json",):
        if (args.model / extra).exists():
            (args.out / extra).write_text((args.model / extra).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"{old} -> {new}: probabilities identical on {len(files)} crops; wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
