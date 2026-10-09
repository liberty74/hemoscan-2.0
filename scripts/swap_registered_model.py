"""Put a candidate that passed its release gate into one registered model slot.

    python scripts/swap_registered_model.py --number 4 \
        --checkpoint models/checkpoints/candidates/4_blast_crops/best.pt \
        --metadata models/checkpoints/candidates/4_blast_crops/training_config.json \
        --evaluation reports/registry_evaluations/pt_4.json \
        --dataset-manifest reports/dataset_manifests/wbc_crops.json \
        --training-dataset "KU-Optofil detector crops (patient split)" \
        --version 2.0.0 --gate docs/hemoscan_2_0/RETRAINING_GATES.md \
        [--clinical-role "..."] [--limitation "..."] [--rename-class blast=all ...]

The supervisors load each model from a fixed path and refuse any checkpoint
whose SHA-256 is not in configs/model_registry.json. So a swap is:

1. the old artifact is copied to models/retired/<model_id>-<version>/ (with its
   metadata), so a rollback is a copy back or a git revert;
2. the candidate is written over the registered path, and its metadata over the
   registered metadata path (the Keras supervisor reads metadata.json);
3. the slot's entry in configs/model_registry_sources.json and the same entry in
   configs/model_registry.json are updated — hashes, sizes, metrics, version,
   dataset — and the registry self-hash is recomputed and verified with every
   artifact hash checked.

--rename-class maps a candidate's class names onto the slot's contract (for
example blast=all, other=hem) without touching the weights; the meaning is
written into the limitations.

A directory artifact (the #8 SavedModel) is copied as a tree. --extra-file
copies a file the supervisor reads beside the checkpoint (the Keras
autoencoder's threshold.json) and retires the old one with it. --threshold
KEY=VALUE updates the slot's registered thresholds (an autoencoder's
reconstruction_mse changes with every retraining).

The registry cannot be rebuilt from sources on this computer (the original
dataset manifests are not here), so the entry is updated in place with the
same fields scripts/build_model_registry.py writes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_model_registry import select_metrics  # noqa: E402
from hemoscan.model_registry import (  # noqa: E402
    artifact_size_bytes,
    registry_sha256,
    require_valid_registry,
    sha256_artifact,
    sha256_file,
)

REGISTRY = ROOT / "configs" / "model_registry.json"
SOURCES = ROOT / "configs" / "model_registry_sources.json"


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def copy_artifact(source: Path, target: Path) -> None:
    if source.is_dir():
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)


def rename_pytorch_classes(path: Path, mapping: dict[str, str]) -> None:
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    names = [mapping.get(n, n) for n in ck["class_names"]]
    ck["class_names"] = names
    ck["class_to_idx"] = {n: i for i, n in enumerate(names)}
    ck["class_renamed_from"] = mapping
    torch.save(ck, path)


def rename_keras_metadata(path: Path, mapping: dict[str, str]) -> None:
    meta = json.loads(path.read_text(encoding="utf-8"))
    names = [mapping.get(n, n) for n in meta["class_names"]]
    meta["class_names"] = names
    meta["class_to_index"] = {n: i for i, n in enumerate(names)}
    meta["class_renamed_from"] = mapping
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--number", type=int, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--evaluation", type=Path, required=True,
                    help="test metrics in the slot's metrics_selector format")
    ap.add_argument("--dataset-manifest", type=Path, required=True)
    ap.add_argument("--training-dataset", required=True)
    ap.add_argument("--training-dataset-path", default=None)
    ap.add_argument("--version", required=True)
    ap.add_argument("--gate", required=True, help="the release rule this candidate passed")
    ap.add_argument("--clinical-role")
    ap.add_argument("--limitation", action="append", default=[])
    ap.add_argument("--rename-class", action="append", default=[], metavar="FROM=TO")
    ap.add_argument("--input-size", type=int)
    ap.add_argument("--architecture", help="when it differs from what the model_id says (e.g. a new backbone in an old slot)")
    ap.add_argument("--extra-file", type=Path, action="append", default=[],
                    help="file copied beside the registered checkpoint under the same name (e.g. threshold.json)")
    ap.add_argument("--threshold", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)

    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    spec = next(m for m in sources["models"] if int(m["model_number"]) == args.number)
    entry = next(m for m in registry["models"] if int(m["model_number"]) == args.number)
    target = ROOT / spec["artifact_path"]
    target_meta = ROOT / spec["metadata_path"]
    mapping = dict(item.split("=", 1) for item in args.rename_class)
    thresholds = {k: float(v) for k, v in (item.split("=", 1) for item in args.threshold)}
    if set(thresholds) - set(spec.get("thresholds", {})):
        raise SystemExit(f"unknown threshold key(s) {sorted(set(thresholds) - set(spec.get('thresholds', {})))}")

    # Check every input before any file is touched: a failure after the copy
    # would leave the slot and the registry disagreeing.
    for required in (args.metadata, args.evaluation, args.dataset_manifest, *args.extra_file):
        if not required.is_file():
            raise SystemExit(f"missing input: {required}")
    if not (args.checkpoint.is_dir() if target.is_dir() else args.checkpoint.is_file()):
        raise SystemExit(f"missing input or wrong kind (slot is a {'directory' if target.is_dir() else 'file'}): {args.checkpoint}")
    select_metrics({**spec, "evaluation_path": rel(args.evaluation.resolve())}, evaluation_path=args.evaluation.resolve())

    retired = ROOT / "models" / "retired" / f"{spec['model_id']}-{spec['version']}"
    if retired.exists():
        raise SystemExit(f"{rel(retired)} already exists: this slot was already swapped from that version")
    retired.mkdir(parents=True)
    copy_artifact(target, retired / target.name)
    shutil.copy2(target_meta, retired / target_meta.name)
    for extra in args.extra_file:
        if (target.parent / extra.name).is_file():
            shutil.copy2(target.parent / extra.name, retired / extra.name)
    (retired / "RETIRED.json").write_text(json.dumps({
        "retired_at_utc": datetime.now(timezone.utc).isoformat(),
        "registry_entry": entry,
        "replaced_by": rel(args.checkpoint),
        "reason": args.gate,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    # From here files change. Any failure puts the slot back exactly as it was
    # (weights, metadata, extra files, source catalogue) and removes the retired
    # copy, so a slot and the registry can never be left disagreeing.
    sources_before = SOURCES.read_text(encoding="utf-8")
    try:
        copy_artifact(args.checkpoint, target)
        shutil.copy2(args.metadata, target_meta)
        for extra in args.extra_file:
            shutil.copy2(extra, target.parent / extra.name)
        if mapping:
            if target.suffix == ".pt":
                rename_pytorch_classes(target, mapping)
            if target_meta.name == "metadata.json":
                rename_keras_metadata(target_meta, mapping)
        if target_meta.name == "metadata.json":
            # The Keras supervisor checks the archive against metadata.checkpoint.sha256.
            meta = json.loads(target_meta.read_text(encoding="utf-8"))
            meta["checkpoint"] = {"path": rel(target), "sha256": sha256_artifact(target)}
            target_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        evaluation = args.evaluation.resolve()
        manifest = args.dataset_manifest.resolve()
        spec.update({
            "version": args.version,
            "evaluation_path": rel(evaluation),
            "training_dataset": args.training_dataset,
            "training_dataset_path": args.training_dataset_path or rel(manifest.parent),
            "dataset_manifest_path": rel(manifest),
            "limitations": args.limitation or spec.get("limitations", []),
            "release_gate": args.gate,
            "replaces": {"version": entry["version"], "retired_copy": rel(retired)},
        })
        if args.architecture:
            spec["architecture"] = args.architecture
        if args.clinical_role:
            spec["clinical_role"] = args.clinical_role
        if args.input_size:
            spec["input_size"] = [args.input_size, args.input_size]
        if thresholds:
            spec["thresholds"] = {**spec.get("thresholds", {}), **thresholds}
        metrics = select_metrics(spec, evaluation_path=evaluation)
        digest = sha256_artifact(target)
        manifest_digest = sha256_file(manifest)
        # A YOLO slot's metrics come from results.csv, which has no creation field.
        payload = json.loads(evaluation.read_text(encoding="utf-8")) if evaluation.suffix == ".json" else {}
        entry.update({
            "clinical_role": spec["clinical_role"],
            "version": args.version,
            "checkpoint_sha256": digest,
            "checkpoint_hash": f"sha256:{digest}",
            "checkpoint_size_bytes": artifact_size_bytes(target),
            "training_dataset": spec["training_dataset"],
            "training_dataset_path": spec["training_dataset_path"],
            "dataset_version": f"manifest-sha256:{manifest_digest}",
            "dataset_manifest_path": spec["dataset_manifest_path"],
            "dataset_manifest_sha256": manifest_digest,
            "input_size": spec["input_size"],
            "thresholds": spec.get("thresholds", entry.get("thresholds", {})),
            "metrics": metrics,
            "metrics_source_path": spec["evaluation_path"],
            "metrics_source_sha256": sha256_file(evaluation),
            "metadata_sha256": sha256_file(target_meta),
            "training_date": payload.get("created_at_utc")
            or datetime.fromtimestamp(evaluation.stat().st_mtime, timezone.utc).isoformat(),
            "training_date_source": "evaluation.created_at_utc" if payload.get("created_at_utc") else "evaluation file mtime (UTC)",
            "limitations": spec["limitations"],
            "release_gate": args.gate,
            "replaces": spec["replaces"],
        })
        if args.architecture:
            entry["architecture"] = args.architecture
        SOURCES.write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        registry["source_catalog_sha256"] = sha256_file(SOURCES)
        registry["inventory_as_of_utc"] = max(registry.get("inventory_as_of_utc", ""), entry["training_date"])
        registry["registry_sha256"] = registry_sha256(registry)
        require_valid_registry(registry, project_root=ROOT, verify_artifacts=True)
        REGISTRY.write_text(json.dumps(registry, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except BaseException:
        copy_artifact(retired / target.name, target)
        shutil.copy2(retired / target_meta.name, target_meta)
        for extra in args.extra_file:
            kept = retired / extra.name
            if kept.is_file():
                shutil.copy2(kept, target.parent / extra.name)
            else:
                (target.parent / extra.name).unlink(missing_ok=True)
        SOURCES.write_text(sources_before, encoding="utf-8")
        shutil.rmtree(retired)
        print(f"slot {args.number}: swap failed, slot and source catalogue restored", file=sys.stderr)
        raise
    print(f"slot {args.number}: {spec['model_id']} -> v{args.version}, sha256 {digest[:12]}…; old copy in {rel(retired)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
