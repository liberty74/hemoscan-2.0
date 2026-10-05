"""Validate one Canonical Case Bundle and its optional artifact payload."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan.case_bundle.validator import (  # noqa: E402
    CaseBundleValidationError,
    validate_case_bundle_file,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate Case Bundle shape, semantic references, Twin Brain "
            "safety rules, integrity hashes and artifact files."
        )
    )
    parser.add_argument("bundle", type=Path, help="Path to case_bundle.json")
    parser.add_argument(
        "--skip-artifacts",
        action="store_true",
        help=(
            "Skip artifact file existence/content verification. Manifest, "
            "semantic and integrity checks still run."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a machine-readable validation summary.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    bundle_path = args.bundle.expanduser().resolve()
    try:
        bundle = validate_case_bundle_file(
            bundle_path,
            verify_artifacts=not args.skip_artifacts,
        )
    except CaseBundleValidationError as error:
        if args.json:
            print(
                json.dumps(
                    {
                        "valid": False,
                        "bundle_path": str(bundle_path),
                        "error": str(error),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(f"[INVALID] {bundle_path}\n{error}", file=sys.stderr)
        return 1

    summary = {
        "valid": True,
        "bundle_path": str(bundle_path),
        "schema_version": bundle.schema_version,
        "bundle_id": bundle.bundle_id,
        "bundle_revision": bundle.bundle_revision,
        "case_id": bundle.case_id,
        "analysis_id": bundle.analysis_id,
        "lifecycle_status": bundle.lifecycle_status,
        "consensus_status": bundle.consensus_summary.status,
        "model_run_count": len(bundle.model_runs),
        "artifact_count": len(bundle.artifacts),
        "cell_count": len(bundle.cells_analysis),
        "audit_event_count": len(bundle.audit_log),
        "bundle_content_sha256": bundle.integrity.bundle_content_sha256,
        "artifacts_verified": not args.skip_artifacts,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(
            "[VALID] Canonical Case Bundle\n"
            f"  case: {bundle.case_id}\n"
            f"  analysis: {bundle.analysis_id}\n"
            f"  revision: {bundle.bundle_revision}\n"
            f"  consensus: {bundle.consensus_summary.status}\n"
            f"  models: {len(bundle.model_runs)}\n"
            f"  cells: {len(bundle.cells_analysis)}\n"
            f"  artifacts verified: {not args.skip_artifacts}\n"
            f"  bundle SHA-256: {bundle.integrity.bundle_content_sha256}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
