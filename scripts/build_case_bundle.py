"""Build one immutable Canonical Case Bundle from a Twin Brain report."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan.case_bundle import (  # noqa: E402
    CaseBundleBuildConfig,
    CaseBundleBuildError,
    CaseBundleBuilder,
)
from hemoscan.case_bundle.builder import (  # noqa: E402
    DEFAULT_OUTPUT_ROOT,
)
from hemoscan.case_bundle.validator import (  # noqa: E402
    CaseBundleValidationError,
)


def _optional_timestamp(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError(
            "Timestamp must be timezone-aware, for example 2026-07-23T10:00:00Z"
        )
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Materialize crops and immutable source evidence, normalize all "
            "14 model runs, seal the audit chain and publish Case Bundle v1."
        )
    )
    parser.add_argument(
        "--twin-report",
        type=Path,
        required=True,
        help="Path to an immutable twin_brain_report.json.",
    )
    parser.add_argument("--case-id", required=True, help="Pseudonymous CASE-* ID.")
    parser.add_argument("--sample-id", required=True, help="Pseudonymous LAB/SMP ID.")
    parser.add_argument(
        "--patient-pseudonym",
        required=True,
        help="Pseudonymous patient token; never pass a name or open MRN.",
    )
    parser.add_argument(
        "--microscope-id",
        required=True,
        help="Pseudonymous microscope/equipment ID.",
    )
    parser.add_argument("--tenant-id", default="LAB-RESEARCH")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument("--revision", type=int, default=1)
    parser.add_argument(
        "--previous-bundle-sha256",
        default=None,
        help="Required for revision > 1; forbidden for revision 1.",
    )
    parser.add_argument("--magnification", default=None)
    parser.add_argument("--stain", default=None)
    parser.add_argument(
        "--acquisition-time",
        type=_optional_timestamp,
        default=None,
    )
    parser.add_argument("--hb", type=float, default=None, help="CBC HB in g/L.")
    parser.add_argument("--mcv", type=float, default=None, help="CBC MCV in fL.")
    parser.add_argument("--mch", type=float, default=None, help="CBC MCH in pg.")
    parser.add_argument(
        "--wbc",
        type=float,
        default=None,
        help="CBC WBC in 10^9/L.",
    )
    parser.add_argument(
        "--plt",
        type=float,
        default=None,
        help="CBC PLT in 10^9/L.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a machine-readable result.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = CaseBundleBuilder(
            CaseBundleBuildConfig(
                twin_report_path=args.twin_report,
                case_id=args.case_id,
                sample_id=args.sample_id,
                patient_pseudonym=args.patient_pseudonym,
                microscope_id=args.microscope_id,
                output_root=args.output_root,
                tenant_id=args.tenant_id,
                bundle_revision=args.revision,
                previous_bundle_sha256=args.previous_bundle_sha256,
                magnification=args.magnification,
                stain=args.stain,
                acquisition_time=args.acquisition_time,
                hb=args.hb,
                mcv=args.mcv,
                mch=args.mch,
                wbc=args.wbc,
                plt=args.plt,
            )
        ).build()
    except (
        CaseBundleBuildError,
        CaseBundleValidationError,
        OSError,
        ValueError,
    ) as error:
        if args.json:
            print(
                json.dumps(
                    {"success": False, "error": str(error)},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(f"[FAIL] Case Bundle was not published:\n{error}", file=sys.stderr)
        return 1

    bundle = result.bundle
    summary = {
        "success": True,
        "research_only": bundle.research_only,
        "case_id": bundle.case_id,
        "sample_id": bundle.sample_id,
        "analysis_id": bundle.analysis_id,
        "bundle_revision": bundle.bundle_revision,
        "lifecycle_status": bundle.lifecycle_status,
        "consensus_status": bundle.consensus_summary.status,
        "model_runs": len(bundle.model_runs),
        "detections": len(bundle.detections),
        "cells": len(bundle.cells_analysis),
        "anemia_patches": len(bundle.patches_analysis),
        "artifacts": len(bundle.artifacts),
        "bundle_content_sha256": bundle.integrity.bundle_content_sha256,
        "bundle_path": str(result.bundle_json_path),
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(
            "[OK] Canonical Case Bundle v1 published\n"
            f"  case: {bundle.case_id}\n"
            f"  analysis: {bundle.analysis_id}\n"
            f"  consensus: {bundle.consensus_summary.status}\n"
            f"  models: {len(bundle.model_runs)}\n"
            f"  cells / patches: {len(bundle.cells_analysis)} / "
            f"{len(bundle.patches_analysis)}\n"
            f"  artifacts: {len(bundle.artifacts)}\n"
            f"  hash: {bundle.integrity.bundle_content_sha256}\n"
            f"  bundle: {result.bundle_json_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
