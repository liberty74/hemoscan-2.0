"""Canonical Case Bundle contract for HemoScan backend consumers."""

from .builder import (
    CaseBundleBuildConfig,
    CaseBundleBuildError,
    CaseBundleBuildResult,
    CaseBundleBuilder,
)
from .integrity import (
    append_audit_event,
    canonical_sha256,
    seal_case_bundle,
    verify_case_bundle_integrity,
)
from .models import CanonicalCaseBundle
from .validator import validate_case_bundle, validate_case_bundle_file

__all__ = [
    "CanonicalCaseBundle",
    "CaseBundleBuildConfig",
    "CaseBundleBuildError",
    "CaseBundleBuildResult",
    "CaseBundleBuilder",
    "append_audit_event",
    "canonical_sha256",
    "seal_case_bundle",
    "validate_case_bundle",
    "validate_case_bundle_file",
    "verify_case_bundle_integrity",
]
