"""HemoAtlas: HemoScan's atlas of confirmed reference cells (plan 15.1).

For every white cell: how unlike the atlas it is (unknown-object flag), which
type the atlas puts it with (second opinion) and the confirmed cells it most
resembles (similar cells). Backbone: DinoBloom-S, Apache 2.0 (backbone.py).
Release rule: docs/hemoscan_2_0/RETRAINING_GATES.md. Nothing in this package
lowers a model output or a consensus status.
"""

from .backbone import DIM, EXPECTED_SHA256, DinoV2Small, embed, load_backbone, preprocess, sha256_file
from .bank import ReferenceBank, percentile_threshold

__all__ = [
    "DIM",
    "EXPECTED_SHA256",
    "DinoV2Small",
    "ReferenceBank",
    "embed",
    "load_backbone",
    "percentile_threshold",
    "preprocess",
    "sha256_file",
]
