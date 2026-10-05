"""Stage 6: the virtual council.

Reads a sealed Case Bundle and writes interpretation about it. It never writes
back into the bundle: model facts are produced by the Twin Brain and sealed by
the Consensus Engine, and an opinion that could enter that document would be
indistinguishable, in provenance terms, from a measurement. Council runs are
stored separately and bound to `bundle_content_sha256`, so an opinion is always
provably about one exact revision of the evidence.
"""

from .client import CouncilClient, CouncilUnavailable
from .orchestrator import Plan, build_plan
from .runner import CouncilResult, run_council

__all__ = [
    "CouncilClient",
    "CouncilUnavailable",
    "CouncilResult",
    "Plan",
    "build_plan",
    "run_council",
]
