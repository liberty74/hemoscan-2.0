import sys
from pathlib import Path

EDGE = Path(__file__).resolve().parents[2] / "edge"
if str(EDGE) not in sys.path:
    sys.path.insert(0, str(EDGE))
