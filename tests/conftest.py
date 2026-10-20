import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see sam3roto/__init__.py
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # Qt tests need no display (M2)

# Make `tools/` importable (make_synthetic etc.) and the Silhouette action (`sam3roto_sfx`).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "hosts" / "silhouette"))
