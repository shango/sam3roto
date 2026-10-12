import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # see sam3roto/__init__.py

# Make `tools/` importable (make_synthetic etc.).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
