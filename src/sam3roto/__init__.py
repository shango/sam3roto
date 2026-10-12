"""SAM 3 Roto."""

import os

# The spline solver runs thousands of tiny least-squares problems; multithreaded OpenBLAS
# makes those about 4x slower. Must be set before numpy is first imported. Overridable.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__version__ = "0.1.0"
