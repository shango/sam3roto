"""Viewer display transform (PRD 6, display path; FR-COL-04).

Plate RGB (linear sRGB, PRD 3) to 8-bit sRGB through OCIO's built-in CG config: colour space
`Linear Rec.709 (sRGB)` to display `sRGB - Display`, view `Un-tone-mapped`, which is the
piecewise sRGB encoding Nuke's default sRGB viewer applies. The config is pinned by name so
an OCIO update cannot change what artists see. Model frames never go through here.
"""

from typing import Any

import numpy as np
import PyOpenColorIO

ocio: Any = PyOpenColorIO  # compiled module without type stubs

CONFIG = "cg-config-v2.2.0_aces-v1.3_ocio-v2.4"
SOURCE = "Linear Rec.709 (sRGB)"
DISPLAY = "sRGB - Display"
VIEW = "Un-tone-mapped"


class DisplayTransform:
    """Callable: (H, W, 3) linear float RGB to (H, W, 3) uint8 display RGB. OCIO CPU
    processors are thread-safe, so one instance serves every frame loader thread."""

    def __init__(self) -> None:
        cfg = ocio.Config.CreateFromBuiltinConfig(CONFIG)
        view = ocio.DisplayViewTransform(src=SOURCE, display=DISPLAY, view=VIEW)
        self._cpu = cfg.getProcessor(view).getDefaultCPUProcessor()
        self._table: np.ndarray | None = None

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        img = np.array(rgb, dtype=np.float32, order="C")  # a copy: OCIO works in place
        self._cpu.applyRGB(img)
        return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    def table(self) -> np.ndarray:
        """The transform for every float16 bit pattern: (65536,) uint8. This view is the
        same curve on each channel, so a half image through the table is exactly what
        OCIO gives (decision 0015 item 2), about four times faster. NaN shows black."""
        if self._table is None:
            values = np.arange(65536, dtype=np.uint32).astype(np.uint16).view(np.float16)
            gray = np.nan_to_num(values.astype(np.float32), nan=0.0)
            self._table = self(np.repeat(gray[:, None, None], 3, axis=2))[:, 0, 0].copy()
        return self._table

    def half(self, rgb: np.ndarray) -> np.ndarray:
        """(H, W, 3) float16 to uint8 display RGB through `table`."""
        return self.table().take(rgb.view(np.uint16))
