"""Render the main window offscreen on a project and save a PNG (M2 visual checks).

uv run python tools/ui_snapshot.py plates/ELOT0191.s3r out.png --frame 1121 [--model]

The engine runs with the fake adapter (no GPU, no model load); the viewer, docks and status
bar are the real ones. Fonts come from C:/Windows/Fonts (the offscreen platform has none).
"""

import argparse
import os
import time
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

from PySide6.QtWidgets import QApplication

from sam3roto.ui.main_window import MainWindow
from sam3roto.ui.theme import apply_dark


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("project", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frame", type=int)
    ap.add_argument("--model", action="store_true", help="the model view (M)")
    ap.add_argument("--size", default="1600x1000")
    ap.add_argument("--tab", help="the right-hand tab to show, e.g. Color")
    a = ap.parse_args()
    app = QApplication([])
    apply_dark(app)
    win = MainWindow(["--adapter", "fake"])
    win.resize(*(int(v) for v in a.size.split("x")))
    win.show()
    win.open_project(a.project)

    def pump(cond: Callable[[], bool], timeout: float = 120.0) -> None:
        end = time.monotonic() + timeout
        while not cond() and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.01)

    pump(lambda: win.session is not None)
    if a.frame is not None:
        win.go_to(a.frame)
    if a.model:
        win.act_model_view.trigger()
    loader = win.loader
    assert loader is not None
    if a.tab:
        names = [win.tabs.tabText(i) for i in range(win.tabs.count())]
        win.tabs.setCurrentIndex(names.index(a.tab))
    pump(lambda: loader.cached(win.view_kind(), win.frame), 60)
    pump(lambda: win._overlay_frame == win.frame, 20)  # masks, when the project has some
    pump(lambda: bool(win.mask_states) or not (a.project / "masks.sqlite").exists(), 20)
    pump(lambda: False, 0.3)
    win.grab().save(str(a.out))
    print(f"saved {a.out}: frame {win.frame}, {win.view_kind()} view")
    win.close()


if __name__ == "__main__":
    main()
