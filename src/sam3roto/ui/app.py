"""App entry: `sam3roto [PROJECT.s3r]` (PRD 4, 11).

Development only: `--adapter fake --fake-gt gt.npz` runs the engine on synthetic ground truth
without a GPU, as `sam3roto-cli segment` does; `--watchdog` (or `SAM3ROTO_WATCHDOG=1`) logs
every UI stall over 100 ms with its stack (NFR-01).
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from sam3roto.ui.main_window import APP_NAME, MainWindow
from sam3roto.ui.theme import apply_dark
from sam3roto.ui.watchdog import Watchdog


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sam3roto", description=APP_NAME)
    ap.add_argument("project", nargs="?", type=Path)
    ap.add_argument("--adapter", choices=("sam3", "fake"), default="sam3")
    ap.add_argument("--fake-gt", type=Path, help="development: gt.npz for the fake adapter")
    ap.add_argument("--watchdog", action="store_true", help="development: log UI stalls")
    a = ap.parse_args(argv)
    engine_args = ["--adapter", a.adapter]
    if a.fake_gt:
        engine_args += ["--fake-gt", str(a.fake_gt)]
    app = QApplication.instance() or QApplication(sys.argv[:1])
    assert isinstance(app, QApplication)
    app.setApplicationName(APP_NAME)
    apply_dark(app)
    win = MainWindow(engine_args)
    if a.watchdog or os.environ.get("SAM3ROTO_WATCHDOG") == "1":
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        win.watchdog = Watchdog(parent=win)
    win.show()
    if a.adapter != "fake":  # FR-APP-01; the development engine needs no GPU or weights
        win.preflight_on_launch()
    if a.project:
        win.open_project(a.project)
    else:
        win.start_engine()  # decision 0015 item 4: SAM 3.1 loads while a project is picked
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
