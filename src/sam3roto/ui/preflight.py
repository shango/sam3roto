"""Preflight panel (FR-APP-01): GPU, driver, CUDA and weights, pass or fail, with what to do.

The checks run side by side off the UI thread (`core.preflight`; CUDA through the engine's
`--preflight` mode, about 15 s while PyTorch loads). At launch the window runs them
quietly and opens the panel only when one fails; Help > Preflight check opens it at once.
"""

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sam3roto.core import preflight as pf
from sam3roto.core import weights as W
from sam3roto.rpc.client import engine_preflight
from sam3roto.ui.weights import WeightsDialog
from sam3roto.ui.worker import Worker

ROWS = (
    ("gpu", "GPU"),
    ("driver", "NVIDIA driver"),
    ("cuda", "CUDA"),
    ("weights", "SAM 3.1 weights"),
)
RUNNING = "running"
LOOK = {  # state: (text, colour); Okabe-Ito colours
    pf.PASS: ("Pass", "#009E73"),
    pf.FAIL: ("Fail", "#E69F00"),
    pf.SKIP: ("Skipped", "#8a8a8a"),
    RUNNING: ("Checking...", "#8a8a8a"),
}


class Checks:
    """What the panel runs; tests give it their own."""

    def __init__(self, engine_args: list[str] | None = None) -> None:
        self.engine_args = list(engine_args or [])

    def gpu(self) -> list[pf.Check]:
        return pf.gpu_checks()

    def cuda(self) -> pf.Check:
        return pf.cuda_check(engine_preflight(self.engine_args))

    def weights(self, progress: W.Progress) -> pf.Check:
        return pf.weights_check(W.verify(progress=progress))


class PreflightPanel(QDialog):
    checked = Signal(bool)  # every check done; True when none failed
    weights_installed = Signal(object)  # WeightsState, from the Weights setup dialog
    proceed = Signal()  # Next: every check passed, go on to the next step (FR-APP-07)

    def __init__(self, checks: Checks, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("preflight")
        self.setWindowTitle("Preflight check")
        self.setMinimumWidth(640)
        self.checks = checks
        self.results: dict[str, pf.Check] = {}
        self.running = False
        self._run_id = 0
        self._worker = Worker(self, threads=3, name="preflight")
        self.summary = QLabel()  # one line on top: what the checks found, what to do
        self.summary.setObjectName("preflight_summary")
        self.summary.setWordWrap(True)
        grid = QGridLayout()
        grid.setColumnStretch(2, 1)
        self.state_labels: dict[str, QLabel] = {}
        self.detail_labels: dict[str, QLabel] = {}
        self.fix_labels: dict[str, QLabel] = {}
        for i, (key, label) in enumerate(ROWS):
            state = QLabel()
            state.setObjectName(f"state_{key}")
            state.setMinimumWidth(90)
            detail = QLabel()
            detail.setWordWrap(True)
            detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            fix = QLabel()
            fix.setObjectName(f"fix_{key}")
            fix.setWordWrap(True)
            fix.setVisible(False)
            grid.addWidget(state, 2 * i, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(QLabel(f"<b>{label}</b>"), 2 * i, 1, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(detail, 2 * i, 2)
            grid.addWidget(fix, 2 * i + 1, 2)
            self.state_labels[key], self.detail_labels[key], self.fix_labels[key] = (
                state,
                detail,
                fix,
            )
        self.weights_btn = QPushButton("Set up weights...")
        self.weights_btn.clicked.connect(self.setup_weights)
        self.rerun_btn = QPushButton("Run again")
        self.rerun_btn.clicked.connect(self.run)
        self.next_btn = QPushButton("Next")
        self.next_btn.setObjectName("preflight_next")
        self.next_btn.clicked.connect(self._next)
        self.next_btn.setVisible(False)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.addButton(self.next_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(self.weights_btn, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(self.rerun_btn, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(self.summary)
        lay.addLayout(grid)
        lay.addStretch(1)
        lay.addWidget(buttons)

    @property
    def passed(self) -> bool:
        return len(self.results) == len(ROWS) and pf.passed(list(self.results.values()))

    def run(self) -> None:
        """Run every check again; `checked` follows once all four are in."""
        self._run_id += 1
        run = self._run_id
        self.results = {}
        self.running = True
        self.rerun_btn.setEnabled(False)
        for key, _ in ROWS:
            self._show(key, RUNNING, "", "")
        self._summarize()

        def got(checks: Any, err: BaseException | None, keys: tuple[str, ...]) -> None:
            if run != self._run_id:
                return  # a newer run is going
            if err is not None:
                checks = [pf.Check(k, k, pf.FAIL, f"The check failed: {err}") for k in keys]
            for c in checks:
                self._set(c)
            if len(self.results) == len(ROWS):
                self.running = False
                self.rerun_btn.setEnabled(True)
                self.checked.emit(self.passed)

        def progress(done: int, total: int) -> None:
            pct = round(100 * done / max(total, 1))

            def show() -> None:
                if run == self._run_id and "weights" not in self.results:
                    self.detail_labels["weights"].setText(f"Checking the SHA-256... {pct}%")

            self._worker.post(show)

        self._worker.run(self.checks.gpu, lambda r, e: got(r, e, ("gpu", "driver")))
        self._worker.run(lambda: [self.checks.cuda()], lambda r, e: got(r, e, ("cuda",)))
        self._worker.run(
            lambda: [self.checks.weights(progress)], lambda r, e: got(r, e, ("weights",))
        )

    def _set(self, c: pf.Check) -> None:
        self.results[c.key] = c
        self._show(c.key, c.state, c.detail, c.fix if c.state == pf.FAIL else "")
        self._summarize()

    def _summarize(self) -> None:
        """The top line: checking, all passed (with Next), or which checks need work."""
        labels = dict(ROWS)
        failed = [
            labels[k] for k, _ in ROWS if k in self.results and self.results[k].state == pf.FAIL
        ]
        if failed:
            n = len(failed)
            text = (
                f"{n} check{'s' if n > 1 else ''} need{'' if n > 1 else 's'} attention: "
                f"{', '.join(failed)}. Follow the steps under each, then click Run again."
            )
            colour = LOOK[pf.FAIL][1]
        elif len(self.results) < len(ROWS):
            text, colour = "Checking this machine...", LOOK[RUNNING][1]
        else:
            text = "All checks passed: this machine is ready for SAM 3 Roto. Click Next."
            colour = LOOK[pf.PASS][1]
        self.summary.setText(text)
        self.summary.setStyleSheet(f"color: {colour}; font-weight: bold")
        ok = self.passed
        self.next_btn.setVisible(ok)
        if ok:
            self.next_btn.setDefault(True)
        self._fit_height()

    def _fit_height(self) -> None:
        """Grow an open panel to the height its wrapped texts need. A dialog's minimum size
        ignores height for width, so a fix that wraps after opening was cut off (showing does
        fit it, so a closed panel is left alone)."""
        lay = self.layout()
        if lay is None or not self.isVisible():
            return
        lay.activate()
        need = lay.totalHeightForWidth(self.width())
        if need > self.height():
            self.resize(self.width(), need)

    def _next(self) -> None:
        self.proceed.emit()
        self.accept()

    def _show(self, key: str, state: str, detail: str, fix: str) -> None:
        text, colour = LOOK[state]
        self.state_labels[key].setText(text)
        self.state_labels[key].setStyleSheet(f"color: {colour}; font-weight: bold")
        self.detail_labels[key].setText(detail)
        self.fix_labels[key].setText(fix)
        self.fix_labels[key].setVisible(bool(fix))

    def setup_weights(self) -> WeightsDialog:
        dlg = WeightsDialog(self)
        dlg.installed.connect(self._weights_installed)
        dlg.open()
        return dlg

    def _weights_installed(self, state: W.WeightsState) -> None:
        self._set(pf.weights_check(state))
        self.weights_installed.emit(state)
        if not self.running:
            self.checked.emit(self.passed)

    def done(self, result: int) -> None:
        self._worker.shutdown()
        super().done(result)
