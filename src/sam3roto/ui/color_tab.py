"""Color tab (PRD 11; FR-COL-02, decision 0013): the model-input controls.

Exposure target (w), exposure offset (EV) and rolloff knee (PRD 6), with the shot-wide gain
they give. Apply and Recompute exposure change the frames SAM receives for the whole shot,
so the window (`MainWindow.apply_color`) asks first when masks exist, flags them stale,
saves the settings and reopens the session with new model frames. Not an undo step.
"""

from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from sam3roto.core.project import ColorBlock
from sam3roto.io.model_input import COLOR_RANGES

NOTE = (
    "These change the frames SAM sees for the whole shot. Masks made before stay visible, "
    "marked stale, until you propagate again. A change cannot be undone; set the old value "
    "again to go back."
)
# name: (label, step, decimals, help)
CONTROLS = {
    "w": ("Exposure target", 0.05, 2, "The shot's 99th percentile brightness maps to this."),
    "ev": ("Exposure offset", 0.25, 2, "Stops added to the shot-wide exposure."),
    "knee": ("Rolloff knee", 0.05, 2, "Values above this compress smoothly toward white."),
}


@dataclass(frozen=True)
class ColorEdit:
    w: float
    ev: float
    knee: float
    recompute: bool  # sample the plate again for the gain


class ColorTab(QWidget):
    apply_requested = Signal(object)  # ColorEdit

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Color")
        self.color: ColorBlock | None = None
        self.spins: dict[str, QDoubleSpinBox] = {}
        form = QFormLayout()
        for name, (label, step, decimals, help_text) in CONTROLS.items():
            lo, hi = COLOR_RANGES[name]
            spin = QDoubleSpinBox()
            spin.setObjectName(f"color_{name}")
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setDecimals(decimals)
            spin.setToolTip(f"{help_text} {lo:g} to {hi:g}.")
            spin.valueChanged.connect(lambda _: self._edited())
            form.addRow(label, spin)
            self.spins[name] = spin
        self.gain = QLabel()
        self.gain.setObjectName("color_gain")
        form.addRow("Exposure gain", self.gain)
        note = QLabel(NOTE)
        note.setWordWrap(True)
        note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.clicked.connect(lambda: self.apply_requested.emit(self.edit()))
        self.revert_btn = QPushButton("Revert")
        self.revert_btn.clicked.connect(lambda: self.set_color(self.color))
        self.recompute_btn = QPushButton("Recompute exposure")
        self.recompute_btn.setToolTip("Measure the shot's brightness again from the plate.")
        self.recompute_btn.clicked.connect(
            lambda: self.apply_requested.emit(self.edit(recompute=True))
        )
        row = QHBoxLayout()
        row.addWidget(self.apply_btn)
        row.addWidget(self.revert_btn)
        row.addStretch(1)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.recompute_btn)
        lay.addLayout(row)
        lay.addWidget(note)
        lay.addStretch(1)
        self.set_color(None)

    def set_color(self, color: ColorBlock | None) -> None:
        """Show a project's colour block (None: no project)."""
        self.color = color
        for name, spin in self.spins.items():
            spin.blockSignals(True)
            spin.setValue(getattr(color, name) if color else getattr(ColorBlock(), name))
            spin.blockSignals(False)
        gain = color.gain if color else None
        self.gain.setText(f"{gain:.4f}" if gain is not None else "")
        self._edited()

    def edit(self, recompute: bool = False) -> ColorEdit:
        v = {name: round(spin.value(), 4) for name, spin in self.spins.items()}
        return ColorEdit(v["w"], v["ev"], v["knee"], recompute)

    @property
    def dirty(self) -> bool:
        if self.color is None:
            return False
        e = self.edit()
        return (e.w, e.ev, e.knee) != (self.color.w, self.color.ev, self.color.knee)

    def _edited(self) -> None:
        self.apply_btn.setEnabled(self.dirty)
        self.revert_btn.setEnabled(self.dirty)
        self.recompute_btn.setEnabled(self.color is not None)
