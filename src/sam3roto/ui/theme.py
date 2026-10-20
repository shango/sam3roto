"""Dark theme close to compositing apps (PRD 11)."""

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

_ROLES = {
    QPalette.ColorRole.Window: "#2b2b2b",
    QPalette.ColorRole.WindowText: "#d8d8d8",
    QPalette.ColorRole.Base: "#1f1f1f",
    QPalette.ColorRole.AlternateBase: "#262626",
    QPalette.ColorRole.ToolTipBase: "#3a3a3a",
    QPalette.ColorRole.ToolTipText: "#e8e8e8",
    QPalette.ColorRole.Text: "#d8d8d8",
    QPalette.ColorRole.Button: "#353535",
    QPalette.ColorRole.ButtonText: "#d8d8d8",
    QPalette.ColorRole.BrightText: "#ff6b6b",
    QPalette.ColorRole.Highlight: "#c78a2c",
    QPalette.ColorRole.HighlightedText: "#111111",
    QPalette.ColorRole.Link: "#56b4e9",
    QPalette.ColorRole.PlaceholderText: "#808080",
}


# Fusion draws item check boxes with the window colour, nearly invisible on the dark base:
# an explicit border, filled when on (the object list's Show and Lock columns).
STYLE = """
QTreeView::indicator, QListView::indicator {
    width: 12px; height: 12px; border: 1px solid #8a8a8a; border-radius: 2px;
    background: #242424;
}
QTreeView::indicator:checked, QListView::indicator:checked {
    background: #c78a2c; border-color: #e0a64a;
}
"""


def apply_dark(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in _ROLES.items():
        pal.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor("#6e6e6e"))
    app.setPalette(pal)
    app.setStyleSheet(STYLE)
