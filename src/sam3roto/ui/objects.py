"""Object list (PRD 11 left dock; FR-LAY-01, FR-LAY-05): colour swatch, name, visibility,
lock and badges, front object first; drag to reorder layers.

The widget edits a copy of what it shows; `apply_to` writes names, visibility, lock and
layer order back into the project, which the window then saves.
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QDropEvent, QIcon, QMouseEvent, QPixmap
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget, QTreeWidgetItem

from sam3roto.core.project import Project

NAME, VISIBLE, LOCKED, BADGES = range(4)
ID_ROLE = Qt.ItemDataRole.UserRole


def swatch(color: str, size: int = 12) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(QColor(color))
    return QIcon(pix)


class ObjectList(QTreeWidget):
    changed = Signal()  # a name, visibility, lock or the layer order was edited
    current = Signal(object)  # the selected object's id, or None

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("objects")
        self.setColumnCount(4)
        self.setHeaderLabels(["Object", "Show", "Lock", ""])
        self.setRootIsDecorated(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        head = self.header()
        head.setStretchLastSection(False)
        head.setSectionResizeMode(NAME, QHeaderView.ResizeMode.Stretch)
        for col in (VISIBLE, LOCKED, BADGES):
            head.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self._names: dict[str, str] = {}
        self._filling = False
        self.itemChanged.connect(self._edited)
        self.itemSelectionChanged.connect(lambda: self.current.emit(self.selected()))

    def set_objects(self, project: Project, badges: dict[str, str] | None = None) -> None:
        """Show the project's objects, front first, keeping the selection where possible."""
        keep = self.selected()
        self._filling = True
        self.clear()
        self._names = {o.id: o.name for o in project.objects}
        for oid in project.layer_order:
            o = project.object(oid)
            it = QTreeWidgetItem([o.name, "", "", (badges or {}).get(oid, "")])
            it.setData(NAME, ID_ROLE, oid)
            it.setIcon(NAME, swatch(o.color))
            it.setFlags(
                Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsEditable
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsDragEnabled
            )
            it.setCheckState(
                VISIBLE, Qt.CheckState.Checked if o.visible else Qt.CheckState.Unchecked
            )
            it.setCheckState(LOCKED, Qt.CheckState.Checked if o.locked else Qt.CheckState.Unchecked)
            self.addTopLevelItem(it)
            if oid == keep:
                it.setSelected(True)
        self._filling = False

    def rows(self) -> list[QTreeWidgetItem]:
        out = []
        for i in range(self.topLevelItemCount()):
            it = self.topLevelItem(i)
            assert it is not None
            out.append(it)
        return out

    def ids(self) -> list[str]:
        """Object ids as listed: the layer order, front first."""
        return [it.data(NAME, ID_ROLE) for it in self.rows()]

    def item(self, oid: str) -> QTreeWidgetItem:
        for it in self.rows():
            if it.data(NAME, ID_ROLE) == oid:
                return it
        raise KeyError(oid)

    def selected(self) -> str | None:
        items = self.selectedItems()
        return items[0].data(NAME, ID_ROLE) if items else None

    def select(self, oid: str | None) -> None:
        self.clearSelection()
        if oid is not None:
            self.item(oid).setSelected(True)

    def _edited(self, it: QTreeWidgetItem, column: int) -> None:
        if self._filling:
            return
        if column == NAME:
            oid, name = it.data(NAME, ID_ROLE), it.text(NAME).strip()
            taken = {n for o, n in self._names.items() if o != oid}
            if not name or name in taken:  # names are unique (export layer names)
                self._filling = True
                it.setText(NAME, self._names[oid])
                self._filling = False
                return
            self._names[oid] = name
        self.changed.emit()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """A click on empty space selects no object, so the next prompt makes a new one
        (PRD 11)."""
        if self.itemAt(event.position().toPoint()) is None:
            self.clearSelection()
        super().mousePressEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        super().dropEvent(event)
        self.changed.emit()

    def apply_to(self, project: Project) -> None:
        """Write names, visibility, lock and layer order into `project`."""
        for it in self.rows():
            o = project.object(it.data(NAME, ID_ROLE))
            o.name = it.text(NAME)
            o.visible = it.checkState(VISIBLE) == Qt.CheckState.Checked
            o.locked = it.checkState(LOCKED) == Qt.CheckState.Checked
        project.layer_order = self.ids()
