"""Viewer (PRD 11): the plate or the model view, zoom and pan, tools and prompt markers, in
plate pixels.

Scene coordinates are plate pixels with pixel centres on whole numbers (the convention of
masks and splines), so pixel (i, j) covers [i - 0.5, i + 0.5] x [j - 0.5, j + 0.5]. Any
image (a proxy at a fraction of the plate, or a model frame) is scaled onto the plate area
it covers, so overlays and prompts always work in plate pixels. Prompts (`clicked`,
`boxed`, `prompts.jsonl`) measure from the plate's top-left corner, as the engine and SAM
do: the centre of pixel (i, j) is (i + 0.5, j + 0.5).
"""

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QMouseEvent,
    QPainterPath,
    QPen,
    QPixmap,
    QTransform,
    QWheelEvent,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QWidget,
)

ZOOM_PER_NOTCH = 1.25  # one mouse-wheel notch (120 units)
MARKER_RADIUS = 6.0  # screen px, at any zoom
BUSY_RADIUS = 13.0  # screen px: the ring around a click waiting for its mask
BUSY_TICK_MS = 40  # the ring's dashes march at 25 steps a second
MIN_BOX = 2.0  # plate px: a smaller drag is not a box


@dataclass(frozen=True)
class Marker:
    """A prompt drawn on the current frame: a click (`label` 1 positive, 0 negative) at
    (x, y), or a box (x, y, x1, y1); plate px from the corner."""

    color: str
    x: float
    y: float
    label: int = 1
    x1: float | None = None  # a box when set
    y1: float | None = None


def click_glyph(label: int, r: float = MARKER_RADIUS) -> QPainterPath:
    """A circle with a plus (positive) or a minus (negative): told apart by shape, not by
    colour (PRD 12, colour-vision deficiencies)."""
    path = QPainterPath()
    path.addEllipse(QPointF(0, 0), r, r)
    a = r * 0.55
    path.moveTo(-a, 0)
    path.lineTo(a, 0)
    if label:
        path.moveTo(0, -a)
        path.lineTo(0, a)
    return path


def to_pixmap(img: np.ndarray) -> QPixmap:
    """uint8 (H, W, 3) RGB or (H, W, 4) RGBA to a QPixmap (copied, so `img` may go)."""
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    fmt = QImage.Format.Format_RGBA8888 if img.shape[2] == 4 else QImage.Format.Format_RGB888
    return QPixmap.fromImage(QImage(img.data, w, h, img.strides[0], fmt))


def outline_path(polys: list[np.ndarray]) -> QPainterPath:
    path = QPainterPath()
    for p in polys:
        path.moveTo(float(p[0, 0]), float(p[0, 1]))
        for x, y in p[1:]:
            path.lineTo(float(x), float(y))
        path.closeSubpath()
    return path


class Viewer(QGraphicsView):
    hovered = Signal(float, float)  # plate px under the mouse
    clicked = Signal(float, float, int)  # Add or Remove point: x, y from the corner, label
    boxed = Signal(float, float, float, float)  # Box tool: x0, y0, x1, y1 from the corner
    zoomed = Signal()  # fit, 1:1 or the wheel changed the zoom

    def __init__(self, opengl: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("viewer")
        if opengl:
            self.setViewport(QOpenGLWidget())
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#151515"))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setMouseTracking(True)
        # Pan with the middle button, as in compositing apps: no scroll bars.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.image = QGraphicsPixmapItem()
        self.image.setTransformationMode(Qt.TransformationMode.FastTransformation)
        self.scene().addItem(self.image)
        self.fill = QGraphicsPixmapItem()  # masks at 35% (PRD 11), above the image
        self.fill.setZValue(1)
        self.scene().addItem(self.fill)
        self.outlines: list[QGraphicsPathItem] = []
        self.show_fill = True
        self.show_outline = True
        self.markers: list[QGraphicsItem] = []
        self.show_prompts = True
        self.plate = QRectF()
        self.tool = "select"
        self._pan_from: QPointF | None = None
        self._box_from: QPointF | None = None
        self.rubber = QGraphicsRectItem()  # the box being dragged
        pen = QPen(QColor("#ffffff"), 1, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        self.rubber.setPen(pen)
        self.rubber.setZValue(4)
        self.rubber.setVisible(False)
        self.scene().addItem(self.rubber)
        self.busy: list[QGraphicsEllipseItem] = []  # rings around clicks waiting for a mask
        self._dash = 0.0
        self._spin = QTimer(self)
        self._spin.setInterval(BUSY_TICK_MS)
        self._spin.timeout.connect(self._march)

    def set_tool(self, tool: str) -> None:
        """select, add_point, remove_point or box (PRD 11 toolbar)."""
        self.tool = tool
        self._box_from = None
        self.rubber.setVisible(False)
        cross = tool in ("add_point", "remove_point", "box")
        self.viewport().setCursor(
            Qt.CursorShape.CrossCursor if cross else Qt.CursorShape.ArrowCursor
        )

    def set_prompts(self, markers: list[Marker]) -> None:
        """Prompt markers of the current frame, replacing the previous ones (PRD 11)."""
        for item in self.markers:
            self.scene().removeItem(item)
        self.markers = []
        for m in markers:
            pen = QPen(QColor("#000000"), 1.5)
            pen.setCosmetic(True)
            if m.x1 is not None and m.y1 is not None:
                item: QGraphicsItem = QGraphicsRectItem(
                    QRectF(QPointF(m.x - 0.5, m.y - 0.5), QPointF(m.x1 - 0.5, m.y1 - 0.5))
                )
                pen = QPen(QColor(m.color), 1, Qt.PenStyle.DashLine)
                pen.setCosmetic(True)
                item.setPen(pen)
            else:
                glyph = QGraphicsPathItem(click_glyph(m.label))
                glyph.setPen(pen)
                glyph.setBrush(QBrush(QColor(m.color)))
                glyph.setPos(m.x - 0.5, m.y - 0.5)
                glyph.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                item = glyph
            item.setZValue(3)
            item.setVisible(self.show_prompts)
            self.scene().addItem(item)
            self.markers.append(item)

    def set_busy(self, points: list[tuple[float, float]]) -> None:
        """A marching ring around each click (scene px) whose mask is still being made
        (decision 0015 item 5), the same size on screen at any zoom."""
        for item in self.busy:
            self.scene().removeItem(item)
        self.busy = []
        r = BUSY_RADIUS
        for x, y in points:
            for color, width, style in (
                (QColor(0, 0, 0, 170), 4.0, Qt.PenStyle.SolidLine),
                (QColor("#ffffff"), 2.0, Qt.PenStyle.DashLine),
            ):
                item = QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r)
                item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                pen = QPen(color, width, style)
                pen.setCosmetic(True)
                item.setPen(pen)
                item.setPos(x, y)
                item.setZValue(5)
                self.scene().addItem(item)
                self.busy.append(item)
        if self.busy:
            self._spin.start()
        else:
            self._spin.stop()

    def _march(self) -> None:
        self._dash = (self._dash + 0.5) % 6.0  # a dash and its gap: 6 pen widths
        for item in self.busy[1::2]:
            pen = item.pen()
            pen.setDashOffset(self._dash)
            item.setPen(pen)

    def set_prompts_visible(self, visible: bool) -> None:
        self.show_prompts = visible
        for item in self.markers:
            item.setVisible(visible)

    def _corner(self, event: QMouseEvent) -> QPointF:
        """The plate position under the mouse, from the plate corner (pixel centres +0.5)."""
        p = self.mapToScene(event.position().toPoint())
        return QPointF(p.x() + 0.5, p.y() + 0.5)

    def _on_plate(self, p: QPointF) -> bool:
        return 0 <= p.x() <= self.plate.width() and 0 <= p.y() <= self.plate.height()

    def set_plate(self, width: int, height: int) -> None:
        """The display window, `width` x `height` plate px."""
        self.plate = QRectF(-0.5, -0.5, width, height)
        margin = max(width, height)
        self.setSceneRect(self.plate.adjusted(-margin, -margin, margin, margin))

    def show_image(self, img: np.ndarray, area: QRectF | None = None) -> None:
        """Show `img` stretched over `area` (pixel edges in plate px; default: the plate)."""
        area = area if area is not None else self.plate
        h, w = img.shape[:2]
        self.image.setPixmap(to_pixmap(img))
        self.image.setTransform(QTransform.fromScale(area.width() / w, area.height() / h))
        self.image.setPos(area.topLeft())

    def set_overlay(
        self, fill: QImage | np.ndarray | None, outlines: list[tuple[str, list[np.ndarray]]]
    ):
        """Mask fill (an indexed QImage or RGBA array at mask size, stretched over the
        plate) and outlines (polygons in plate px, one cosmetic pixel wide), replacing the
        previous ones."""
        if fill is None:
            self.fill.setPixmap(QPixmap())
        else:
            if isinstance(fill, QImage):
                h, w = fill.height(), fill.width()
                self.fill.setPixmap(QPixmap.fromImage(fill))
            else:
                h, w = fill.shape[:2]
                self.fill.setPixmap(to_pixmap(fill))
            sx, sy = self.plate.width() / w, self.plate.height() / h
            self.fill.setTransform(QTransform.fromScale(sx, sy))
            self.fill.setPos(self.plate.topLeft())
        for item in self.outlines:
            self.scene().removeItem(item)
        self.outlines = []
        for color, polys in outlines:
            pen = QPen(QColor(color))
            pen.setCosmetic(True)
            pen.setWidth(1)
            item = QGraphicsPathItem(outline_path(polys))
            item.setPen(pen)
            item.setZValue(2)
            self.scene().addItem(item)
            self.outlines.append(item)
        self.set_overlay_visible(self.show_fill, self.show_outline)

    def set_overlay_visible(self, fill: bool, outline: bool) -> None:
        """Fill and outline toggle independently (PRD 11)."""
        self.show_fill, self.show_outline = fill, outline
        self.fill.setVisible(fill)
        for item in self.outlines:
            item.setVisible(outline)

    def fit(self) -> None:
        """F: the whole plate in view."""
        self.fitInView(self.plate, Qt.AspectRatioMode.KeepAspectRatio)
        self.zoomed.emit()

    def one_to_one(self) -> None:
        """Home: one plate pixel per screen pixel."""
        self.setTransform(QTransform())
        self.centerOn(self.plate.center())
        self.zoomed.emit()

    def zoom_factor(self) -> float:
        return self.transform().m11()

    def wheelEvent(self, event: QWheelEvent) -> None:
        f = ZOOM_PER_NOTCH ** (event.angleDelta().y() / 120.0)
        self.scale(f, f)
        self.zoomed.emit()

    def screen_px_per_plate_px(self) -> float:
        """Physical screen pixels per plate pixel at the current zoom."""
        return self.zoom_factor() * self.devicePixelRatioF()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_from = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() == Qt.MouseButton.LeftButton and self.tool != "select":
            p = self._corner(event)
            if not self._on_plate(p):
                return
            if self.tool == "box":
                self._box_from = p
                self.rubber.setRect(QRectF(p, p).translated(-0.5, -0.5))
                self.rubber.setVisible(True)
                return
            alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            label = 0 if self.tool == "remove_point" or alt else 1  # Alt: negative (PRD 11)
            self.clicked.emit(p.x(), p.y(), label)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pan_from is not None:
            d = event.position() - self._pan_from
            self._pan_from = event.position()
            h, v = self.horizontalScrollBar(), self.verticalScrollBar()
            h.setValue(h.value() - round(d.x()))
            v.setValue(v.value() - round(d.y()))
            return
        p = self.mapToScene(event.position().toPoint())
        self.hovered.emit(p.x(), p.y())
        if self._box_from is not None:
            q = self._clamp(self._corner(event))
            self.rubber.setRect(QRectF(self._box_from, q).normalized().translated(-0.5, -0.5))
            return
        super().mouseMoveEvent(event)

    def _clamp(self, p: QPointF) -> QPointF:
        w, h = self.plate.width(), self.plate.height()
        return QPointF(min(max(p.x(), 0.0), w), min(max(p.y(), 0.0), h))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._pan_from is not None:
            self._pan_from = None
            self.unsetCursor()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._box_from is not None:
            r = QRectF(self._box_from, self._clamp(self._corner(event))).normalized()
            self._box_from = None
            self.rubber.setVisible(False)
            if r.width() >= MIN_BOX and r.height() >= MIN_BOX:
                self.boxed.emit(r.left(), r.top(), r.right(), r.bottom())
            return
        super().mouseReleaseEvent(event)
