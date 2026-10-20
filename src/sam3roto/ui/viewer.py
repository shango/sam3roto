"""Viewer (PRD 11): the plate or the model view, zoom and pan, in plate pixels.

Scene coordinates are plate pixels with pixel centres on whole numbers (the convention of
masks and splines), so pixel (i, j) covers [i - 0.5, i + 0.5] x [j - 0.5, j + 0.5]. Any
image (a proxy at a fraction of the plate, or a model frame) is scaled onto the plate area
it covers, so overlays and prompts always work in plate pixels.
"""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPixmap, QTransform, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QWidget

ZOOM_PER_NOTCH = 1.25  # one mouse-wheel notch (120 units)


def to_pixmap(img: np.ndarray) -> QPixmap:
    """uint8 (H, W, 3) RGB to a QPixmap (copied, so `img` may go)."""
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    qimg = QImage(img.data, w, h, img.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)


class Viewer(QGraphicsView):
    hovered = Signal(float, float)  # plate px under the mouse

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
        self.plate = QRectF()
        self._pan_from: QPointF | None = None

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

    def fit(self) -> None:
        """F: the whole plate in view."""
        self.fitInView(self.plate, Qt.AspectRatioMode.KeepAspectRatio)

    def one_to_one(self) -> None:
        """Home: one plate pixel per screen pixel."""
        self.setTransform(QTransform())
        self.centerOn(self.plate.center())

    def zoom_factor(self) -> float:
        return self.transform().m11()

    def wheelEvent(self, event: QWheelEvent) -> None:
        f = ZOOM_PER_NOTCH ** (event.angleDelta().y() / 120.0)
        self.scale(f, f)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_from = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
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
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._pan_from is not None:
            self._pan_from = None
            self.unsetCursor()
            return
        super().mouseReleaseEvent(event)
