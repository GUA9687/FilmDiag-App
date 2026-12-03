"""Native Qt controls used by the FilmDiag roll editor."""

from math import ceil, floor

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QVBoxLayout, QWidget,
)


def button(text, name, tip=None):
    widget = QPushButton(text)
    widget.setObjectName(name)
    widget.setAccessibleName(tip or text)
    if tip:
        widget.setToolTip(tip)
    return widget


def pixmap(image):
    from PySide6.QtGui import QImage
    height, width = image.shape[:2]
    return QPixmap.fromImage(QImage(image.data, width, height, image.strides[0],
                                    QImage.Format.Format_RGB888).copy())


class PhotoPane(QWidget):
    """Draw one image. The comparison shares normalized coordinates in both panes."""

    def __init__(self, comparison, title):
        super().__init__()
        self.compare = comparison
        self.image = QPixmap()
        self.tile = QPixmap()
        self.anchor = None
        self.setAccessibleName(title)
        self.setMinimumSize(50, 65)
        self.setMouseTracking(True)

    def fit_scale(self):
        width, height = self.compare.dimensions
        # Scale is expressed in physical screen pixels per scan pixel.
        return min(self.width() / width, self.height() / height) * self.devicePixelRatioF()

    def drawn_size(self):
        width, height = self.compare.dimensions
        scale = (self.compare.scale or self.fit_scale()) / self.devicePixelRatioF()
        return width * scale, height * scale

    def origin(self):
        width, height = self.drawn_size()
        dpr = self.devicePixelRatioF()
        def start(view, extent, position):
            value = ((view - extent) / 2 if extent <= view else
                     min(0., max(view - extent, view / 2 - extent * position)))
            return round(value * dpr) / dpr
        return QPointF(start(self.width(), width, self.compare.center.x()),
                       start(self.height(), height, self.compare.center.y()))

    def visible_bounds(self):
        origin = self.origin()
        width, height = self.compare.dimensions
        scale = self.compare.scale / self.devicePixelRatioF()
        return (max(0, floor(-origin.x() / scale)), max(0, floor(-origin.y() / scale)),
                min(width, ceil((self.width() - origin.x()) / scale)),
                min(height, ceil((self.height() - origin.y()) / scale)))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#151719"))
        if self.image.isNull():
            return
        if self.compare.native:
            if self.tile.isNull():
                painter.setPen(QColor("#bfc3c6"))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "正在读取原像素…")
                return
            left, top, _, _ = self.compare.tile_bounds
            scale = self.compare.scale / self.devicePixelRatioF()
            painter.translate(self.origin())
            painter.scale(scale, scale)
            painter.drawPixmap(left, top, self.tile)
        else:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            width, height = self.drawn_size()
            origin = self.origin()
            painter.drawPixmap(QRectF(origin.x(), origin.y(), width, height), self.image,
                               QRectF(self.image.rect()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.compare.native:
            self.compare.viewportChanged.emit()

    def event(self, event):
        if event.type() == QEvent.Type.DevicePixelRatioChange and self.compare.native:
            self.compare.viewportChanged.emit()
        return super().event(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.compare.scale is not None:
            self.anchor = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event):
        if self.anchor is None:
            return
        delta = event.position() - self.anchor
        self.anchor = event.position()
        width, height = self.drawn_size()
        if width and height:
            origin = self.origin() + delta
            def coord(view, extent, start):
                if extent <= view:
                    return .5
                return (view / 2 - min(0., max(view - extent, start))) / extent
            self.compare.center = QPointF(coord(self.width(), width, origin.x()),
                                          coord(self.height(), height, origin.y()))
            self.compare.view_changed()

    def mouseReleaseEvent(self, event):
        self.anchor = None
        self.unsetCursor()

    def wheelEvent(self, event):
        direction = event.angleDelta().y()
        if not direction or self.image.isNull():
            return
        self.compare.change_zoom(1.25 if direction > 0 else .8, self, event.position())
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if not self.image.isNull():
            if self.compare.scale is not None:
                self.compare.fit()
            else:
                self.compare.set_scale(1., self, event.position())


class CompareView(QWidget):
    zoomChanged = Signal(str)
    viewportChanged = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("compareView")
        self.scale = None
        self.dimensions = (1, 1)
        self.tile_bounds = None
        self.center = QPointF(.5, .5)
        self.panes = []
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        for title in ("原图", "调整后"):
            box = QFrame()
            box.setObjectName("photoFrame")
            column = QVBoxLayout(box)
            column.setSpacing(0)
            column.setContentsMargins(1, 1, 1, 1)
            label = QLabel(title)
            label.setObjectName("photoLabel")
            column.addWidget(label)
            pane = PhotoPane(self, title)
            column.addWidget(pane, 1)
            self.panes.append(pane)
            row.addWidget(box, 1)

    @property
    def native(self):
        return self.scale is not None and self.scale >= 1.

    def set_images(self, original, result, dimensions=None):
        if dimensions is not None:
            self.dimensions = dimensions
        for pane, value in zip(self.panes, (original, result)):
            pane.image = pixmap(value) if value is not None else QPixmap()
            pane.tile = QPixmap()
            pane.update()
        self.tile_bounds = None

    def visible_bounds(self):
        if not self.native or self.panes[0].image.isNull():
            return None
        a, b = (pane.visible_bounds() for pane in self.panes)
        return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])

    def set_tiles(self, bounds, original, result):
        self.tile_bounds = bounds
        for pane, value in zip(self.panes, (original, result)):
            pane.tile = pixmap(value)
            pane.update()

    def fit(self):
        self.scale = None
        self.center = QPointF(.5, .5)
        self.view_changed()
        self.zoomChanged.emit("适应")

    def change_zoom(self, factor, pane=None, cursor=None):
        pane = pane or self.panes[0]
        scale = self.scale or pane.fit_scale()
        target = scale * factor
        # Land exactly on 100% when moving past it on the wheel.
        if (scale - 1) * (target - 1) < 0:
            target = 1.
        self.set_scale(target, pane, cursor)

    def set_scale(self, scale, pane=None, cursor=None):
        pane = pane or self.panes[0]
        if pane.image.isNull():
            return
        minimum = min(1., pane.fit_scale())
        level = max(minimum, min(16., scale))
        if cursor is not None:
            width, height = pane.drawn_size()
            origin = pane.origin()
            x = (cursor.x() - origin.x()) / width
            y = (cursor.y() - origin.y()) / height
            ratio = level / (self.scale or pane.fit_scale())
            self.center = QPointF(
                min(1., max(0., x + (pane.width() / 2 - cursor.x()) / (width * ratio))),
                min(1., max(0., y + (pane.height() / 2 - cursor.y()) / (height * ratio))))
        self.scale = level
        self.view_changed()
        self.zoomChanged.emit(f"{level:.0%}")

    def view_changed(self):
        for pane in self.panes:
            pane.update()
        self.viewportChanged.emit()


class ResetSlider(QSlider):
    resetRequested = Signal()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(False)
            self.resetRequested.emit()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)


class Adjustment(QWidget):
    changed = Signal()
    committed = Signal()

    def __init__(self, key, label, low, high, default, scale=1, suffix=""):
        super().__init__()
        self.key, self.default, self.scale, self.suffix = key, default, scale, suffix
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(6)
        layout.setVerticalSpacing(0)
        caption = QLabel(label)
        self.readout = QLabel()
        self.readout.setObjectName("number")
        self.readout.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.slider = ResetSlider(Qt.Orientation.Horizontal)
        self.slider.setObjectName(key)
        self.slider.setAccessibleName(label)
        self.slider.setToolTip("双击滑块恢复默认值")
        self.slider.setRange(low, high)
        self.slider.setPageStep(max(1, (high - low) // 10))
        caption.setBuddy(self.slider)
        layout.addWidget(caption, 0, 0)
        layout.addWidget(self.readout, 0, 1)
        layout.addWidget(self.slider, 1, 0, 1, 2)
        self.slider.valueChanged.connect(self._changed)
        self.slider.sliderReleased.connect(self.committed)
        self.slider.resetRequested.connect(lambda: self.set_value(self.default))
        self.set_value(default)
        self._readout()

    def value(self):
        return self.slider.value() / self.scale if self.scale != 1 else self.slider.value()

    def set_value(self, value):
        self.slider.setValue(round(value * self.scale))

    def _readout(self):
        value = self.value()
        if self.key == "exposure":
            number = f"{value:+.1f}" if value else "0.0"
        else:
            number = str(value) if self.key == "warmth" or not value else f"{value:+d}"
        self.readout.setText(number + self.suffix)

    def _changed(self):
        self._readout()
        self.changed.emit()
        if not self.slider.isSliderDown():
            self.committed.emit()


STYLE = """
QWidget { background: #222528; color: #e6e8e9; font-family: "Segoe UI", "Microsoft YaHei UI"; font-size: 10pt; }
QMainWindow, QWidget#workspace { background: #1c1e20; }
QFrame#appBar, QFrame#statusBar { background: #26292c; }
QLabel { background: transparent; }
QLabel#brand { color: #f3f3ef; font-size: 17pt; font-weight: 700; }
QLabel#subtitle, QLabel#subtle { color: #a5aaac; }
QLabel#headline { color: #f1f2ee; font-size: 14pt; font-weight: 600; }
QLabel#section { color: #e9eae7; font-size: 11pt; font-weight: 600; }
QLabel#number { color: #e2d1b7; font-family: Consolas, "Microsoft YaHei UI"; }
QLabel#photoLabel { color: #afb4b5; padding: 4px 9px; background: #232629; }
QFrame#photoFrame, QWidget#emptyPage { background: #151719; }
QFrame#editorPanel { background: #292c2e; border-left: 1px solid #3a3d3f; }
QFrame#editorPanel QWidget { background: transparent; }
QFrame#rule { background: #46494a; max-height: 1px; }
QPushButton, QComboBox, QLineEdit { border: 1px solid #505455; border-radius: 4px; padding: 5px 10px; background: #343739; color: #f1f2ee; }
QPushButton:hover, QComboBox:hover { background: #414543; border-color: #878b86; }
QPushButton:pressed { background: #505551; }
QPushButton:disabled, QComboBox:disabled { color: #777b7a; border-color: #414443; }
QPushButton#exportRoll, QPushButton#chooseEmpty, QPushButton#confirmExport { background: #dec49a; border-color: #dec49a; color: #26231f; font-weight: 600; }
QPushButton#exportRoll:hover, QPushButton#chooseEmpty:hover, QPushButton#confirmExport:hover { background: #ecd4af; }
QPushButton#exportRoll:disabled { background: #4c4942; border-color: #57544d; color: #999185; }
QPushButton#zoomMinus, QPushButton#zoomPlus, QPushButton#zoomFit { padding: 2px 5px; }
QListWidget { border: none; background: #1d1f21; }
QListWidget::item { border: 1px solid transparent; border-radius: 3px; color: #c6cac8; padding: 2px; }
QListWidget::item:hover { background: #333638; }
QListWidget::item:selected { background: #3e3b36; border-color: #c8ad87; color: white; }
QSlider::groove:horizontal { height: 3px; background: #565a5b; border-radius: 1px; }
QSlider::sub-page:horizontal { background: #aa9d88; }
QSlider::handle:horizontal { width: 12px; margin: -5px 0; background: #e0d8ca; border-radius: 6px; }
QSlider { min-height: 20px; }
QSlider::handle:horizontal:disabled { background: #636667; }
QSlider::sub-page:horizontal:disabled { background: #505355; }
QLabel:disabled, QLabel#number:disabled { color: #797e80; }
QProgressBar { background: #444846; color: #ddd; border: none; border-radius: 2px; max-height: 5px; }
QProgressBar::chunk { background: #c9ae88; }
QScrollArea { border: none; }
QScrollBar:vertical { background: #232528; width: 10px; }
QScrollBar::handle:vertical { background: #525656; min-height: 15px; border-radius: 4px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QSplitter::handle { background: #35383a; }
QWidget:focus, QListWidget:focus { outline: 1px solid #d6bb94; }
"""
