#!/usr/bin/env python3
"""
editor.py -- prototype profile editor. Step 1: the canvas, still empty.

The view works directly in model coordinates: x to the right, y UP, the same
scale on both axes. Qt's scene y axis points down, so the view transform carries
a -1 on y; everything above this line therefore talks in the units the profile
is written in (cm, in the example), with no conversion anywhere else.

    wheel         zoom about the cursor
    middle drag   pan
    Home          fit / reset

    python editor.py                 open the window
    python editor.py --shot out.png  render once and exit (for screenshots)
"""

import sys

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QGraphicsScene, QGraphicsView,
                               QLabel, QMainWindow)

BG = QColor("#fbfbfd")
GRID = QColor("#e3e6ec")
GRID_COARSE = QColor("#cdd3dd")
AXIS = QColor("#9aa3b2")

PX_PER_GRID = 48          # aim for roughly this many pixels between grid lines
START_SCALE = 8.0         # pixels per model unit on opening


def _nice(step):
    """Round a step up to the next 1, 2 or 5 times a power of ten."""
    import math
    e = math.floor(math.log10(step)) if step > 0 else 0
    base = step / (10.0 ** e)
    nice = 1.0 if base <= 1.0 else 2.0 if base <= 2.0 else 5.0 if base <= 5.0 else 10.0
    return nice * (10.0 ** e)


class ProfileView(QGraphicsView):
    """A QGraphicsView in model coordinates: x right, y up, uniform scale."""

    def __init__(self, scene, on_cursor=None):
        super().__init__(scene)
        self._pan = None
        self._on_cursor = on_cursor
        self.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(BG)
        self.setMouseTracking(True)
        self.scale(START_SCALE, -START_SCALE)     # model y points up

    # ---- coordinates ------------------------------------------------------

    @property
    def px(self):
        """Model units per pixel -- the one number most drawing code needs."""
        return 1.0 / abs(self.transform().m11())

    def model_pos(self, view_pos):
        p = self.mapToScene(view_pos.toPoint())
        return QPointF(p.x(), p.y())

    # ---- background: grid and axes ---------------------------------------

    def drawBackground(self, painter, rect):
        super().drawBackground(painter, rect)
        step = _nice(PX_PER_GRID * self.px)
        painter.setRenderHint(QPainter.Antialiasing, False)

        for mult, color, width in ((1, GRID, 0.0), (5, GRID_COARSE, 0.0)):
            s = step * mult
            pen = QPen(color)
            pen.setCosmetic(True)
            pen.setWidthF(1.0 if mult == 1 else 1.2)
            painter.setPen(pen)
            x = s * int(rect.left() / s) - s
            while x < rect.right() + s:
                painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                x += s
            y = s * int(rect.top() / s) - s
            while y < rect.bottom() + s:
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
                y += s

        pen = QPen(AXIS)
        pen.setCosmetic(True)
        pen.setWidthF(1.4)
        painter.setPen(pen)
        painter.drawLine(QPointF(rect.left(), 0.0), QPointF(rect.right(), 0.0))
        painter.drawLine(QPointF(0.0, rect.top()), QPointF(0.0, rect.bottom()))

    # ---- navigation -------------------------------------------------------

    def wheelEvent(self, event):
        f = 1.0015 ** event.angleDelta().y()
        self.scale(f, f)
        self._report(event.position())

    def _centre(self):
        vp = self.viewport().rect().center()
        return self.mapToScene(vp)

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            # remember the scene point grabbed; panning keeps it under the cursor
            self._pan = self.mapToScene(event.position().toPoint())
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pan is not None:
            under = self.mapToScene(event.position().toPoint())
            self.centerOn(self._centre() + (self._pan - under))
            event.accept()
            return
        self._report(event.position())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton and self._pan is not None:
            self._pan = None
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Home:
            self.reset_view()
            return
        super().keyPressEvent(event)

    def reset_view(self):
        self.resetTransform()
        self.scale(START_SCALE, -START_SCALE)
        self.centerOn(0.0, 0.0)

    def _report(self, view_pos):
        if self._on_cursor:
            p = self.model_pos(view_pos)
            self._on_cursor(p.x(), p.y(), self.px)


class EditorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Profile editor -- prototype")
        self.resize(1100, 700)

        self.scene = QGraphicsScene(self)
        self.scene.setSceneRect(QRectF(-5000, -5000, 10000, 10000))
        self.view = ProfileView(self.scene, on_cursor=self._cursor)
        self.setCentralWidget(self.view)

        self.hint = QLabel("empty profile", self)
        self.coords = QLabel("", self)
        f = QFont()
        f.setPointSize(9)
        for w in (self.hint, self.coords):
            w.setFont(f)
        self.statusBar().addWidget(self.hint)
        self.statusBar().addPermanentWidget(self.coords)
        self.view.reset_view()

    def _cursor(self, x, y, px):
        self.coords.setText(f"x {x:8.2f}   y {y:8.2f}      {1 / px:.2f} px/unit")


def main(argv):
    app = QApplication(argv)
    win = EditorWindow()
    if "--shot" in argv:                       # render once, no event loop
        path = argv[argv.index("--shot") + 1]
        win.show()
        app.processEvents()
        img = QImage(win.size(), QImage.Format_ARGB32)
        win.render(img)
        img.save(path)
        print(f"wrote {path}")
        return 0
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
