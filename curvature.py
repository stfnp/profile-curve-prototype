"""The curvature comb: a reading of how the profile bends, drawn on it.

A spine every few pixels along the curve, perpendicular to it and as long as
the curvature is there, with a line joining the tips. The spines say where
the bending is; the envelope is what the eye actually reads:

    a step in it      a jump in curvature -- the join a line makes with an
                      arc, which is smooth to look at but not to drive
    a corner in it    a jump in the RATE of change, which is what tells a
                      plain arc from a spiral
    crossing the curve an inflection, where the bend changes sides

Nothing here is editable and nothing is a constraint. It is a reading of the
shape the dimensions produced, which is why it lives apart from them.

The scale is relative: the sharpest curvature anywhere on the profile is
drawn COMB_PX long, and everything else in proportion. That keeps the comb
legible whatever the units are, at the price of the length meaning nothing
on its own -- it is the SHAPE of the envelope that carries the reading, not
how far out it reaches.
"""

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QColor, QFont, QPainterPath, QPen
from PySide6.QtWidgets import QCheckBox, QFrame, QGraphicsPathItem, QVBoxLayout

import numpy as np

from profile import evaluate

COMB = QColor("#b45309")       # warm, so it never reads as part of the profile
COMB_PX = 70.0                 # how long the sharpest spine is drawn, on screen
SPINE_PX = 8.7                 # and how far apart the spines sit along the curve
MIN_SPINES, MAX_SPINES = 12, 225
FLAT = 1e-12                   # below this the whole profile counts as straight
BAR_MARGIN = 12                # the switch's inset from the canvas corner


def _samples(solved, px):
    """Points, headings and curvatures along one segment, spine by spine."""
    n = int(round(solved.L / px / SPINE_PX))
    ss = np.linspace(0.0, solved.L, max(MIN_SPINES, min(n, MAX_SPINES)))
    x, y, theta, kappa = evaluate(solved.start.x, solved.start.y,
                                  solved.start.theta, solved.k0, solved.k1,
                                  solved.L, ss)
    return x, y, theta, kappa


def comb_items(solved, px):
    """The comb for a whole profile as scene items, or none if it is flat.

    One path for the spines and one for the envelope, so the two can take
    different pens. The envelope runs the whole profile rather than one
    polyline per segment: where two segments meet at different curvatures
    the join IS the reading, and breaking the line there would hide it.
    """
    runs = [_samples(s, px) for s in solved]
    if not runs:
        return []
    peak = max(float(np.max(np.abs(k))) for *_, k in runs)
    if peak < FLAT:
        return []                       # nothing bends: a comb would be a lie
    reach = COMB_PX * px / peak

    spines, envelope = QPainterPath(), QPainterPath()
    started = False
    for x, y, theta, kappa in runs:
        # away from the centre of the bend, so the comb wraps the outside and
        # swings through the curve at an inflection rather than jumping sides
        out = kappa * reach
        tx, ty = x + np.sin(theta) * out, y - np.cos(theta) * out
        for j in range(len(x)):
            spines.moveTo(float(x[j]), float(y[j]))
            spines.lineTo(float(tx[j]), float(ty[j]))
            if started:
                envelope.lineTo(float(tx[j]), float(ty[j]))
            else:
                envelope.moveTo(float(tx[j]), float(ty[j]))
                started = True

    out = []
    for path, width, alpha in ((spines, 0.8, 110), (envelope, 1.4, 235)):
        item = QGraphicsPathItem(path)
        pen = QPen(QColor(COMB.red(), COMB.green(), COMB.blue(), alpha))
        pen.setWidthF(width)
        pen.setCosmetic(True)           # a comb is a reading, not a thickness
        item.setPen(pen)
        item.setZValue(-1.0)            # under the profile and its dimensions
        item.setAcceptedMouseButtons(Qt.NoButton)   # never steal a click
        out.append(item)
    return out


class CurvatureBar(QFrame):
    """The switch for the comb, over the bottom-left of the canvas.

    It keeps itself in that corner by watching the canvas for resizes, so
    nothing outside has to remember it is there.
    """

    def __init__(self, parent, on_change):
        super().__init__(parent)
        self.setObjectName("curvatureBar")
        self.setStyleSheet("#curvatureBar { background: rgba(255,255,255,205);"
                           " border: 1px solid #d5dae3; border-radius: 4px; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 6, 11, 6)
        layout.setSpacing(1)
        font = QFont()
        font.setPointSize(8)
        self.box = QCheckBox("Show curvature", self)
        self.box.setFont(font)
        self.box.setToolTip("a spine along the curve for how sharply it bends "
                            "there, scaled to the sharpest on the profile")
        self.box.toggled.connect(lambda _: on_change())
        layout.addWidget(self.box)
        self.adjustSize()
        parent.installEventFilter(self)
        self._settle()

    def shows(self):
        return self.box.isChecked()

    def eventFilter(self, obj, event):
        if obj is self.parent() and event.type() == QEvent.Resize:
            self._settle()
        return False

    def _settle(self):
        self.move(BAR_MARGIN,
                  self.parent().height() - self.height() - BAR_MARGIN)
