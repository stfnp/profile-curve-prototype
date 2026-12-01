#!/usr/bin/env python3
"""
dimensions.py -- drawing-style dimension items for the editor canvas.

Radius first: an arrow perpendicular to the curve, pointing the way the curve
bends, labelled with the radius -- how a technical drawing dimensions an arc.
Where it sits follows what the constraint is about: an arc has one radius all
the way along, so it is dimensioned at the middle; a spiral's radius_start and
radius_end belong to its two ends and are drawn there.

The label is the radius the geometry actually HAS at that point, not the number
in the constraint. Those differ whenever a constraint is relative: the usual G2
slot reads radius_start = 0 [PREV], and 0 there means "same as arriving", not
"straight". A drawing should state the geometry.

Items are positioned in model coordinates but painted in PIXELS: they carry
ItemIgnoresTransformations, so an arrow keeps its size at any zoom and the text
is not mirrored by the view's flipped y axis. Inside paint() the local axes are
therefore screen axes, y pointing down -- which is why the normal is built with
a minus on the sine.
"""

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetricsF, QPen,
                           QPolygonF)
from PySide6.QtWidgets import QGraphicsItem

from constraints import to_radius
from profile import evaluate

RADIUS_QUANTITIES = ("radius", "radius_start", "radius_end")

ARROW_PX = 46.0           # length of the dimension arrow
HEAD_PX = 8.0             # arrowhead
GAP_PX = 9.0              # from the arrow tail to the label
NORMAL = QColor("#5b6472")
HIGHLIGHT = QColor("#11418c")
FONT_PT = 8


class RadiusItem(QGraphicsItem):
    """An arrow from outside the curve to a point on it, labelled 'R<value>'."""

    def __init__(self, angle, radius):
        super().__init__()
        self.angle = angle        # model-space direction from the curve inwards
        self.radius = radius
        self.selected = False
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setZValue(6)

    @property
    def label(self):
        # the arrow already says which side the centre is on, so the number is
        # unsigned, as on a drawing
        return f"R{abs(self.radius):.4g}"

    def boundingRect(self):
        return QRectF(-130, -130, 260, 260)

    def paint(self, painter, option, widget=None):
        color = HIGHLIGHT if self.selected else NORMAL
        ux, uy = math.cos(self.angle), -math.sin(self.angle)   # screen axes
        tail = QPointF(ux * ARROW_PX, uy * ARROW_PX)
        head = QPointF(0.0, 0.0)

        pen = QPen(color)
        pen.setWidthF(1.3)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawLine(tail, head)

        # arrowhead sitting on the curve, opening back along the arrow
        px, py = -uy, ux
        wing = HEAD_PX * 0.42
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPolygon(QPolygonF([
            head,
            QPointF(ux * HEAD_PX + px * wing, uy * HEAD_PX + py * wing),
            QPointF(ux * HEAD_PX - px * wing, uy * HEAD_PX - py * wing),
        ]))

        font = QFont()
        font.setPointSize(FONT_PT)
        painter.setFont(font)
        metrics = QFontMetricsF(font)
        text = self.label
        w, h = metrics.horizontalAdvance(text), metrics.height()
        centre = QPointF(tail.x() + ux * GAP_PX, tail.y() + uy * GAP_PX)
        box = QRectF(centre.x() - w / 2 - 3, centre.y() - h / 2, w + 6, h)
        painter.setBrush(QBrush(QColor(255, 255, 255, 215)))
        painter.drawRoundedRect(box, 3, 3)
        painter.setPen(QPen(color))
        painter.drawText(box, Qt.AlignCenter, text)


def radius_items(model):
    """One (segment index, RadiusItem) per radius constraint in the profile."""
    out = []
    for i, seg in enumerate(model.segments):
        if i >= len(model.solved):
            break
        solved = model.solved[i]
        for con in seg.constraints:
            if con.quantity not in RADIUS_QUANTITIES:
                continue
            if con.quantity == "radius_start":
                at = 0.0
            elif con.quantity == "radius_end":
                at = solved.L
            else:
                at = 0.5 * solved.L            # an arc bends the same everywhere
            x, y, theta, kappa = evaluate(solved.start.x, solved.start.y,
                                          solved.start.theta, solved.k0,
                                          solved.k1, solved.L, at)
            k = float(kappa[0])
            radius = to_radius(k)
            if radius == 0.0:
                continue                       # straight here: no centre to point at
            item = RadiusItem(
                float(theta[0]) + (math.pi / 2 if k > 0 else -math.pi / 2), radius)
            item.setPos(float(x[0]), float(y[0]))
            out.append((i, item))
    return out
