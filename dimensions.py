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
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetricsF,
                           QPainterPath, QPainterPathStroker, QPen,
                           QPolygonF)
from PySide6.QtWidgets import QGraphicsItem

from constraints import RADIUS_QUANTITIES, is_continuous, to_radius
from profile import evaluate

INSET_PX = 26.0           # how far INTO its own segment an end dimension sits
INSET_MAX = 0.30          # ... but never more than this fraction of a short one
ARROW_PX = 46.0           # length of the dimension arrow
HEAD_PX = 8.0             # arrowhead
GAP_PX = 9.0              # from the arrow tail to the label
NORMAL = QColor("#5b6472")
DERIVED = QColor("#949cab")      # continuous: not a number you can type
HIGHLIGHT = QColor("#11418c")
FONT_PT = 8


class RadiusItem(QGraphicsItem):
    """An arrow from outside the curve to a point on it, labelled 'R<value>'."""

    def __init__(self, angle, radius, segment, slot, value, editable):
        super().__init__()
        self.angle = angle        # model-space direction from the curve inwards
        self.radius = radius      # what the geometry has here, for the label
        self.segment = segment    # which segment and slot this edits
        self.slot = slot
        self.value = value        # what the constraint stores, for the edit box
        self.editable = editable
        self.selected = False
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setAcceptHoverEvents(True)
        if editable:
            self.setCursor(Qt.IBeamCursor)
        self.setZValue(6)

    @property
    def label(self):
        # the arrow already says which side the centre is on, so the number is
        # unsigned, as on a drawing
        return f"R{abs(self.radius):.4g}"

    # ---- geometry, shared by painting and hit testing ---------------------

    def _font(self):
        font = QFont()
        font.setPointSize(FONT_PT)
        # a continuous radius is taken from the previous segment, not typed:
        # show it as derived so it is not mistaken for an editable value
        font.setItalic(not self.editable)
        return font

    def geometry(self):
        """(unit vector, arrow tail, label box) in item-local PIXELS."""
        ux, uy = math.cos(self.angle), -math.sin(self.angle)   # screen axes
        tail = QPointF(ux * ARROW_PX, uy * ARROW_PX)
        metrics = QFontMetricsF(self._font())
        text = self.label
        w, h = metrics.horizontalAdvance(text), metrics.height()
        centre = QPointF(tail.x() + ux * GAP_PX, tail.y() + uy * GAP_PX)
        return (ux, uy), tail, QRectF(centre.x() - w / 2 - 3, centre.y() - h / 2,
                                      w + 6, h)

    def label_rect(self):
        return self.geometry()[2]

    def boundingRect(self):
        _, tail, box = self.geometry()
        line = QRectF(tail, QPointF(0.0, 0.0)).normalized()
        return box.united(line).adjusted(-6, -6, 6, 6)

    def shape(self):
        """Only the label and the arrow are clickable, not the bounding box."""
        _, tail, box = self.geometry()
        path = QPainterPath()
        path.addRoundedRect(box.adjusted(-3, -3, 3, 3), 3, 3)
        stroker = QPainterPathStroker()
        stroker.setWidth(12.0)
        line = QPainterPath(tail)
        line.lineTo(0.0, 0.0)
        path.addPath(stroker.createStroke(line))
        return path

    def paint(self, painter, option, widget=None):
        if self.selected:
            color = HIGHLIGHT
        else:
            color = NORMAL if self.editable else DERIVED
        (ux, uy), tail, box = self.geometry()
        head = QPointF(0.0, 0.0)

        pen = QPen(color)
        pen.setWidthF(1.3)
        if not self.editable:
            pen.setStyle(Qt.DashLine)       # derived, like a reference line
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

        painter.setFont(self._font())
        painter.setBrush(QBrush(QColor(255, 255, 255, 215)))
        painter.drawRoundedRect(box, 3, 3)
        painter.setPen(QPen(color))
        painter.drawText(box, Qt.AlignCenter, self.label)


def radius_items(model, px=1.0):
    """One (segment index, RadiusItem) per radius constraint in the profile.

    An end dimension is drawn a little way INTO its own segment rather than on
    the node itself. Two reasons: the radius_end of one segment and the
    radius_start of the next share a node and would otherwise be drawn on top of
    each other, and the offset shows at a glance which segment a dimension
    belongs to -- a spiral's pair leans inwards from both of its ends.

    The inset only moves where the glyph sits. Its value and the side it points
    to are taken at the constraint's own node, so the label still says what the
    constraint is about. `px` is model units per pixel, so the separation stays
    constant on screen at any zoom; on a short segment it is capped so the
    dimension cannot wander past the middle.
    """
    out = []
    for i, seg in enumerate(model.segments):
        if i >= len(model.solved):
            break
        solved = model.solved[i]
        for con in seg.constraints:
            if con.quantity not in RADIUS_QUANTITIES:
                continue
            if con.quantity == "radius_start":
                node, inwards = 0.0, 1.0
            elif con.quantity == "radius_end":
                node, inwards = solved.L, -1.0
            else:
                node, inwards = 0.5 * solved.L, 0.0   # an arc bends the same throughout

            # what the dimension MEANS, taken at the constraint's own node
            kappa = evaluate(solved.start.x, solved.start.y, solved.start.theta,
                             solved.k0, solved.k1, solved.L, node)[3]
            radius = to_radius(float(kappa[0]))

            # where it SITS, and the tangent to stand perpendicular to
            inset = min(INSET_PX * px, INSET_MAX * solved.L)
            x, y, theta, _ = evaluate(solved.start.x, solved.start.y,
                                      solved.start.theta, solved.k0, solved.k1,
                                      solved.L, node + inwards * inset)
            # Straight means there is no centre to point at, so there is no side
            # to prefer: take the left of travel and stay with it. The arrow is
            # still drawn, because it is the handle for editing the value.
            side = -math.pi / 2 if radius < 0.0 else math.pi / 2
            stored = None if callable(con.value) else float(con.value)
            item = RadiusItem(float(theta[0]) + side, radius, i,
                              seg.constraints.index(con), stored,
                              editable=not is_continuous(con) and stored is not None)
            item.setPos(float(x[0]), float(y[0]))
            out.append((i, item))
    return out
