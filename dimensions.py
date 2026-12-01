#!/usr/bin/env python3
"""
dimensions.py -- drawing-style annotation items for the editor canvas.

Each kind of constraint gets the mark a draughtsman would use for it: a radius
arrow, a length dimension offset from the curve, an angle arc at the vertex of
two tangents. Continuity is the odd one out -- it is not a measurement but a
RELATION between two segments meeting at a node -- so it gets a small "=" badge
at that node instead, the way a sketcher marks parallel or equal. Dressing
continuity up as a dimension invited reading it as a number that could be
typed, which it cannot.

Where a mark goes matters as much as what it is, because several of them share
the curve. Radius arrows and "=" badges go INSIDE the bend, length dimensions
OUTSIDE it, and an angle arc stands off beyond the node it measures, so the
three families keep out of each other even on an S-curve.

Radius: an arrow perpendicular to the curve, pointing the way the curve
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

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetricsF,
                           QPainterPath, QPainterPathStroker, QPen,
                           QPolygonF)
from PySide6.QtWidgets import QGraphicsItem

from constraints import (RADIUS_QUANTITIES, is_continuous, plan, to_radius)
from profile import evaluate

INSET_PX = 26.0           # how far INTO its own segment an end dimension sits
INSET_MAX = 0.30          # ... but never more than this fraction of a short one
ARROW_PX = 46.0           # length of the dimension arrow
HEAD_PX = 8.0             # arrowhead
GAP_PX = 9.0              # from the arrow tail to the label
LENGTH_PX = 32.0          # how far outside the curve a length dimension runs
PX_PER_SAMPLE = 8.0       # how finely a dimension line is sampled, on screen
MIN_SAMPLES, MAX_SAMPLES = 6, 48
LEVEL_STEP_PX = 22.0      # how much further out each stacked span sits
TICK_GAP_PX = 8.0         # the usual small gap between feature and witness line
TICK_OVER_PX = 4.0        # and reach this far past the dimension line
HANDLE_R = 5.0            # the grab handles at a dimension's two ends
HANDLE_INSET = 11.0       # ... set this far into the span, so the end handle of
                          # one span and the reference handle of the next do not
                          # land on the same point at a shared node
BADGE_PX = 16.0           # how far off the curve the continuity badge sits
BADGE_R = 8.0             # half its hit area
NORMAL = QColor("#5b6472")
HIGHLIGHT = QColor("#11418c")
FONT_PT = 8
BADGE_FONT_PT = 12


class AnnotationItem(QGraphicsItem):
    """Common base: knows which constraint it stands for, and whether it is
    something the user can type into."""

    category = "?"            # which "Show ..." switch governs it

    def __init__(self, segment, slot, editable):
        super().__init__()
        self.segment = segment
        self.slot = slot
        self.editable = editable
        self.selected = False
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(6)

    @property
    def color(self):
        return HIGHLIGHT if self.selected else NORMAL


class LengthItem(AnnotationItem):
    """An arc-length dimension: the curve itself, pushed outwards.

    A length is a span ALONG the curve, so a straight dimension line between the
    two nodes would be labelled with a number it does not have. This follows the
    shape instead, the way a drawing dimensions an arc length. It runs outside
    the bend, where radius arrows (which point inwards) are not.
    """

    category = "length"

    def __init__(self, points, ends, segment, slot, value):
        super().__init__(segment, slot, editable=value is not None)
        self.points = points      # the offset line, in item-local PIXELS
        self.ends = ends          # the two matching points on the curve
        self.value = value
        if self.editable:
            self.setCursor(Qt.IBeamCursor)

    @property
    def label(self):
        return f"L{abs(self.value):.4g}" if self.value is not None else "L"

    def _font(self):
        font = QFont()
        font.setPointSize(FONT_PT)
        font.setItalic(not self.editable)
        return font

    def label_rect(self):
        centre = self.points[len(self.points) // 2]
        metrics = QFontMetricsF(self._font())
        w, h = metrics.horizontalAdvance(self.label), metrics.height()
        return QRectF(centre.x() - w / 2 - 3, centre.y() - h / 2, w + 6, h)

    def _inset_point(self, from_end):
        """A point HANDLE_INSET pixels along the line from one of its ends,
        never past the middle."""
        pts = list(reversed(self.points)) if from_end else self.points
        limit = max(1, len(pts) // 2)
        walked, previous = 0.0, pts[0]
        for point in pts[1:limit + 1]:
            walked += math.hypot(point.x() - previous.x(), point.y() - previous.y())
            previous = point
            if walked >= HANDLE_INSET:
                break
        return previous

    def handle_rect(self):
        """The grab handle at the REFERENCE end -- drag it to measure from
        somewhere else."""
        p = self._inset_point(False)
        return QRectF(p.x() - HANDLE_R, p.y() - HANDLE_R, 2 * HANDLE_R, 2 * HANDLE_R)

    def end_handle_rect(self):
        """The grab handle at the far end -- drag it to change the length."""
        p = self._inset_point(True)
        return QRectF(p.x() - HANDLE_R, p.y() - HANDLE_R, 2 * HANDLE_R, 2 * HANDLE_R)

    def grab_at(self, local):
        """Which handle, if either, a point in item coordinates is on."""
        if self.handle_rect().contains(local):
            return "reference"
        if self.editable and self.end_handle_rect().contains(local):
            return "length"
        return None

    def hoverMoveEvent(self, event):
        if self.grab_at(event.pos()):
            self.setCursor(Qt.OpenHandCursor)
        elif self.editable:
            self.setCursor(Qt.IBeamCursor)
        else:
            self.unsetCursor()
        super().hoverMoveEvent(event)

    def boundingRect(self):
        xs = [p.x() for p in self.points + self.ends]
        ys = [p.y() for p in self.points + self.ends]
        return QRectF(min(xs), min(ys), max(xs) - min(xs),
                      max(ys) - min(ys)).united(self.label_rect()).adjusted(-8, -8, 8, 8)

    def shape(self):
        path = QPainterPath()
        # union, not odd-even: the label sits ON the dimension line, and the
        # default fill rule would turn that overlap into a hole
        path.setFillRule(Qt.WindingFill)
        path.addRoundedRect(self.label_rect().adjusted(-3, -3, 3, 3), 3, 3)
        line = QPainterPath(self.points[0])
        for point in self.points[1:]:
            line.lineTo(point)
        stroker = QPainterPathStroker()
        stroker.setWidth(10.0)
        path.addPath(stroker.createStroke(line))
        path.addEllipse(self.handle_rect().adjusted(-2, -2, 2, 2))
        path.addEllipse(self.end_handle_rect().adjusted(-2, -2, 2, 2))
        return path

    def _head(self, tip, towards, painter):
        dx, dy = tip.x() - towards.x(), tip.y() - towards.y()
        n = math.hypot(dx, dy) or 1.0
        ux, uy = dx / n, dy / n
        px, py = -uy, ux
        wing = HEAD_PX * 0.42
        painter.drawPolygon(QPolygonF([
            tip,
            QPointF(tip.x() - ux * HEAD_PX + px * wing, tip.y() - uy * HEAD_PX + py * wing),
            QPointF(tip.x() - ux * HEAD_PX - px * wing, tip.y() - uy * HEAD_PX - py * wing),
        ]))

    def paint(self, painter, option, widget=None):
        color = self.color
        pen = QPen(color)
        pen.setWidthF(1.1)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)

        # Witness ticks. They start a good way out rather than at the curve:
        # a continuity badge sits just outside the node, and an extension line
        # drawn from the curve would go straight through it.
        for curve, out in zip(self.ends, (self.points[0], self.points[-1])):
            dx, dy = out.x() - curve.x(), out.y() - curve.y()
            n = math.hypot(dx, dy) or 1.0
            ux, uy = dx / n, dy / n
            painter.drawLine(
                QPointF(curve.x() + ux * TICK_GAP_PX, curve.y() + uy * TICK_GAP_PX),
                QPointF(out.x() + ux * TICK_OVER_PX, out.y() + uy * TICK_OVER_PX))

        # The label interrupts the dimension line, the way a drawing breaks it
        # for the text -- rather than hiding the line behind a filled box.
        gap = self.label_rect().adjusted(-3, -2, 3, 2)
        covered = [n for n, point in enumerate(self.points) if gap.contains(point)]
        if covered:
            runs = (self.points[:min(covered)], self.points[max(covered) + 1:])
        else:
            runs = (self.points,)
        for run in runs:
            if len(run) < 2:
                continue
            line = QPainterPath(run[0])
            for point in run[1:]:
                line.lineTo(point)
            painter.drawPath(line)

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(color))
        self._head(self.points[0], self.points[1], painter)
        self._head(self.points[-1], self.points[-2], painter)

        painter.setFont(self._font())
        painter.setPen(QPen(color))
        painter.setBrush(Qt.NoBrush)
        painter.drawText(self.label_rect(), Qt.AlignCenter, self.label)


class ContinuityItem(AnnotationItem):
    """A node whose radius is taken from the previous segment, drawn as '='.

    It sits on the INSIDE of the bend, the way radius arrows do. Length
    dimensions run along the outside, so keeping the two curvature-ish marks
    together on the inside leaves the two families clear of each other.
    """

    category = "radius"       # it constrains a radius, just not to a number

    def __init__(self, angle, segment, slot):
        super().__init__(segment, slot, editable=False)
        self.angle = angle        # model-space direction towards the centre

    def badge_rect(self):
        ux, uy = math.cos(self.angle), -math.sin(self.angle)   # screen axes
        return QRectF(ux * BADGE_PX - BADGE_R, uy * BADGE_PX - BADGE_R,
                      2 * BADGE_R, 2 * BADGE_R)

    def boundingRect(self):
        return self.badge_rect().adjusted(-3, -3, 3, 3)

    def shape(self):
        path = QPainterPath()
        path.addEllipse(self.badge_rect().adjusted(-2, -2, 2, 2))
        return path

    def paint(self, painter, option, widget=None):
        font = QFont()
        font.setPointSize(BADGE_FONT_PT)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QPen(self.color))
        painter.setBrush(Qt.NoBrush)
        painter.drawText(self.badge_rect(), Qt.AlignCenter, "=")


class RadiusItem(AnnotationItem):
    """An arrow from outside the curve to a point on it, labelled 'R<value>'."""

    category = "radius"

    def __init__(self, angle, radius, segment, slot, value, editable):
        super().__init__(segment, slot, editable)
        self.angle = angle        # model-space direction from the curve inwards
        self.radius = radius      # what the geometry has here, for the label
        self.value = value        # what the constraint stores, for the edit box
        if editable:
            self.setCursor(Qt.IBeamCursor)

    @property
    def label(self):
        # the arrow already says which side the centre is on, so the number is
        # unsigned, as on a drawing
        return f"R{abs(self.radius):.4g}"

    # ---- geometry, shared by painting and hit testing ---------------------

    def _font(self):
        font = QFont()
        font.setPointSize(FONT_PT)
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
        # union, not odd-even: the label sits ON the dimension line, and the
        # default fill rule would turn that overlap into a hole
        path.setFillRule(Qt.WindingFill)
        path.addRoundedRect(box.adjusted(-3, -3, 3, 3), 3, 3)
        stroker = QPainterPathStroker()
        stroker.setWidth(12.0)
        line = QPainterPath(tail)
        line.lineTo(0.0, 0.0)
        path.addPath(stroker.createStroke(line))
        return path

    def paint(self, painter, option, widget=None):
        color = self.color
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
        painter.setPen(QPen(color))
        painter.setBrush(Qt.NoBrush)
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
        for slot, con in enumerate(seg.constraints):
            if con.quantity not in RADIUS_QUANTITIES:
                continue
            if con.quantity == "radius_start":
                node, inwards = 0.0, 1.0
            elif con.quantity == "radius_end":
                node, inwards = solved.L, -1.0
            else:
                node, inwards = 0.5 * solved.L, 0.0   # an arc bends the same throughout

            # what the annotation MEANS, taken at the constraint's own node
            kappa = evaluate(solved.start.x, solved.start.y, solved.start.theta,
                             solved.k0, solved.k1, solved.L, node)[3]
            radius = to_radius(float(kappa[0]))

            if is_continuous(con):
                # a relation at the node, not a measurement of this segment, so
                # it belongs where the two segments meet -- the start node --
                # and on the outside of the bend, clear of any radius arrow
                x, y, theta, _ = evaluate(solved.start.x, solved.start.y,
                                          solved.start.theta, solved.k0,
                                          solved.k1, solved.L, 0.0)
                # the same side a radius arrow would point: towards the centre
                inward = -math.pi / 2 if radius < 0.0 else math.pi / 2
                badge = ContinuityItem(float(theta[0]) + inward, i, slot)
                badge.setPos(float(x[0]), float(y[0]))
                out.append((i, badge))
                continue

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
            item = RadiusItem(float(theta[0]) + side, radius, i, slot, stored,
                              editable=stored is not None)
            item.setPos(float(x[0]), float(y[0]))
            out.append((i, item))
    return out


def _offset_side(model):
    """Which side of the curve ALL length dimensions run on.

    One side for the whole profile, not one per segment. Offsetting everything
    consistently to the same side gives a parallel curve that never crosses the
    original, and keeps a chain of dimensions on one side of the drawing -- with
    a side per segment, an S-shaped profile ends up with half its chain above
    the curve and half below, describing one continuous run from two directions.

    The side is the outside of how the profile bends overall, so the ordinary
    single-bend case still reads the way a drawing would do it.
    """
    turn = sum(0.5 * (s.k0 + s.k1) * s.L for s in model.solved)
    return -math.pi / 2 if turn > 0.0 else math.pi / 2


def _node_positions(model):
    """(x, y) of every node, and the arc length from the start to each."""
    points = [(model.start.x, model.start.y)]
    lengths = [0.0]
    for solved in model.solved:
        points.append((solved.end.x, solved.end.y))
        lengths.append(lengths[-1] + solved.L)
    return points, lengths


def _pack_levels(spans):
    """Give each span a level so overlapping ones do not sit on top of
    each other. Short spans are placed first and end up innermost, the way a
    drawing keeps chain dimensions close and overall ones further out."""
    levels = []          # the intervals already taken on each level
    order = sorted(range(len(spans)), key=lambda k: spans[k][1] - spans[k][0])
    assigned = [0] * len(spans)
    for k in order:
        lo, hi = spans[k]
        for level, taken in enumerate(levels):
            # spans that merely touch, as a chain of segment lengths does,
            # share a level; only real overlap pushes one outwards
            if all(hi <= a + 1e-9 or lo + 1e-9 >= b for a, b in taken):
                taken.append((lo, hi))
                assigned[k] = level
                break
        else:
            levels.append([(lo, hi)])
            assigned[k] = len(levels) - 1
    return assigned


def sample_between(model, s_from, s_to, px=1.0):
    """x, y, theta arrays along the profile between two ARC LENGTHS.

    Spans do not have to start on a node: while a dimension's reference end is
    being dragged it slides freely along the curve, so the span is cut wherever
    the cursor projects to. Kept as numpy arrays -- a dimension redrawn on every
    mouse move cannot afford per-point trigonometry in Python.
    """
    xs, ys, thetas, covered = [], [], [], 0.0
    for solved in model.solved:
        lo = max(s_from - covered, 0.0)
        hi = min(s_to - covered, solved.L)
        if hi > lo + 1e-12:
            # to the resolution it will be seen at, not a fixed count: a
            # segment 20 px long does not need the sampling of one 2000 px long
            n = int(round((hi - lo) / px / PX_PER_SAMPLE))
            n = max(MIN_SAMPLES, min(n, MAX_SAMPLES))
            ss = np.linspace(lo, hi, n)
            x, y, theta, _ = evaluate(solved.start.x, solved.start.y,
                                      solved.start.theta, solved.k0, solved.k1,
                                      solved.L, ss)
            cut = 1 if xs else 0                  # the shared node only once
            xs.append(x[cut:])
            ys.append(y[cut:])
            thetas.append(theta[cut:])
        covered += solved.L
    if not xs:
        return None, None, None
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(thetas))


def span_geometry(model, s_from, s_to, side, offset, px, anchor):
    """The offset line and its two curve ends, in item-local PIXELS."""
    x, y, theta = sample_between(model, s_from, s_to, px)
    if x is None or len(x) < 2:
        return None, None
    ax, ay = anchor
    lx = (x - ax) / px
    ly = -(y - ay) / px
    ox = lx + np.cos(theta + side) * offset
    oy = ly - np.sin(theta + side) * offset
    points = [QPointF(a, b) for a, b in zip(ox.tolist(), oy.tolist())]
    ends = [QPointF(lx[0], ly[0]), QPointF(lx[-1], ly[-1])]
    return points, ends


def length_items(model, px=1.0):
    """Arc-length dimensions, for any reference node.

    A length is a span along the curve from its reference node to the end of
    its segment; against PREV that is just the segment, against START it runs
    over everything so far. The dimension line follows the curve either way,
    offset outwards, and overlapping spans are stacked so a long one does not
    sit on top of the short ones underneath it.
    """
    try:
        plans = plan(model.start, model.segments)
    except Exception:
        return []
    side = _offset_side(model)
    points, cumulative = _node_positions(model)

    found = []
    for i, lowered in enumerate(plans):
        if i >= len(model.solved):
            break
        for slot, low in enumerate(lowered):
            if low.quantity != "length" or low.ref_node >= low.at_node:
                continue
            found.append((i, slot, low))
    levels = _pack_levels([(cumulative[low.ref_node], cumulative[low.at_node])
                           for _, _, low in found])

    out = []
    for k, (i, slot, low) in enumerate(found):
        first, last = low.ref_node, low.at_node
        run = model.solved[first:last]

        anchor = points[first]
        sharpest = max((max(abs(sv.k0), abs(sv.k1)) for sv in run), default=0.0)

        # Offsetting towards a centre of curvature cusps once it reaches it, so
        # the innermost line is held back from that. The clamp applies to the
        # base only: dragging the whole ladder in would stack every span on top
        # of the others, and unreadable labels are worse than a kinked line.
        base = LENGTH_PX
        if sharpest > 1e-12:
            base = min(base, 0.6 * (1.0 / sharpest) / px)
        offset = base + levels[k] * LEVEL_STEP_PX

        path, ends = span_geometry(model, cumulative[first], cumulative[last],
                                   side, offset, px, anchor)
        if path is None:
            continue

        constraint = model.segments[i].constraints[slot]
        stored = None if callable(constraint.value) else float(constraint.value)
        item = LengthItem(path, ends, i, slot, stored)
        item.setPos(*anchor)
        # kept so the span can be rebuilt while its reference end is dragged
        item.span = (cumulative[first], cumulative[last])
        item.side, item.offset, item.px, item.anchor = side, offset, px, anchor
        out.append((i, item))
    return out


def annotation_items(model, px=1.0):
    """Everything the canvas draws for the constraints of a profile."""
    return (radius_items(model, px) + length_items(model, px)
            + angle_items(model, px))


# =============================================================================
# Angles
# =============================================================================

ANGLE_R_MIN = 30.0        # never a smaller measuring arc than this
TAIL_PX = 15.0            # how far the drawn tangent runs on past the arc
HEAD_ANGLE_PX = 8.0
LABEL_GAP_PX = 13.0
MIN_TURN_DEG = 0.6        # below this the two tangents are parallel


def _node_theta(model, node):
    if node <= 0:
        return model.start.theta
    return model.solved[node - 1].end.theta


def _tangent_intersection(a, theta_a, b, theta_b):
    """Where the tangent line at a meets the tangent line at b, or None."""
    dax, day = math.cos(theta_a), math.sin(theta_a)
    dbx, dby = math.cos(theta_b), math.sin(theta_b)
    det = dbx * day - dax * dby
    if abs(det) < 1e-9:
        return None
    rx, ry = b[0] - a[0], b[1] - a[1]
    s = (dbx * ry - rx * dby) / det
    return (a[0] + s * dax, a[1] + s * day)


def _heading(theta):
    """A model heading as a unit vector in item-local PIXEL axes, y down."""
    return QPointF(math.cos(theta), -math.sin(theta))


def _along(point, direction, distance):
    return QPointF(point.x() + direction.x() * distance,
                   point.y() + direction.y() * distance)


class AngleItem(AnnotationItem):
    """The angle between the tangents at two nodes, marked at their vertex.

    Only one tangent is drawn: the one at the node being REFERRED to, running
    forwards the way the profile is travelled. The node being constrained
    needs none, because the arc ends on the node itself.

    The arc is centred where the two tangent lines cross. That centre is what
    makes the mark work: a circle about a point lying ON a line meets that
    line square, so one centred at the crossing is perpendicular to BOTH
    tangents with no further construction, and the angle it sweeps IS the
    constrained angle rather than a stand-in for it. It is the vertex-centred
    arc a drawing uses for an angle, with the vertex found by extending the
    tangents instead of being a corner of the geometry.

    Its radius is simply how far the constrained node lies from the vertex, so
    the arc passes through that node -- unless the referred-to node sits even
    further ahead of the vertex, which an inflection between the two can do.
    The radius has to clear THAT node then, or its tangent would run backwards
    to meet the arc, and a witness line carries the arc the rest of the way in.

    The arrow runs from the tangent round to the node, so it turns the way the
    angle does: anticlockwise for a positive one.
    """

    category = "angle"

    def __init__(self, meet, to_at, theta_ref, theta_at, segment, slot, value):
        super().__init__(segment, slot, editable=value is not None)
        self.meet = meet          # where the tangent lines cross, local PIXELS
        self.to_at = to_at        # the constrained node, local PIXELS
        self.theta_ref = theta_ref
        self.theta_at = theta_at
        self.value = value
        self.turn = math.degrees(theta_at - theta_ref)
        if self.editable:
            self.setCursor(Qt.IBeamCursor)

    @property
    def label(self):
        return f"{self.turn:.4g}°"

    def _parts(self):
        """(arc radius, how far the constrained node is from the vertex).

        Both are measured from the vertex along a tangent. The radius wants to
        be the second of them, so that the arc lands on the node; it is more
        only when the other node sits further ahead still and would otherwise
        be left behind the arc.
        """
        da, db = _heading(self.theta_ref), _heading(self.theta_at)
        lead = -self.meet.x() * da.x() - self.meet.y() * da.y()
        ahead = QPointF(self.to_at.x() - self.meet.x(),
                        self.to_at.y() - self.meet.y())
        reach = ahead.x() * db.x() + ahead.y() * db.y()
        return max(ANGLE_R_MIN, lead, reach), reach

    def _font(self):
        font = QFont()
        font.setPointSize(FONT_PT)
        font.setItalic(not self.editable)
        return font

    def label_rect(self):
        radius, _ = self._parts()
        bisector = _heading(0.5 * (self.theta_ref + self.theta_at))
        metrics = QFontMetricsF(self._font())
        w, h = metrics.horizontalAdvance(self.label), metrics.height()
        # clear the arc by the label's own half-extent along the bisector, so
        # the gap looks the same whichever way that happens to point
        half = abs(bisector.x()) * w / 2 + abs(bisector.y()) * h / 2
        point = _along(self.meet, bisector, radius + LABEL_GAP_PX + half)
        return QRectF(point.x() - w / 2, point.y() - h / 2, w, h)

    def _arc_box(self):
        radius, _ = self._parts()
        return QRectF(self.meet.x() - radius, self.meet.y() - radius,
                      2 * radius, 2 * radius)

    def _arc_path(self):
        """The arc, running the way the arrow does: tangent first, node last."""
        box = self._arc_box()
        path = QPainterPath()
        path.arcMoveTo(box, math.degrees(self.theta_ref))
        path.arcTo(box, math.degrees(self.theta_ref), self.turn)
        return path

    def boundingRect(self):
        tangent_end, arc_end = self._ends()
        box = QRectF(QPointF(0.0, 0.0), tangent_end).normalized()
        box = box.united(QRectF(self.to_at, arc_end).normalized())
        box = box.united(self._arc_path().boundingRect())
        return box.united(self.label_rect()).adjusted(-12, -12, 12, 12)

    def _ends(self):
        """Where the drawn tangent stops, and where the arc ends by the node."""
        radius, _ = self._parts()
        return (_along(self.meet, _heading(self.theta_ref), radius + TAIL_PX),
                _along(self.meet, _heading(self.theta_at), radius))

    def shape(self):
        path = QPainterPath()
        path.setFillRule(Qt.WindingFill)
        path.addRoundedRect(self.label_rect().adjusted(-3, -3, 3, 3), 3, 3)
        stroker = QPainterPathStroker()
        stroker.setWidth(10.0)
        path.addPath(stroker.createStroke(self._arc_path()))
        return path

    def paint(self, painter, option, widget=None):
        color = self.color
        radius, reach = self._parts()
        tangent_end, tip = self._ends()

        pen = QPen(color)
        pen.setWidthF(1.1)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        # the tangent leaves the node referred to going FORWARDS, the way the
        # profile is travelled, crosses the vertex and stops past the arc
        painter.drawLine(QPointF(0.0, 0.0), tangent_end)
        if radius - reach > 1.0:        # the arc could not reach the node
            painter.drawLine(self.to_at, tip)
        painter.drawArc(self._arc_box(),
                        int(round(math.degrees(self.theta_ref) * 16)),
                        int(round(self.turn * 16)))

        # the head lands on the node, pointing the way the arc is travelling
        # there -- square across the curve, since the arc meets it square
        side = 1.0 if self.turn >= 0 else -1.0
        run = _heading(self.theta_at + side * math.pi / 2)
        nx, ny = -run.y(), run.x()
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPolygon(QPolygonF([
            tip,
            QPointF(tip.x() - run.x() * HEAD_ANGLE_PX + nx * HEAD_ANGLE_PX * 0.42,
                    tip.y() - run.y() * HEAD_ANGLE_PX + ny * HEAD_ANGLE_PX * 0.42),
            QPointF(tip.x() - run.x() * HEAD_ANGLE_PX - nx * HEAD_ANGLE_PX * 0.42,
                    tip.y() - run.y() * HEAD_ANGLE_PX - ny * HEAD_ANGLE_PX * 0.42),
        ]))

        painter.setFont(self._font())
        painter.setPen(QPen(color))
        painter.setBrush(Qt.NoBrush)
        painter.drawText(self.label_rect(), Qt.AlignCenter, self.label)


def angle_items(model, px=1.0):
    """One vertex-centred arc per angle constraint."""
    try:
        plans = plan(model.start, model.segments)
    except Exception:
        return []
    positions, _ = _node_positions(model)
    out = []
    for i, lowered in enumerate(plans):
        if i >= len(model.solved):
            break
        for slot, low in enumerate(lowered):
            if low.quantity != "angle":
                continue
            a, b = positions[low.ref_node], positions[low.at_node]
            theta_ref = _node_theta(model, low.ref_node)
            theta_at = _node_theta(model, low.at_node)
            if abs(math.degrees(theta_at - theta_ref)) < MIN_TURN_DEG:
                continue
            meet = _tangent_intersection(a, theta_ref, b, theta_at)
            if meet is None:
                continue
            constraint = model.segments[i].constraints[slot]
            stored = None if callable(constraint.value) else float(constraint.value)
            item = AngleItem(
                QPointF((meet[0] - a[0]) / px, -(meet[1] - a[1]) / px),
                QPointF((b[0] - a[0]) / px, -(b[1] - a[1]) / px),
                theta_ref, theta_at, i, slot, stored)
            item.setPos(*a)
            out.append((i, item))
    return out
