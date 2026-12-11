#!/usr/bin/env python3
"""
dimensions.py -- drawing-style annotation items for the editor canvas.

Each kind of constraint gets the mark a draughtsman would use for it: a radius
arrow, a length dimension offset from the curve, an angle arc at the vertex of
two tangents, a cartesian offset on a baseline beside the part. Continuity is
the odd one out -- it is not a measurement but a
RELATION between two segments meeting at a node -- so it gets a small "=" badge
at that node instead, the way a sketcher marks parallel or equal. Dressing
continuity up as a dimension invited reading it as a number that could be
typed, which it cannot.

Where a mark goes matters as much as what it is, because several of them share
the curve. Radius arrows and "=" badges go INSIDE the bend, length dimensions
OUTSIDE it, an angle arc stands off beyond the node it measures, and the
cartesian ones leave the curve altogether for baselines under and beside the
whole profile. So the families keep out of each other even on an S-curve.

Radius: an arrow perpendicular to the curve, pointing the way the curve
bends, labelled with the radius -- how a technical drawing dimensions an arc.
Where it sits follows what the constraint is about: an arc has one radius all
the way along, so it is dimensioned at the middle; a spiral's radius_start and
radius_end belong to its two ends and are drawn there.

The label is the radius the geometry actually HAS at that point, not the number
in the constraint. Those differ whenever a constraint is relative: the usual G2
slot reads radius_start = 0 at its own start node, and 0 there means "same as arriving", not
"straight". A drawing should state the geometry.

Items are positioned in model coordinates but painted in PIXELS: they carry
ItemIgnoresTransformations, so an arrow keeps its size at any zoom and the text
is not mirrored by the view's flipped y axis. Inside paint() the local axes are
therefore screen axes, y pointing down -- which is why the normal is built with
a minus on the sine.
"""

import math

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetricsF, QPainter,
                           QPainterPath, QPainterPathStroker, QPen, QPixmap,
                           QPolygonF, QTransform)
from PySide6.QtWidgets import QGraphicsEffect, QGraphicsItem

from constraints import (CONTINUABLE, RADIUS_QUANTITIES, as_text,
                         is_continuous, plan, to_radius)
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
LINE_GRAB_PX = 7.0        # how wide a draggable line is to grab, in pixels
HANDLE_STOP_PX = 16.0     # ... and how far short of the curve a radius arrow stops
BADGE_PX = 16.0           # how far off the curve the continuity badge sits
BADGE_R = 8.0             # half its hit area
NORMAL = QColor("#5b6472")           # an ordinary mark
HIGHLIGHT = QColor("#11418c")        # belongs to the selected segment
# Pale, not the ink's own navy: the halo sits under lines and labels that
# are themselves dark blue, and a surround of the same hue thickens them
# into a smear instead of setting them off. Light enough to read as paper
# catching the light, dark enough to find.
GLOW = QColor(140, 190, 245, 22)     # the halo around the mark that is picked
GLOW_PX = 5.0                        # how far it reaches, in pixels
GLOW_RINGS = 3                       # how many rings of stamps fill that out
GLOW_STEPS = 16                      # and how many stamps go round each ring


def _ring_offsets():
    """Where to stamp the tinted copies: a filled disc, not an outline."""
    out = []
    for ring in range(1, GLOW_RINGS + 1):
        r = GLOW_PX * ring / GLOW_RINGS
        for step in range(GLOW_STEPS):
            a = 2.0 * math.pi * step / GLOW_STEPS
            out.append((r * math.cos(a), r * math.sin(a)))
    return out


GLOW_AT = _ring_offsets()


class Halo(QGraphicsEffect):
    """A soft surround for the mark that is picked.

    Qt's own drop shadow blurs the source's alpha, and these lines are a
    hair over a pixel wide: spread over any useful distance there is almost
    nothing left of them. Measured, that came out at a median of 12 of 255
    against the old wash's flat 30 -- which is why it looked like nothing
    had happened. So this does not blur the mark, it STAMPS it: a tinted
    copy of whatever the mark painted, laid down at a ring of offsets
    around the original. Thin lines keep their weight that way, and the
    wash ends up hugging every line the mark draws rather than the few the
    mouse can grab.
    """

    def boundingRectFor(self, rect):
        return rect.adjusted(-GLOW_PX, -GLOW_PX, GLOW_PX, GLOW_PX)

    def draw(self, painter):
        offset = QPoint()        # PySide6 fills this in for us
        source = self.sourcePixmap(Qt.DeviceCoordinates, offset)
        if source.isNull():
            return
        tinted = QPixmap(source.size())
        tinted.setDevicePixelRatio(source.devicePixelRatio())
        tinted.fill(Qt.transparent)
        into = QPainter(tinted)
        into.drawPixmap(0, 0, source)
        # keep the mark's own silhouette, throw its colours away
        into.setCompositionMode(QPainter.CompositionMode_SourceIn)
        into.fillRect(tinted.rect(), GLOW)
        into.end()
        painter.save()
        painter.setWorldTransform(QTransform())      # the pixmap is in device
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        for dx, dy in GLOW_AT:
            painter.drawPixmap(QPointF(offset.x() + dx, offset.y() + dy),
                               tinted)
        painter.drawPixmap(offset, source)           # the mark itself, on top
        painter.restore()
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
        self.selected = False     # belongs to the selected segment
        self._picked = False      # IS the selection, and what Delete takes
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(6)

    @property
    def color(self):
        return HIGHLIGHT if self.selected else NORMAL

    @property
    def picked(self):
        return self._picked

    @picked.setter
    def picked(self, value):
        """Being the selection shows as a halo around the whole mark.

        It used to be a wash laid over shape(), and shape() is the outline
        the mouse can hit -- so it fell on the label and the dimension line
        and left the witness lines, the ticks and the leader out of it,
        reading as "these parts are the selection" rather than "this mark
        is". A glow is the fix rather than a different line colour because
        these lines are a hair over a pixel wide: too little of them for a
        hue to carry, where a halo around them has room to be seen.

        Qt blurs what the item actually painted, so every line is wrapped
        without any mark having to describe its own outline -- which is the
        same reason the wash reached for shape() in the first place, and
        the reason it got the wrong one.
        """
        value = bool(value)
        if value == self._picked:
            return
        self._picked = value
        if value:
            self.setGraphicsEffect(Halo())
        else:
            self.setGraphicsEffect(None)
        self.update()

    def grab_at(self, local):
        """Which part of the mark a point in item coordinates can drag.

        None for a mark with nothing to grab, which is most of them. The view
        asks every annotation under the cursor, so a mark that grows a handle
        later needs no change there.
        """
        return None

    def grab_reach(self):
        """How long this mark's grab target is, in pixels.

        Two marks that measure from the same node draw their helper lines
        from the same place in the same direction, so near that node they
        overlap and a point can belong to both. The shorter one wins: it is
        the more specific target, since the longer one has plenty of length
        further out where nothing else is.
        """
        return math.inf

    @property
    def noun(self):
        """What the mark measures, for a sentence about it."""
        return self.category

    def drop_targets(self, model, px=1.0):
        """Nodes this mark could be measured from instead. Empty unless its
        reference can be dragged from one node to another."""
        return []

    def retarget_to(self, model, node, px=1.0):
        """Re-form the mark against another reference node, in place.

        Changing a reference does not move the profile -- the value is
        re-measured to the same geometry -- so a drag previews itself without
        the solver being asked anything. False if it has no shape there.
        """
        return False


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
        # no prefix: a length is drawn along the curve and a radius points
        # at it, so the shape of the mark already says which is which
        return as_text(abs(self.value)) if self.value is not None else "f(...)"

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

    def _witness(self, which):
        """One witness tick, from the curve out to the dimension line.

        which is 0 for the reference end, 1 for the far one. They start a good
        way out rather than at the curve: a continuity badge sits just outside
        the node, and a tick drawn from the curve would go straight through it.
        """
        curve = self.ends[which]
        out = self.points[0 if which == 0 else -1]
        dx, dy = out.x() - curve.x(), out.y() - curve.y()
        reach = math.hypot(dx, dy) or 1.0
        ux, uy = dx / reach, dy / reach
        return (QPointF(curve.x() + ux * TICK_GAP_PX, curve.y() + uy * TICK_GAP_PX),
                QPointF(out.x() + ux * TICK_OVER_PX, out.y() + uy * TICK_OVER_PX))

    def reference_path(self):
        """The witness tick at the reference end -- what you grab to measure
        from somewhere else."""
        a, b = self._witness(0)
        path = QPainterPath(a)
        path.lineTo(b)
        return path

    def grab_at(self, local):
        """That tick is the reference: it is drawn from the node being
        measured FROM, so dragging it to another node says what it looks like
        it says -- the same grab as an angle's tangent and a cartesian
        dimension's witness line. The tick at the far end belongs to the end
        of the segment, which is not something a reference drag may move.

        There is no handle on the dimension line itself any more. Changing the
        NUMBER is done on the curve now, by dragging the node or the segment.
        """
        stroker = QPainterPathStroker()
        stroker.setWidth(2 * LINE_GRAB_PX)
        if stroker.createStroke(self.reference_path()).contains(local):
            return "reference"
        return None

    def grab_reach(self):
        return _path_length(self.reference_path())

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
        # 12, not 8: a tick runs TICK_OVER_PX past the dimension line and the
        # hit outline puts half its width around that again, and Qt never
        # asks shape() about a point outside this box
        return QRectF(min(xs), min(ys), max(xs) - min(xs),
                      max(ys) - min(ys)).united(
                          self.label_rect()).adjusted(-12, -12, 12, 12)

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
        # BOTH ticks, not just the reference one. Only that one can be
        # dragged, but clicking is not dragging: a line that is drawn is a
        # line the user will aim at, and one that quietly refuses the click
        # just reads as the mark being hard to hit.
        for which in (0, 1):
            tick = QPainterPath(self._witness(which)[0])
            tick.lineTo(self._witness(which)[1])
            path.addPath(stroker.createStroke(tick))
        return path

    def paint(self, painter, option, widget=None):
        color = self.color
        pen = QPen(color)
        pen.setWidthF(1.1)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)

        for which in (0, 1):
            painter.drawLine(*self._witness(which))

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
        _arrow_head(painter, self.points[0], self.points[1])
        _arrow_head(painter, self.points[-1], self.points[-2])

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

    def grab_at(self, local):
        """The whole badge drags.

        It sits ON the node it joins, so pulling it off that node is the
        gesture that says "stop taking the radius from there" -- the same
        reading as dragging a reference, run the other way.
        """
        return "mode" if self.shape().contains(local) else None

    def grab_reach(self):
        return 2 * BADGE_R        # a badge, so it beats any line it sits on

    @property
    def noun(self):
        return "continuity"

    def hoverMoveEvent(self, event):
        self.setCursor(Qt.OpenHandCursor if self.grab_at(event.pos())
                       else Qt.ArrowCursor)
        super().hoverMoveEvent(event)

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

    def __init__(self, angle, radius, segment, slot, value, editable,
                 continuable=False):
        super().__init__(segment, slot, editable)
        self.angle = angle        # model-space direction from the curve inwards
        self.radius = radius      # what the geometry has here, for the label
        self.value = value        # what the constraint stores, for the edit box
        # whether this slot COULD be continuous: a radius at the far end of a
        # segment never can, because the join there is the next segment's to
        # ask for
        self.continuable = continuable
        if editable:
            self.setCursor(Qt.IBeamCursor)

    def arrow_path(self):
        """The part of the dimension line the mouse can take hold of.

        Not the whole arrow: its head sits ON the curve, and the curve there
        is the handle for reshaping the segment. The grab stops short of the
        head so that gesture keeps its own ground, which still leaves most of
        a 46-pixel arrow to grab.
        """
        (ux, uy), tail, _ = self.geometry()
        path = QPainterPath(tail)
        path.lineTo(ux * HANDLE_STOP_PX, uy * HANDLE_STOP_PX)
        return path

    def grab_at(self, local):
        """The arrow drags, the label does not.

        Dragging the arrow onto the node the segment begins at hands the
        radius over to whatever arrives there. The label stays a text target,
        because double-clicking it is how a number gets typed -- the same
        split as a length dimension, where the witness tick drags and the
        number is edited.
        """
        if not self.continuable:
            return None
        stroker = QPainterPathStroker()
        stroker.setWidth(2 * LINE_GRAB_PX)
        if stroker.createStroke(self.arrow_path()).contains(local):
            return "mode"
        return None

    def grab_reach(self):
        return ARROW_PX

    @property
    def label(self):
        # the arrow already says which side the centre is on, so the number is
        # unsigned, as on a drawing
        return f"R{as_text(abs(self.radius))}"

    @property
    def noun(self):
        return "radius"

    def hoverMoveEvent(self, event):
        if self.grab_at(event.pos()):
            self.setCursor(Qt.OpenHandCursor)
        elif self.editable:
            self.setCursor(Qt.IBeamCursor)
        else:
            self.unsetCursor()
        super().hoverMoveEvent(event)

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

            if is_continuous(con, i):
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
                              editable=stored is not None,
                              continuable=con.quantity in CONTINUABLE)
            item.setPos(float(x[0]), float(y[0]))
            out.append((i, item))
    return out


def offset_side(model):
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
    its segment; from its own start node that is just the segment, from node 0 it runs
    over everything so far. The dimension line follows the curve either way,
    offset outwards, and overlapping spans are stacked so a long one does not
    sit on top of the short ones underneath it.
    """
    try:
        plans = plan(model.start, model.segments)
    except Exception:
        return []
    side = offset_side(model)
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
    lengths = length_items(model, px)
    return (radius_items(model, px) + lengths + angle_items(model, px)
            + position_items(model, px, clear_of=lengths))


# =============================================================================
# Angles
# =============================================================================

# A mark is furniture, not geometry, so its size is its own: these bound it
# at both ends and nothing about the profile can push it past them.
ANGLE_R_MIN = 30.0        # never a smaller measuring arc than this
ANGLE_R_MAX = 80.0        # ... and never a larger one
REF_STUB_PX = 34.0        # the bit of real tangent drawn at the node referred to
TAIL_PX = 15.0            # how far each ray runs on past the arc
ARC_STUB_PX = 13.0        # the bit of arc the outside heads stand on
SQUARE_PX = 7.0           # the little right-angle mark at the leader's bends
LABEL_GAP_PX = 13.0


def _node_theta(model, node):
    if node <= 0:
        return model.start.theta
    return model.solved[node - 1].end.theta


def _heading(theta):
    """A model heading as a unit vector in item-local PIXEL axes, y down."""
    return QPointF(math.cos(theta), -math.sin(theta))


def _along(point, direction, distance):
    return QPointF(point.x() + direction.x() * distance,
                   point.y() + direction.y() * distance)


def angle_geometry(model, ref_node, at_node, px=1.0):
    """What an angle mark between two nodes looks like.

    Returns (anchor, to_at, theta_ref, theta_at) -- the anchor in MODEL units,
    the constrained node in item-local PIXELS relative to it.

    Never None. Every pair of nodes has one of these now, the parallel ones
    included: there is no vertex to find, so there is nothing left to fail.
    """
    positions, _ = _node_positions(model)
    a, b = positions[ref_node], positions[at_node]
    theta_ref, theta_at = _node_theta(model, ref_node), _node_theta(model, at_node)
    return (a,
            QPointF((b[0] - a[0]) / px, -(b[1] - a[1]) / px),
            theta_ref, theta_at)


class AngleItem(AnnotationItem):
    """The angle between the tangents at two nodes, marked at the constrained one.

    The arc is centred ON that node and swept between two rays out of it: the
    direction the profile leaves the node REFERRED to, carried over unchanged,
    and the direction it leaves this one. Carrying a direction across the page
    does not change it, so the angle the arc sweeps IS the constrained angle,
    exactly -- corresponding angles, not a stand-in for them.

    This is deliberately not the vertex-centred arc a drawing uses between two
    straight edges. These tangents belong to a smooth curve, and where they
    cross is an artefact of extending them: that crossing runs off towards
    infinity as the turn approaches half a turn from either side, taking the
    mark with it -- 57 times the size of the whole drawing at 179 degrees --
    and at exactly half a turn there is no crossing at all and nothing could
    be drawn. Centring on the node instead gives the mark a size of its own,
    between ANGLE_R_MIN and ANGLE_R_MAX, so that no angle anywhere in the
    range can make it large or make it vanish.

    The radius reaches for the node referred to while that is near enough to
    be worth pointing at, and clamps when it is not. A stub of the real
    tangent stays at that node, parallel to the ray the arc starts from and so
    readable as the same direction; a dashed leader joins the two when they
    are too far apart for that to be obvious. Both are what you take hold of
    to measure the angle from somewhere else.

    That leader is cranked into a Z rather than run straight. A straight one
    crosses the drawing at an angle of its own, which means nothing -- it is
    only where the two nodes happen to lie -- and on a mark whose whole
    subject is an angle, a line at a meaningless one is worse than no line.
    Cranked, every part of it is either the reference direction or square to
    it, so there is no third direction in the mark to be read. The two runs
    along that direction are drawn solid, the way an extension line is: they
    carry a direction that means something. Only the step between them is
    dashed, because it carries none -- it is the gap, not a measurement -- and
    a square at each bend says the two are at right angles on purpose.

    Both rays are drawn, as a drawing draws the two extension lines an angle
    is measured between. The second one runs along the profile where it leaves
    the node and then parts from it, which is the tangent being measured and
    is worth seeing; without it the arc would end against nothing.

    The arrow runs from the datum ray round to the tangent, so it turns the
    way the angle does: anticlockwise for a positive one. A narrow angle has
    no room on the arc for a head at all -- at 80 px the gap at 2 degrees is
    under 3 px -- so there the arc runs on past both rays and two heads stand
    outside pointing in at what they enclose, which is what a drawing does
    with a gap too narrow to dimension from the inside. The sign is in the
    label either way. The test is the length of the ARC, not the angle, so a
    turn of nearly a whole circle -- rays close together, but a long way round
    between them -- keeps its single head.
    """

    category = "angle"

    def __init__(self, to_at, theta_ref, theta_at, segment, slot, value):
        super().__init__(segment, slot, editable=value is not None)
        self.to_at = to_at        # the constrained node, local PIXELS
        self.theta_ref = theta_ref
        self.theta_at = theta_at
        self.value = value
        self.turn = math.degrees(theta_at - theta_ref)
        self.ref_node = None      # filled in by the builder, for dragging
        if self.editable:
            self.setCursor(Qt.IBeamCursor)

    @property
    def label(self):
        return f"{as_text(self.turn)}°"

    def _apart(self):
        """How far the two nodes are from each other, in pixels."""
        return math.hypot(self.to_at.x(), self.to_at.y())

    def radius(self):
        """How big the arc is.

        It reaches for the node referred to, so that where the two are close
        the arc itself does the pointing -- but only within the range a mark
        is allowed to be, which is what keeps it off the rest of the drawing.
        """
        return min(ANGLE_R_MAX, max(ANGLE_R_MIN, self._apart()))

    def _leads(self):
        """Whether the arc fell short of the node referred to, so that the two
        rays need joining up to be read as the same direction."""
        return self._apart() > ANGLE_R_MAX

    def _crowded(self):
        """Whether the arc is too short to carry a head between the rays.

        Measured along the ARC and not on the angle, which is what makes a
        turn of nearly a whole circle come out right: its rays are close
        together, but the way round between them is long and has all the room
        a head needs.
        """
        return self.radius() * abs(math.radians(self.turn)) < 2 * HEAD_PX + 6.0

    def _arc_span(self):
        """(start, sweep) for the arc, in degrees, Qt's way round.

        Crowded, it runs on past both rays by the stub the outside heads
        stand on; otherwise it is exactly the angle.
        """
        start, sweep = math.degrees(self.theta_ref), self.turn
        if self._crowded():
            over = math.degrees(ARC_STUB_PX / self.radius())
            over = over if sweep >= 0 else -over
            start, sweep = start - over, sweep + 2 * over
        return start, sweep

    def _leader_legs(self):
        """The leader taken apart: the reference direction, the direction
        square to it, and how far along each the constrained node lies."""
        d = _heading(self.theta_ref)
        across = QPointF(-d.y(), d.x())
        v = self.to_at
        return (d, across,
                v.x() * d.x() + v.y() * d.y(),
                v.x() * across.x() + v.y() * across.y())

    def _leader_points(self):
        """The leader's four points: node referred to, bend, bend, this node."""
        d, across, along, side = self._leader_legs()
        first = _along(QPointF(0.0, 0.0), d, along / 2.0)
        return (QPointF(0.0, 0.0), first, _along(first, across, side),
                self.to_at)

    def _leader_squares(self):
        """A little square at each bend, drawn inside the turn.

        Nothing where the Z has flattened and there is no bend, and nothing
        where a leg is too short to hold the mark without swallowing it: a
        square as long as the line it sits on reads as a blot.
        """
        d, across, along, side = self._leader_legs()
        if abs(along) < 1e-9 or abs(side) < 1e-9:
            return []
        reach = min(SQUARE_PX, abs(along) / 4.0, abs(side) / 3.0)
        if reach < 2.0:
            return []
        _, first, second, _ = self._leader_points()
        back = _along(QPointF(0.0, 0.0), d, -math.copysign(1.0, along))
        out = _along(QPointF(0.0, 0.0), across, math.copysign(1.0, side))
        flip = QPointF(-out.x(), -out.y()), QPointF(-back.x(), -back.y())
        return [_square(corner, u, v, reach)
                for corner, (u, v) in ((first, (back, out)),
                                       (second, flip))]

    def _leader_path(self):
        """The dashed run from the node referred to over to this segment's
        own node: along the datum, square across, along the datum again.

        The step is put halfway, so the two runs along the datum are the same
        length whichever way round the nodes lie, and the crank lands in the
        open ground between the nodes where it can be seen. Where the nodes
        happen to line up the Z flattens to one of its own legs, which is
        right: there is nothing across to show.
        """
        start, first, second, end = self._leader_points()
        path = QPainterPath(start)
        path.lineTo(first)
        path.lineTo(second)
        path.lineTo(end)
        return path

    def _on_arc(self, degrees):
        """The point at that angle on the arc, in local pixels."""
        return _along(self.to_at, _heading(math.radians(degrees)),
                      self.radius())

    def _font(self):
        font = QFont()
        font.setPointSize(FONT_PT)
        font.setItalic(not self.editable)
        return font

    def label_rect(self):
        radius = self.radius()
        bisector = _heading(0.5 * (self.theta_ref + self.theta_at))
        metrics = QFontMetricsF(self._font())
        w, h = metrics.horizontalAdvance(self.label), metrics.height()
        # clear the arc by the label's own half-extent along the bisector, so
        # the gap looks the same whichever way that happens to point
        half = abs(bisector.x()) * w / 2 + abs(bisector.y()) * h / 2
        point = _along(self.to_at, bisector, radius + LABEL_GAP_PX + half)
        if self._crowded():
            # the bisector runs between two rays a hair apart, so out along it
            # is straight through both of them. Stand the text off to the side
            # instead, clear of the head standing there -- which is what a
            # drawing does when the gap is too narrow to letter inside
            away = QPointF(-bisector.y(), bisector.x())
            point = _along(point, away,
                           ARC_STUB_PX + HEAD_PX
                           + abs(away.x()) * w / 2 + abs(away.y()) * h / 2)
        return QRectF(point.x() - w / 2, point.y() - h / 2, w, h)

    noun = "angle"

    def drop_targets(self, model, px=1.0):
        """Every earlier node. One whose tangent is parallel to the constrained
        one used to be refused, because a vertex-centred arc had no vertex to
        sit on; this mark has one wherever it is dropped."""
        return list(range(self.segment + 1))

    def retarget_to(self, model, node, px=1.0):
        shape = angle_geometry(model, node, self.segment + 1, px)
        if shape is None:
            return False
        anchor, to_at, theta_ref, theta_at = shape
        self.prepareGeometryChange()
        self.to_at = to_at
        self.theta_ref, self.theta_at = theta_ref, theta_at
        self.turn = math.degrees(theta_at - theta_ref)
        self.setPos(*anchor)      # the mark hangs off the node it measures from
        self.update()
        return True

    def tangent_path(self):
        """What belongs to the node referred to, and so what you grab to
        re-reference: the stub of its tangent, the leader's run straight on
        out of it, and the step across. All of it starts on that node, which
        is where the gesture begins.

        Not the leader's last run. That one arrives at the constrained node
        along the datum -- the same line the datum ray there is drawn on --
        so taking hold of it would feel like taking hold of THAT node's
        tangent, and this gesture moves the other end. The drag stops at the
        step across, which is as far as the reference end reaches.
        """
        path = QPainterPath(QPointF(0.0, 0.0))
        path.lineTo(self._ends()[0])
        if self._leads():
            there, bend, turn, _ = self._leader_points()
            path.moveTo(there)
            path.lineTo(bend)
            path.lineTo(turn)
        return path

    def grab_at(self, local):
        """The tangent belongs to the reference node, so dragging it is how
        the reference is changed: take hold of the line and put it on another
        node. It is a long thin target, but it is the one part of the mark
        that IS the reference, and a short handle on a line this long would be
        a worse thing to hunt for."""
        stroker = QPainterPathStroker()
        stroker.setWidth(2 * LINE_GRAB_PX)
        if stroker.createStroke(self.tangent_path()).contains(local):
            return "reference"
        return None

    def grab_reach(self):
        """Everything grabbable, not just the first subpath: a mark whose
        leader crosses the drawing should still give way to a shorter one.
        The run into the constrained node is left out, the same as it is left
        out of the grab itself."""
        if not self._leads():
            return REF_STUB_PX
        _, _, along, side = self._leader_legs()
        return REF_STUB_PX + abs(along) / 2.0 + abs(side)

    def hoverMoveEvent(self, event):
        if self.grab_at(event.pos()):
            self.setCursor(Qt.OpenHandCursor)
        elif self.editable:
            self.setCursor(Qt.IBeamCursor)
        else:
            self.unsetCursor()
        super().hoverMoveEvent(event)

    def _arc_box(self):
        radius = self.radius()
        return QRectF(self.to_at.x() - radius, self.to_at.y() - radius,
                      2 * radius, 2 * radius)

    def _arc_path(self):
        """The arc, running the way the arrow does: datum first, tangent last."""
        box = self._arc_box()
        start, sweep = self._arc_span()
        path = QPainterPath()
        path.arcMoveTo(box, start)
        path.arcTo(box, start, sweep)
        return path

    def boundingRect(self):
        stub_end, datum_end, tangent_end = self._ends()
        box = QRectF(QPointF(0.0, 0.0), stub_end).normalized()
        box = box.united(QRectF(self.to_at, datum_end).normalized())
        box = box.united(QRectF(self.to_at, tangent_end).normalized())
        box = box.united(self._arc_path().boundingRect())
        if self._leads():
            # the crank can step outside the box the two nodes span, so take
            # the path's own extent rather than theirs
            box = box.united(self._leader_path().boundingRect())
        return box.united(self.label_rect()).adjusted(-12, -12, 12, 12)

    def _ends(self):
        """Where the stub at the node referred to stops, and where each of the
        two rays out of the constrained node stops."""
        over = self.radius() + TAIL_PX
        return (_along(QPointF(0.0, 0.0), _heading(self.theta_ref), REF_STUB_PX),
                _along(self.to_at, _heading(self.theta_ref), over),
                _along(self.to_at, _heading(self.theta_at), over))

    def shape(self):
        path = QPainterPath()
        path.setFillRule(Qt.WindingFill)
        path.addRoundedRect(self.label_rect().adjusted(-3, -3, 3, 3), 3, 3)
        stroker = QPainterPathStroker()
        stroker.setWidth(10.0)
        path.addPath(stroker.createStroke(self._arc_path()))
        path.addPath(stroker.createStroke(self.tangent_path()))
        # The two rays the angle is BETWEEN, and the leader's last run.
        # tangent_path is deliberately only the part that can be dragged to
        # re-reference, so on its own it left the most prominent lines of
        # this mark -- the ones a user aims at first -- taking no clicks.
        _, datum_end, tangent_end = self._ends()
        rays = QPainterPath(self.to_at)
        rays.lineTo(datum_end)
        rays.moveTo(self.to_at)
        rays.lineTo(tangent_end)
        if self._leads():
            _, _, turn, here = self._leader_points()
            rays.moveTo(turn)
            rays.lineTo(here)
        path.addPath(stroker.createStroke(rays))
        return path

    def paint(self, painter, option, widget=None):
        color = self.color
        stub_end, datum_end, tangent_end = self._ends()
        start, sweep = self._arc_span()

        pen = QPen(color)
        pen.setWidthF(1.1)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        # the direction the profile leaves the node referred to, drawn there,
        # going FORWARDS the way the profile is travelled
        painter.drawLine(QPointF(0.0, 0.0), stub_end)
        # the two the angle is between, out of the constrained node: the datum
        # carried over, and the tangent the profile actually leaves by
        painter.drawLine(self.to_at, datum_end)
        painter.drawLine(self.to_at, tangent_end)
        if self._leads():
            # too far apart to read the two rays as one direction: join them.
            # The runs along the datum are solid, the way an extension line
            # is; only the step across is dashed, since it is the gap being
            # crossed and not a direction anything is measured from
            there, bend, turn, here = self._leader_points()
            thin = QPen(color)
            thin.setWidthF(0.8)
            painter.setPen(thin)
            painter.drawLine(there, bend)
            painter.drawLine(turn, here)
            for mark in self._leader_squares():
                painter.drawPolyline(mark)
            step = QPen(thin)
            step.setDashPattern([4.0, 4.0])
            painter.setPen(step)
            painter.drawLine(bend, turn)
            painter.setPen(pen)
        painter.drawArc(self._arc_box(), int(round(start * 16)),
                        int(round(sweep * 16)))

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(color))
        if self._crowded():
            # nothing to measure between the rays, so the heads stand on the
            # arc outside them, tips on the rays, pointing in
            _arrow_head(painter, self._on_arc(math.degrees(self.theta_ref)),
                        self._on_arc(start))
            _arrow_head(painter, self._on_arc(math.degrees(self.theta_at)),
                        self._on_arc(start + sweep))
        else:
            # one head, on the tangent, pointing the way the arc travels: it
            # is what says which way round the angle goes
            tip = self._on_arc(math.degrees(self.theta_at))
            side = 1.0 if self.turn >= 0 else -1.0
            run = _heading(self.theta_at + side * math.pi / 2)
            _arrow_head(painter, tip,
                        QPointF(tip.x() - run.x(), tip.y() - run.y()))

        painter.setFont(self._font())
        painter.setPen(QPen(color))
        painter.setBrush(Qt.NoBrush)
        painter.drawText(self.label_rect(), Qt.AlignCenter, self.label)


def angle_items(model, px=1.0):
    """One node-centred arc per angle constraint."""
    try:
        plans = plan(model.start, model.segments)
    except Exception:
        return []
    out = []
    for i, lowered in enumerate(plans):
        if i >= len(model.solved):
            break
        for slot, low in enumerate(lowered):
            if low.quantity != "angle":
                continue
            shape = angle_geometry(model, low.ref_node, low.at_node, px)
            if shape is None:
                continue
            anchor, to_at, theta_ref, theta_at = shape
            constraint = model.segments[i].constraints[slot]
            stored = None if callable(constraint.value) else float(constraint.value)
            item = AngleItem(to_at, theta_ref, theta_at, i, slot, stored)
            item.setPos(*anchor)
            # kept so a drag of the tangent knows where it started
            item.ref_node = low.ref_node
            out.append((i, item))
    return out


# =============================================================================
# Positions
# =============================================================================

BASE_GAP_PX = 24.0        # how far clear of everything else a baseline runs
BASE_STEP_PX = 20.0       # ... and how much further out each stacked one goes
X_SIDE = +1               # x baselines over the profile (+1) or under it (-1)
Y_SIDE = +1               # y baselines to its right (+1) or to its left (-1)
STUB_PX = 13.0            # the bit of line the outside heads stand on


def _path_length(path):
    """How long a straight-sided path is, in pixels."""
    parts = path.toSubpathPolygons()
    if not parts:
        return math.inf
    points = parts[0]
    return sum(math.hypot(points[k + 1].x() - points[k].x(),
                          points[k + 1].y() - points[k].y())
               for k in range(len(points) - 1))


def _arrow_head(painter, tip, towards):
    """A solid head at tip, pointing away from towards."""
    dx, dy = tip.x() - towards.x(), tip.y() - towards.y()
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    nx, ny = -uy, ux
    wing = HEAD_PX * 0.42
    painter.drawPolygon(QPolygonF([
        tip,
        QPointF(tip.x() - ux * HEAD_PX + nx * wing,
                tip.y() - uy * HEAD_PX + ny * wing),
        QPointF(tip.x() - ux * HEAD_PX - nx * wing,
                tip.y() - uy * HEAD_PX - ny * wing),
    ]))


def _square(corner, u, v, reach):
    """The open corner of a little square at a right-angled bend.

    u and v are unit vectors along the two legs leaving the corner, so the
    mark is drawn inside the turn whichever way the bend goes. Three points,
    not four: the fourth is the corner itself, and drawing over it would
    thicken the very line the mark is about.
    """
    a = _along(corner, u, reach)
    b = _along(corner, v, reach)
    return QPolygonF([a, QPointF(a.x() + b.x() - corner.x(),
                                 a.y() + b.y() - corner.y()), b])


def _runs(lo, hi, cut_from, cut_to):
    """The interval (lo, hi) with (cut_from, cut_to) taken out of it."""
    out = []
    if cut_from > lo:
        out.append((lo, min(cut_from, hi)))
    if cut_to < hi:
        out.append((max(cut_to, lo), hi))
    return out


class PositionItem(AnnotationItem):
    """An x or y offset between two nodes, dimensioned on a baseline.

    Positions are the one family that is not about the curve at all -- they
    say where a node sits in the plane -- so they are drawn the way a drawing
    dimensions a part rather than the way the other marks follow the shape:
    witness lines carried out from the two nodes to a baseline clear of the
    geometry, and the measurement between them there.

    Every x dimension shares a baseline off one side of the profile and every
    y one a baseline off another, stacked outwards where their spans overlap.
    Sharing the baselines is the point: it makes a column of x ordinates line
    up and be comparable, which is what anyone reading them wants to do.

    Which sides they take is X_SIDE and Y_SIDE. The choice is not free of
    consequence: a witness line runs from each node to its baseline, so the
    side nearer the nodes gives short ones and the far side long ones that
    cross the profile. Which looks better depends on the shape being drawn.
    """

    category = "position"

    def __init__(self, axis, frm, base, shown, segment, slot, value):
        super().__init__(segment, slot, editable=value is not None)
        self.axis = axis          # "x" or "y"
        self.frm = frm            # the reference node, local PIXELS
        self.base = base          # the baseline: a local y for x, an x for y
        self.shown = shown        # the offset the geometry HAS, for the label
        self.value = value        # what the constraint stores, for the edit box
        self.ref_node = None      # filled in by the builder, for dragging
        if self.editable:
            self.setCursor(Qt.IBeamCursor)

    @property
    def label(self):
        # no axis letter: the dimension line is horizontal or vertical, which
        # says which one it is more plainly than a prefix would
        return as_text(self.shown)

    # ---- geometry, shared by painting and hit testing ---------------------

    def _font(self):
        font = QFont()
        font.setPointSize(FONT_PT)
        font.setItalic(not self.editable)
        return font

    def _crowded(self):
        """Whether the span is too tight to carry the heads and the text.

        A fixed threshold cannot answer this: "X6.667" needs three times the
        room "X38" does, and the number is not known until the geometry is.
        Too tight, and the heads go outside pointing in, with the text stood
        off beside them -- which is what a drawing does with a narrow gap.
        """
        a, b = self._line()
        span = abs(a.x() - b.x()) + abs(a.y() - b.y())
        metrics = QFontMetricsF(self._font())
        text = (metrics.horizontalAdvance(self.label) + 8 if self.axis == "x"
                else metrics.height() + 4)
        return span < 2 * HEAD_PX + 6 + text

    def _line(self):
        """The dimension line: (reference end, node end), in local PIXELS.

        The item sits ON the constrained node, so that end is the origin.
        """
        if self.axis == "x":
            return QPointF(self.frm.x(), self.base), QPointF(0.0, self.base)
        return QPointF(self.base, self.frm.y()), QPointF(self.base, 0.0)

    def _span(self):
        """Where the two ends fall along the baseline, and the label's cut."""
        a, b = self._line()
        t0, t1 = (a.x(), b.x()) if self.axis == "x" else (a.y(), b.y())
        box = self.label_rect()
        cut = ((box.left(), box.right()) if self.axis == "x"
               else (box.top(), box.bottom()))
        return t0, t1, cut

    def _point(self, t):
        return (QPointF(t, self.base) if self.axis == "x"
                else QPointF(self.base, t))

    def _witness(self, which):
        """One witness line, from a node out to the baseline, or None if the
        node is already as good as on it.

        which is 0 for the reference end, 1 for the constrained one. They
        start clear of the node rather than on it, the way the length ticks
        do, so a badge or an arrowhead at the node is not drawn through.
        """
        node = self.frm if which == 0 else QPointF(0.0, 0.0)
        end = self._line()[which]
        dx, dy = end.x() - node.x(), end.y() - node.y()
        reach = math.hypot(dx, dy)
        if reach < TICK_GAP_PX + TICK_OVER_PX:
            return None
        ux, uy = dx / reach, dy / reach
        return (QPointF(node.x() + ux * TICK_GAP_PX, node.y() + uy * TICK_GAP_PX),
                QPointF(end.x() + ux * TICK_OVER_PX, end.y() + uy * TICK_OVER_PX))

    def reference_path(self):
        """The witness line at the reference end -- what you grab to measure
        from somewhere else."""
        line = self._witness(0)
        if line is None:
            return None
        path = QPainterPath(line[0])
        path.lineTo(line[1])
        return path

    def grab_at(self, local):
        """That one witness line is the reference: it is drawn from the node
        being measured FROM, so dragging it to another node says exactly what
        it looks like it says. The other witness belongs to the constrained
        node, which is fixed by whichever segment owns the constraint."""
        path = self.reference_path()
        if path is None:
            return None
        stroker = QPainterPathStroker()
        stroker.setWidth(2 * LINE_GRAB_PX)
        if stroker.createStroke(path).contains(local):
            return "reference"
        return None

    def grab_reach(self):
        path = self.reference_path()
        return math.inf if path is None else _path_length(path)

    def hoverMoveEvent(self, event):
        if self.grab_at(event.pos()):
            self.setCursor(Qt.OpenHandCursor)
        elif self.editable:
            self.setCursor(Qt.IBeamCursor)
        else:
            self.unsetCursor()
        super().hoverMoveEvent(event)

    @property
    def noun(self):
        return self.axis

    def drop_targets(self, model, px=1.0):
        """Every earlier node. Unlike an angle there is no degenerate case:
        a cartesian offset of nothing at all is still a thing to say."""
        return list(range(self.segment + 1))

    def retarget_to(self, model, node, px=1.0):
        frm, shown = position_geometry(model, node, self.segment + 1,
                                       self.axis, px)
        self.prepareGeometryChange()
        self.frm, self.shown = frm, shown
        self.update()           # the item hangs off the node it constrains,
        return True             # which a change of reference does not move

    def label_rect(self):
        a, b = self._line()
        metrics = QFontMetricsF(self._font())
        w, h = metrics.horizontalAdvance(self.label), metrics.height()
        mid = QPointF(0.5 * (a.x() + b.x()), 0.5 * (a.y() + b.y()))
        if self._crowded():
            # No room on the line, so stand the text off it. Beside is no good
            # for a y dimension: the two witness lines run horizontally right
            # through there, which is what made the gap tight to begin with.
            # Past the outside head, along the line, is clear for both.
            mid = (QPointF(mid.x(), mid.y() - X_SIDE * h) if self.axis == "x"
                   else QPointF(mid.x(),
                                max(a.y(), b.y()) + STUB_PX + h / 2 + 3))
        return QRectF(mid.x() - w / 2 - 3, mid.y() - h / 2, w + 6, h)

    def boundingRect(self):
        a, b = self._line()
        box = QRectF(a, b).normalized()
        box = box.united(QRectF(self.frm, QPointF(0.0, 0.0)).normalized())
        return box.united(self.label_rect()).adjusted(-14, -14, 14, 14)

    def shape(self):
        a, b = self._line()
        path = QPainterPath()
        path.setFillRule(Qt.WindingFill)
        path.addRoundedRect(self.label_rect().adjusted(-3, -3, 3, 3), 3, 3)
        line = QPainterPath(a)
        line.lineTo(b)
        stroker = QPainterPathStroker()
        stroker.setWidth(10.0)
        path.addPath(stroker.createStroke(line))
        # both witness lines; only the reference one is draggable, but both
        # are drawn, so both have to take a click
        for which in (0, 1):
            witness = self._witness(which)
            if witness is None:
                continue
            run = QPainterPath(witness[0])
            run.lineTo(witness[1])
            path.addPath(stroker.createStroke(run))
        return path

    def paint(self, painter, option, widget=None):
        color = self.color
        pen = QPen(color)
        pen.setWidthF(1.1)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)

        for which in (0, 1):
            witness = self._witness(which)
            if witness is not None:
                painter.drawLine(*witness)

        t0, t1, cut = self._span()
        lo, hi = min(t0, t1), max(t0, t1)
        short = self._crowded()
        if short:
            # nothing to measure between the heads, so give them a stub to
            # stand on outside instead, pointing in at what they enclose
            painter.drawLine(self._point(lo - STUB_PX), self._point(hi + STUB_PX))
        else:
            # the label interrupts the line, as a drawing breaks it for text
            for a, b in _runs(lo, hi, *cut):
                painter.drawLine(self._point(a), self._point(b))

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(color))
        if short:
            _arrow_head(painter, self._point(lo), self._point(lo - STUB_PX))
            _arrow_head(painter, self._point(hi), self._point(hi + STUB_PX))
        else:
            _arrow_head(painter, self._point(lo), self._point(hi))
            _arrow_head(painter, self._point(hi), self._point(lo))

        painter.setFont(self._font())
        painter.setPen(QPen(color))
        painter.setBrush(Qt.NoBrush)
        painter.drawText(self.label_rect(), Qt.AlignCenter, self.label)


def _profile_box(model, px):
    """The profile's bounding box in MODEL units, the curve included.

    Node positions alone would miss the bulge of a strongly bent segment, and
    a baseline laid out from them could then end up crossing the profile.
    """
    _, lengths = _node_positions(model)
    x, y, _ = sample_between(model, 0.0, lengths[-1], px)
    if x is None:
        return None
    return float(x.min()), float(y.min()), float(x.max()), float(y.max())


def position_geometry(model, ref_node, at_node, axis, px=1.0):
    """The reference end of a cartesian dimension and what it then reads:
    (frm, shown), the first in item-local PIXELS, the second in model units.

    The item is anchored at the node it CONSTRAINS, which a change of
    reference leaves exactly where it was -- so this is all that moves.
    """
    positions, _ = _node_positions(model)
    a, b = positions[ref_node], positions[at_node]
    k = 0 if axis == "x" else 1
    return (QPointF((a[0] - b[0]) / px, -(a[1] - b[1]) / px), b[k] - a[k])


def _outside_reach(items, bounds, px):
    """How far past each side of the profile box some marks reach, in pixels.

    Length dimensions occupy a band just outside the curve, and whichever side
    that lands on is a side where a baseline would otherwise go. Measuring
    them is better than guessing a gap big enough for the worst case: it
    leaves no dead space when they are stacked only one deep.

    Returns (above, below, left, right), each at least zero.
    """
    low_x, low_y, high_x, high_y = bounds
    reach = [0.0, 0.0, 0.0, 0.0]
    for _, item in items:
        box = item.boundingRect()
        at_x, at_y = item.pos().x(), item.pos().y()
        reach[0] = max(reach[0], (at_y - high_y) / px - box.top())
        reach[1] = max(reach[1], box.bottom() - (at_y - low_y) / px)
        reach[2] = max(reach[2], (low_x - at_x) / px - box.left())
        reach[3] = max(reach[3], box.right() - (high_x - at_x) / px)
    return reach


def position_items(model, px=1.0, clear_of=()):
    """Cartesian dimensions, one per x or y constraint.

    The two axes are packed into separate stacks: an x dimension only has to
    keep out of the way of other x dimensions, since the y ones are off beside
    the profile rather than underneath it.
    """
    try:
        plans = plan(model.start, model.segments)
    except Exception:
        return []
    if not model.solved:
        return []
    box = _profile_box(model, px)
    if box is None:
        return []
    low_x, low_y, high_x, high_y = box
    above, below, left, right = _outside_reach(clear_of, box, px)
    positions, _ = _node_positions(model)

    found = {"x": [], "y": []}
    for i, lowered in enumerate(plans):
        if i >= len(model.solved):
            break
        for slot, low in enumerate(lowered):
            if low.quantity in found:
                found[low.quantity].append((i, slot, low))

    out = []
    for axis, entries in found.items():
        k = 0 if axis == "x" else 1
        spans = []
        for _, _, low in entries:
            a, b = positions[low.ref_node], positions[low.at_node]
            spans.append((min(a[k], b[k]), max(a[k], b[k])))
        for (i, slot, low), level in zip(entries, _pack_levels(spans)):
            b = positions[low.at_node]
            if axis == "x":
                edge = high_y if X_SIDE > 0 else low_y
                step = BASE_GAP_PX + (above if X_SIDE > 0 else below)
                base = ((b[1] - edge) / px
                        - X_SIDE * (step + level * BASE_STEP_PX))
            else:
                edge = high_x if Y_SIDE > 0 else low_x
                step = BASE_GAP_PX + (right if Y_SIDE > 0 else left)
                base = ((edge - b[0]) / px
                        + Y_SIDE * (step + level * BASE_STEP_PX))
            constraint = model.segments[i].constraints[slot]
            stored = None if callable(constraint.value) else float(constraint.value)
            frm, shown = position_geometry(model, low.ref_node, low.at_node,
                                           axis, px)
            item = PositionItem(axis, frm, base, shown, i, slot, stored)
            item.setPos(*b)
            # kept so a drag of the witness line knows where it started
            item.ref_node = low.ref_node
            out.append((i, item))
    return out
