#!/usr/bin/env python3
"""
editor.py -- prototype profile editor.

Step 2: a segment list beside the canvas, with append and insert.

The view works directly in model coordinates: x to the right, y UP, the same
scale on both axes. Qt's scene y axis points down, so the view transform carries
a -1 on y; everything above this line therefore talks in the units the profile
is written in, with no conversion anywhere else. Items that must keep a constant
screen size -- node dots, and later any text, which the flip would mirror -- are
given ItemIgnoresTransformations.

    wheel         zoom about the cursor
    middle drag   pan
    Home          fit the profile
    drag a node   move it; on a spiral the direction out of it is held
    drag a lever  turn the direction out of a node, leaving it where it is
    Shift+drag    the same, but the grabbed segment keeps its arclength: an
                  arc then bends tighter or looser instead of following the
                  cursor freely, and a line, whose length IS its shape, says so
    Ctrl+drag     the same, but everything downstream is held in its shape
                  and carried along; the dimensions that say where it SITS
                  are re-measured, the ones that say what SHAPE it is are not
    arrows        nudge the selected dimension (Shift x10, Ctrl /10);
                  a radius steps by curvature, up for a larger radius
    Del           delete the selected dimension, or else the segment
    Ctrl+Z / Y    undo, redo

    python editor.py                 open the window on an empty canvas
    python editor.py --demo          open it on a small demo profile instead
    python editor.py --shot out.png  render once and exit (for screenshots)
"""

import math
import sys

import numpy as np
from PySide6.QtCore import QModelIndex, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QKeySequence,
                           QPainter, QPainterPath, QPainterPathStroker,
                           QPen, QShortcut)
from PySide6.QtWidgets import (QApplication, QGraphicsEllipseItem, QGraphicsItem,
                               QMenu,
                               QGraphicsPathItem, QGraphicsScene, QGraphicsView,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMainWindow, QPushButton, QSplitter,
                               QCheckBox, QFrame, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

import crashlog
from constraints import (CONTINUABLE, KIND_OF_COUNT, RADIUS_QUANTITIES,
                         Constraint, Segment, as_text, is_continuous)
from curvature import CurvatureBar, comb_items
from dimensions import (AngleItem, AnnotationItem, ContinuityItem,
                        PositionItem, RadiusItem, annotation_items,
                        span_geometry)
from shaping import free_slots, grab_point
from inspector import SegmentInspector
from model import ProfileModel, stepped
from profile import evaluate

BG = QColor("#fbfbfd")
GRID = QColor("#e3e6ec")
GRID_COARSE = QColor("#cdd3dd")
AXIS = QColor("#9aa3b2")
NODE = QColor("#2b3445")
SELECTED = QColor("#111827")

SEGMENT = QColor("#2f7fd4")          # the profile; selection shows as width alone
WARN = QColor("#c2410c")             # a drag the geometry will not follow
HANDLE = QColor("#111827")           # the turn lever: furniture, not geometry
ADD = QColor("#1f9d55")              # the "+" that adds a segment

PX_PER_GRID = 48          # aim for roughly this many pixels between grid lines
START_SPAN = 500.0        # model units across the view on opening
NODE_PX = 4.0             # node dot radius, in pixels, at any zoom
TARGET_PX = 7.0           # ... and while it is a drop target for a reference
TARGET = QColor("#2f7fd4")
SNAP_PX = 26.0            # how close a drop has to be to settle on a node
DRAG_SLOP_PX = 4.0        # a press that moves less than this is a click
PLUS_AHEAD_PX = 26.0      # how far past the tip the "+" sits, along the tangent
TURN_OUT_PX = 54.0        # ... and how far out along it the lever's knob sits
PLUS_CLEAR_PX = 80.0      # the "+" moves past the lever when they share a ray
                          # -- far enough out that the two grab circles miss
BAND_PX = 3.0             # miss by more than this and the drag says so
TURN_SLACK_DEG = 0.25     # ... and the same for a turn, in degrees
GRAB_ENDS = 0.2           # a segment is grabbed no nearer its start than this
OFF_CURVE_PX = 110.0      # further than this from the profile abandons the drag
PULL_OFF_PX = 26.0        # how far a "=" has to leave its node to come off it
HIT_PX = 12.0             # how wide a segment is to click on, in pixels
CURVE_PX_PER_SAMPLE = 5.0  # how finely the profile itself is drawn, on screen
MIN_CURVE_PTS, MAX_CURVE_PTS = 24, 180


def _nice(step):
    """Round a step up to the next 1, 2 or 5 times a power of ten."""
    e = math.floor(math.log10(step)) if step > 0 else 0
    base = step / (10.0 ** e)
    nice = 1.0 if base <= 1.0 else 2.0 if base <= 2.0 else 5.0 if base <= 5.0 else 10.0
    return nice * (10.0 ** e)


class SegmentItem(QGraphicsPathItem):
    """One solved segment, pickable on the canvas."""

    def __init__(self, path, index):
        super().__init__(path)
        self.index = index
        self.setCursor(Qt.PointingHandCursor)

    def shape(self):
        """Widen the hit area: a 2 px curve is not clickable at any zoom."""
        views = self.scene().views() if self.scene() else []
        px = views[0].px if views else 1.0
        stroker = QPainterPathStroker()
        stroker.setWidth(HIT_PX * px)
        return stroker.createStroke(self.path())


class InlineEdit(QLineEdit):
    """A value box placed over the canvas, on top of a dimension label.

    It steps with the arrow keys like the panel's spin boxes do, and for the
    same reason it has to: a QLineEdit ignores Up and Down, so without this
    they would travel on to the view behind and nudge the dimension there,
    moving the profile while the box went on showing the old number.

    What it steps is its own text. Nothing is written until Enter, which is
    what the box means everywhere else -- Esc still abandons the lot.
    """

    def __init__(self, parent, on_commit, on_cancel, quantity="length"):
        super().__init__(parent)
        self._on_commit, self._on_cancel = on_commit, on_cancel
        self._quantity = quantity
        self.returnPressed.connect(on_commit)

    def _stepped(self, steps):
        try:
            value = float(self.text().replace(",", "."))
        except ValueError:
            return False          # not a number yet: leave the typing alone
        scale = 1.0
        if self.hasFocus() and QApplication.keyboardModifiers() & Qt.ShiftModifier:
            scale *= 10.0
        if QApplication.keyboardModifiers() & Qt.ControlModifier:
            scale /= 10.0
        self.setText(as_text(stepped(self._quantity, value, steps, scale)))
        self.selectAll()
        return True

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self._on_cancel()
            return
        if event.key() in (Qt.Key_Up, Qt.Key_Down):
            # taken whether or not it steps, so it never reaches the canvas
            self._stepped(1 if event.key() == Qt.Key_Up else -1)
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self._on_cancel()          # clicking away abandons the edit


class NodeItem(QGraphicsEllipseItem):
    """A node dot -- bigger to the mouse than to the eye, so it can be
    grabbed without having to aim at four pixels."""

    GRAB_PX = 9.0

    def __init__(self, index):
        super().__init__(-NODE_PX, -NODE_PX, 2 * NODE_PX, 2 * NODE_PX)
        self.index = index
        self.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations, True)
        self.setPen(QPen(Qt.white, 1.2))
        self.setZValue(5)

    def shape(self):
        path = QPainterPath()
        reach = max(self.GRAB_PX, self.rect().width() / 2)
        path.addEllipse(QPointF(0.0, 0.0), reach, reach)
        return path


class TurnHandleItem(QGraphicsItem):
    """The lever that turns a node without moving it.

    It points the way the segment leaves the node, which is the thing it
    sets: swing it round and the exit direction follows, while the node
    itself stays where it is.

    It is only drawn where there is room for it. A segment carrying three
    plain numbers spends two on the position of its end and has one left
    over for the direction, so the two gestures divide cleanly -- drag the
    node to move it, drag the lever to turn it. With fewer numbers there is
    nothing left to turn with, and no lever appears.
    """

    R = 4.0                   # the knob
    GRAB = 10.0               # ... and how far out it answers the mouse

    def __init__(self, node, segment):
        super().__init__()
        self.node, self.segment = node, segment
        self.offset = QPointF(TURN_OUT_PX, 0.0)   # from the node, in PIXELS
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setZValue(6)                   # above the nodes, below the "+"
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("Turn the end of this segment. The node stays where "
                        "it is.")

    def aim(self, theta):
        """Lay the lever along the tangent. Screen y runs the other way."""
        self.prepareGeometryChange()
        self.offset = QPointF(math.cos(theta) * TURN_OUT_PX,
                              -math.sin(theta) * TURN_OUT_PX)

    def boundingRect(self):
        reach = TURN_OUT_PX + self.GRAB + 2
        return QRectF(-reach, -reach, 2 * reach, 2 * reach)

    def shape(self):
        path = QPainterPath()
        path.addEllipse(self.offset, self.GRAB, self.GRAB)
        return path

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing, True)
        # not the curve's blue: it lies along the tangent, and in blue it
        # would read as part of the curve rather than as a thing to take hold
        # of. The knob is a ring, so what runs under it stays visible.
        pen = QPen(HANDLE)
        pen.setWidthF(1.3)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)

        # a stem and a knob, and nothing else: the stem lies along the way
        # out of the node, which is the thing being set, and anything drawn
        # around the knob to say "this turns" only read as clutter at this
        # size. The cursor and the tooltip say it instead.
        #
        # the stem, from clear of the node out to the knob
        far = math.hypot(self.offset.x(), self.offset.y()) or 1.0
        ux, uy = self.offset.x() / far, self.offset.y() / far
        painter.drawLine(QPointF(ux * (NODE_PX + 3), uy * (NODE_PX + 3)),
                         QPointF(self.offset.x() - ux * self.R,
                                 self.offset.y() - uy * self.R))
        painter.drawEllipse(self.offset, self.R, self.R)   # a ring: see through it


class AddItem(QGraphicsItem):
    """The "+" that puts a new segment where the next one would go.

    It stays at the end of the profile, along the tangent, where the curve
    would carry on and nothing else is: one glyph, always in open space,
    meaning the one thing it looks like it means.

    It used to follow the insertion point, stepping aside at an inner node.
    That put it among the measurements, where it had nowhere clean to stand
    and kept colliding with their lines. Inserting somewhere particular is a
    rarer and more deliberate act than extending, so it moved to the context
    menu, which costs nothing until it is asked for.
    """

    R = 8.0                   # the drawn circle
    GRAB = 11.0               # ... and how far out it answers the mouse

    def __init__(self):
        super().__init__()
        self.offset = QPointF(0.0, 0.0)     # from the node, in PIXELS
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setZValue(7)                   # above every measurement
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Add a segment at the end")

    def boundingRect(self):
        reach = self.GRAB + 2
        return QRectF(self.offset.x() - reach, self.offset.y() - reach,
                      2 * reach, 2 * reach)

    def shape(self):
        path = QPainterPath()
        path.addEllipse(self.offset, self.GRAB, self.GRAB)
        return path

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing, True)
        pen = QPen(ADD)                     # green: it makes something new
        pen.setWidthF(1.4)
        painter.setPen(pen)
        painter.setBrush(QBrush(BG))
        painter.drawEllipse(self.offset, self.R, self.R)
        arm = self.R * 0.5
        painter.drawLine(QPointF(self.offset.x() - arm, self.offset.y()),
                         QPointF(self.offset.x() + arm, self.offset.y()))
        painter.drawLine(QPointF(self.offset.x(), self.offset.y() - arm),
                         QPointF(self.offset.x(), self.offset.y() + arm))


class FilterBar(QFrame):
    """The "Show ..." switches, sitting over the top-left of the canvas.

    Unchecked, a kind of constraint is drawn only for the selected segment --
    everything at once is more than anyone can read. Checked, it is drawn for
    the whole profile.
    """

    KINDS = (("radius", "Show all radii", True),
             ("length", "Show all lengths", True),
             ("angle", "Show all angles", True),
             ("position", "Show all positions", True))

    def __init__(self, parent, on_change):
        super().__init__(parent)
        self.setObjectName("filterBar")
        self.setStyleSheet("#filterBar { background: rgba(255, 255, 255, 205);"
                           " border: 1px solid #d5dae3; border-radius: 4px; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 6, 11, 6)
        layout.setSpacing(1)
        font = QFont()
        font.setPointSize(8)
        self._on_change = on_change

        # one switch over the four: it shows the state of the kinds below it,
        # so a partial tick is a reading of them rather than a third setting
        # to choose. Clicking it is always all-or-nothing.
        self.master = QCheckBox("Show all dimensions", self)
        self.master.setFont(font)
        self.master.setTristate(True)
        self.master.clicked.connect(self._master_clicked)
        layout.addWidget(self.master)

        line = QFrame(self)
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Plain)
        line.setStyleSheet("color: #d5dae3;")
        layout.addSpacing(3)
        layout.addWidget(line)
        layout.addSpacing(3)

        self.boxes = {}
        for key, text, ready in self.KINDS:
            box = QCheckBox(text, self)
            box.setFont(font)
            box.setEnabled(ready)
            if not ready:
                box.setToolTip("nothing drawn for these yet")
            box.toggled.connect(self._kind_toggled)
            layout.addWidget(box)
            self.boxes[key] = box
        self._sync()
        self.adjustSize()

    def _master_clicked(self, _checked):
        """All on, or all off.

        Qt would walk a tristate box through its partial state on a click;
        what the user means by clicking this one is "show the lot" or "show
        none of it", so the half-way state is only ever something it reports.
        """
        want = not all(box.isChecked() for box in self.boxes.values())
        for box in self.boxes.values():
            box.blockSignals(True)
            box.setChecked(want)
            box.blockSignals(False)
        self._sync()
        self._on_change()

    def _kind_toggled(self, _checked):
        self._sync()
        self._on_change()

    def _sync(self):
        """Make the top switch read what the ones below it say."""
        on = sum(box.isChecked() for box in self.boxes.values())
        state = (Qt.Checked if on == len(self.boxes)
                 else Qt.Unchecked if on == 0 else Qt.PartiallyChecked)
        self.master.blockSignals(True)
        self.master.setCheckState(state)
        self.master.blockSignals(False)

    def shows(self, category):
        box = self.boxes.get(category)
        return bool(box is not None and box.isChecked())


class SegmentTable(QTableWidget):
    """A click past the last row clears the selection, like a click on empty
    canvas does. Qt leaves the selection alone there, but it is how you get
    back to appending at the end."""

    def mousePressEvent(self, event):
        if not self.indexAt(event.position().toPoint()).isValid():
            self.clearSelection()
            self.setCurrentIndex(QModelIndex())
            event.accept()
            return
        super().mousePressEvent(event)


class ProfileView(QGraphicsView):
    """A QGraphicsView in model coordinates: x right, y up, uniform scale."""

    def __init__(self, scene, on_cursor=None, on_pick=None, on_scale=None,
                 on_edit=None, on_handle=None, on_menu=None, on_nudge=None):
        super().__init__(scene)
        self._pan = None
        self._on_cursor = on_cursor
        self._on_pick = on_pick
        self._on_scale = on_scale
        self._on_edit = on_edit
        self._on_handle = on_handle       # (phase, item, view_pos)
        self._on_menu = on_menu
        self._on_nudge = on_nudge           # (item, global_pos)
        self._dragging = False
        self._armed = None                # (grab, where) pressed, not yet moved
        self.drag_mods = Qt.NoModifier    # what was held when a drag began
        self._band = None                 # the dashed line out to the cursor
        self.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(BG)
        self.setMouseTracking(True)
        self.reset_zoom()

    @property
    def px(self):
        """Model units per pixel -- the one number most drawing code needs."""
        return 1.0 / abs(self.transform().m11())

    # ---- background: grid and axes ---------------------------------------

    def drawBackground(self, painter, rect):
        super().drawBackground(painter, rect)
        step = _nice(PX_PER_GRID * self.px)
        painter.setRenderHint(QPainter.Antialiasing, False)
        for mult, color, width in ((1, GRID, 1.0), (5, GRID_COARSE, 1.2)):
            s = step * mult
            pen = QPen(color)
            pen.setCosmetic(True)
            pen.setWidthF(width)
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

    def _centre(self):
        return self.mapToScene(self.viewport().rect().center())

    def wheelEvent(self, event):
        f = 1.0015 ** event.angleDelta().y()
        self.scale(f, f)
        self._scaled()
        self._report(event.position())

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            # remember the scene point grabbed; panning keeps it under the cursor
            self._pan = self.mapToScene(event.position().toPoint())
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.LeftButton:
            grab = (self._grab_at(event.position())
                    if self._on_handle is not None else None)
            if grab is not None:
                # armed, not started: a press that never moves is a CLICK, and
                # a click still has to select. Nearly everything on the canvas
                # can be taken hold of now, so without this nothing could be
                # selected by clicking it.
                self._armed = (grab, event.position())
                event.accept()
                return
            if self._on_pick is not None:
                self._on_pick(self._pick_at(event.position()))
                event.accept()
                return
        super().mousePressEvent(event)

    def _grab_at(self, view_pos):
        """What a press here takes hold of.

        A measurement first, then a node, then the curve itself, which is the
        order of how specific the gesture is. Among measurements it is the one
        with the shortest grab target: where two of them overlap -- which they
        do near a node they both measure from -- the shorter line is the one
        that has nowhere else to be grabbed.
        """
        best, fallback = None, None
        for item in self.items(view_pos.toPoint()):
            if isinstance(item, AddItem):
                return ("add", item, None)      # a button, not a handle
            if isinstance(item, TurnHandleItem):
                return ("turn", item, None)
            if isinstance(item, AnnotationItem):
                local = self.item_local(item, view_pos)
                if local is not None and item.grab_at(local):
                    if best is None or item.grab_reach() < best.grab_reach():
                        best = item
            elif fallback is None:
                if isinstance(item, NodeItem):
                    fallback = ("node", item.index, None)
                elif isinstance(item, SegmentItem):
                    fallback = ("shape", item.index,
                                self.mapToScene(view_pos.toPoint()))
        if best is not None:
            return ("handle", best, None)
        return fallback

    def _pick_at(self, view_pos):
        """What a click selects: a measurement, a segment, or nothing.

        The item itself rather than an index, because clicking a measurement
        now selects that measurement and not merely the segment it belongs
        to. Annotations sit above the curves, so they win where they overlap.
        """
        for item in self.items(view_pos.toPoint()):
            if isinstance(item, (AddItem, SegmentItem, AnnotationItem)):
                return item
        return None

    def set_band(self, a=None, b=None):
        """A dashed line from where a drag got to on to where the cursor is:
        what the geometry would not do, shown rather than explained."""
        band = None if a is None or b is None else (QPointF(*a), QPointF(*b))
        if band != self._band:
            self._band = band
            self.viewport().update()

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if self._band is None:
            return
        pen = QPen(WARN)
        pen.setCosmetic(True)
        pen.setWidthF(1.3)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.drawLine(*self._band)

    def item_local(self, item, view_pos):
        """A viewport point in an item's own coordinates.

        mapFromScene is wrong for items that ignore transformations -- their
        local axes are device pixels -- so go through the device transform.
        """
        transform, ok = item.deviceTransform(self.viewportTransform()).inverted()
        return transform.map(QPointF(view_pos)) if ok else None

    def mouseMoveEvent(self, event):
        if self._armed is not None:
            grab, where = self._armed
            if (event.position() - where).manhattanLength() < DRAG_SLOP_PX:
                event.accept()
                return
            self._armed = None
            self.drag_mods = event.modifiers()
            if self._on_handle("press", grab, where):
                self._dragging = True
                self._on_handle("move", None, event.position())
            event.accept()
            return
        if self._dragging:
            self._on_handle("move", None, event.position())
            event.accept()
            return
        if self._pan is not None:
            under = self.mapToScene(event.position().toPoint())
            self.centerOn(self._centre() + (self._pan - under))
            event.accept()
            return
        self._report(event.position())
        super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and self._on_edit is not None:
            for item in self.items(event.position().toPoint()):
                if isinstance(item, AnnotationItem):
                    self._on_edit(item)
                    event.accept()
                    return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event):
        if self._on_menu is None:
            super().contextMenuEvent(event)
            return
        # the scene point too: "split segment" means where you clicked
        self._on_menu(self._pick_at(QPointF(event.pos())), event.globalPos(),
                      self.mapToScene(event.pos()))
        event.accept()

    def mouseReleaseEvent(self, event):
        if self._armed is not None and event.button() == Qt.LeftButton:
            where, self._armed = self._armed[1], None
            if self._on_pick is not None:       # it was a click after all
                self._on_pick(self._pick_at(where))
            event.accept()
            return
        if self._dragging and event.button() == Qt.LeftButton:
            self._dragging = False
            self._on_handle("release", None, event.position())
            event.accept()
            return
        if event.button() == Qt.MiddleButton and self._pan is not None:
            self._pan = None
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    NUDGE_KEYS = {Qt.Key_Up: 1, Qt.Key_Right: 1,
                  Qt.Key_Down: -1, Qt.Key_Left: -1}

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Home:
            self.fit()
            return
        steps = self.NUDGE_KEYS.get(event.key())
        if steps is not None and self._on_nudge is not None:
            # only when it was taken: otherwise the arrows go on scrolling
            # the canvas, which is what they do when nothing is selected
            if self._on_nudge(steps, event.modifiers()):
                return
        super().keyPressEvent(event)

    def reset_zoom(self):
        """Scale so START_SPAN model units span the view, y pointing up.

        Asked from the viewport rather than fixed, because what "500 units
        across" means in pixels depends on how wide the view actually is --
        and that is not settled until the window has been shown, which is why
        the window asks again then.
        """
        scale = max(self.viewport().width(), 1) / START_SPAN
        self.resetTransform()
        self.scale(scale, -scale)

    def fit(self, rect=None):
        """Fit `rect` (model coords), keeping the y flip and equal scale."""
        if rect is None or rect.isEmpty():
            self.reset_zoom()
            self.centerOn(0.0, 0.0)
            self._scaled()
            return
        m = 0.12 * max(rect.width(), rect.height(), 1e-9)
        self.fitInView(rect.adjusted(-m, -m, m, m), Qt.KeepAspectRatio)
        self._scaled()

    def _scaled(self):
        """Pixel-sized layout (the dimension insets) has to follow the zoom."""
        if self._on_scale is not None:
            self._on_scale()

    def _report(self, view_pos):
        if self._on_cursor:
            p = self.mapToScene(view_pos.toPoint())
            self._on_cursor(p.x(), p.y(), self.px)


class EditorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Profile editor")
        self.resize(1250, 740)
        self.model = ProfileModel()
        self.model.subscribe(self.refresh)

        self.scene = QGraphicsScene(self)
        self.scene.setSceneRect(QRectF(-5000, -5000, 10000, 10000))
        self.view = ProfileView(self.scene, on_cursor=self._cursor,
                                on_pick=self._picked,
                                on_scale=self._rescaled,
                                on_edit=self.edit_dimension,
                                on_menu=self.show_menu,
                                on_nudge=self.nudge_dimension,
                                on_handle=self.handle_drag)
        # parented to the view, not its viewport: the viewport repaints the
        # scene over anything placed inside it
        self.filters = FilterBar(self.view, self.apply_filter)
        self.filters.move(12, 12)
        self.filters.raise_()
        # the same idea in the opposite corner: that one picks what of the
        # DIMENSIONS to show, this one shows what they came to
        self.comb = CurvatureBar(self.view, self.rebuild_comb)
        self.comb.raise_()
        self.comb_items = []
        self.seg_items = []
        self.node_items = []
        self.dim_items = []
        self._editor = None
        self._editor_at = None    # (segment, slot, quantity) the box edits
        self._ref_drag = None
        self._node_drag = None
        self._shape_drag = None
        self._mode_drag = None
        self.picked_mark = None       # (segment, slot) of the selected mark
        self.add_item = None
        self._live_refresh = False

        split = QSplitter(Qt.Horizontal, self)
        split.addWidget(self._panel())
        split.addWidget(self.view)
        split.setStretchFactor(1, 1)
        split.setSizes([390, 860])
        self.setCentralWidget(split)

        self.hint = QLabel("", self)
        self.coords = QLabel("", self)
        self.statusBar().addWidget(self.hint, 1)
        self.statusBar().addPermanentWidget(self.coords)

        # Delete only fires while the list or the canvas has focus, so it stays
        # available for text editing in the inspector's value fields
        for widget in (self.table, self.view):
            shortcut = QShortcut(QKeySequence.Delete, widget)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self._delete)

        # Undo and redo reach further: they are about the document, so they
        # work wherever the window has focus. Ctrl+Shift+Z as well as the
        # platform's own redo key, since both are in common use. A value box
        # open on the canvas gets them first -- see _undo
        for keys, action in ((QKeySequence.Undo, self._undo),
                             (QKeySequence.Redo, self._redo),
                             (QKeySequence("Ctrl+Shift+Z"), self._redo)):
            shortcut = QShortcut(keys, self)
            shortcut.setContext(Qt.WindowShortcut)
            shortcut.activated.connect(action)

        # panning does not rebuild anything, so the box has to be told
        for bar in (self.view.horizontalScrollBar(),
                    self.view.verticalScrollBar()):
            bar.valueChanged.connect(lambda _: self._place_editor())

        self.view.fit()
        self._zoomed_on_show = False
        self.refresh()

    def showEvent(self, event):
        """Set the opening zoom again, now that the view has its real width.

        At construction the viewport is still at its layout guess, so the
        scale picked there puts the wrong number of units across. Only the
        first show does this, and only while the profile is empty: after that
        the zoom is the user's, and a window merely being re-shown must not
        throw it away.
        """
        super().showEvent(event)
        if not self._zoomed_on_show:
            self._zoomed_on_show = True
            if not self.model.segments:
                self.view.fit()

    # ---- the panel --------------------------------------------------------

    def _panel(self):
        box = QWidget(self)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 8, 8, 8)

        # just the index and the type: the constraints themselves are below,
        # where they can be read and edited rather than only read
        self.table = SegmentTable(0, 2, box)
        self.table.setHorizontalHeaderLabels(["#", "type"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        h.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._selection_changed)

        # No type to choose -- a new segment is the plainest thing that has a
        # shape, and saying more about it in the panel above is what turns it
        # into an arc or a spiral. Nor is there a place to choose: a new
        # segment goes on the end, where there is nothing to disturb, and a
        # segment in the MIDDLE of the profile is made by splitting one,
        # which is the only way of it that always works.
        tail = QHBoxLayout()
        self.add_button = QPushButton("+ segment", box)
        self.add_button.setToolTip("Append a segment at the end of the "
                                   "profile. To put one in the middle, split "
                                   "a segment on the canvas.")
        self.add_button.clicked.connect(
            lambda: self._insert_at(len(self.model.segments)))
        self.undo_button = QPushButton("Undo", box)
        self.undo_button.setToolTip(
            f"Undo ({QKeySequence(QKeySequence.Undo).toString()})")
        self.undo_button.clicked.connect(self._undo)
        self.redo_button = QPushButton("Redo", box)
        self.redo_button.setToolTip(
            f"Redo ({QKeySequence(QKeySequence.Redo).toString()})")
        self.redo_button.clicked.connect(self._redo)
        self.delete_button = QPushButton("Delete", box)
        self.delete_button.clicked.connect(self._delete)
        tail.addWidget(self.add_button)
        tail.addWidget(self.delete_button)
        tail.addStretch(1)
        tail.addWidget(self.undo_button)
        tail.addWidget(self.redo_button)

        self.inspector = SegmentInspector(self.model, self.hint_message, box)

        lay.addWidget(self.table, 1)
        lay.addWidget(self.inspector)
        # the panel ends here; what follows acts on the whole segment
        lay.addSpacing(8)
        rule = QFrame(box)
        rule.setFrameShape(QFrame.HLine)
        rule.setFrameShadow(QFrame.Sunken)
        lay.addWidget(rule)
        lay.addSpacing(8)
        lay.addLayout(tail)
        return box

    # ---- edits ------------------------------------------------------------

    def _insert_at(self, at):
        err = self.model.insert(at, self.model.default_segment(at))
        if err:
            self.hint.setText(err)
            return
        self.hint.setText(f"inserted a {self.model.segments[at].kind} at "
                          f"position {at} -- add dimensions to change "
                          f"what it is")
        self.table.selectRow(at)

    def _delete(self):
        """Delete the selected measurement, or else the selected segment.

        A measurement is the narrower selection of the two, so it goes first:
        having clicked one, Delete is much more likely to mean "not that
        constraint" than "not that segment".
        """
        if self.picked_mark is not None:
            return self._delete_constraint(*self.picked_mark)
        if self.selected is None:
            self.hint.setText("select a segment to delete")
            return
        self._delete_segment(self.selected)

    def _split_segment(self, i, fraction=0.5):
        """Cut a segment in two, leaving the profile exactly where it is."""
        message = self.model.split(i, fraction)
        if message:
            self.hint.setText(message)
            return
        self.table.selectRow(i)        # the first half: the new description
        self.hint.setText(self.model.note)

    def _delete_segment(self, i):
        name = f"segment {i}"
        message = self.model.delete(i)
        if message:
            self.hint.setText(message)
            return
        note = self.model.note
        self.hint.setText(f"deleted '{name}'" + (f" -- {note}" if note else ""))
        if self.model.segments:                 # keep a neighbour selected
            self.table.selectRow(min(i, len(self.model.segments) - 1))

    def _typing(self, undo=True):
        """Hand the keystroke to a value box if one is open.

        The inline editor sits on the canvas and the shortcut would otherwise
        take Ctrl+Z out from under someone midway through typing a number.
        The panel's fields are QLineEdits too, but they keep their own undo
        because a shortcut on this window does not outrank a focused widget
        for a key the widget itself handles -- only the canvas box, which is
        a child of the view, needs saying.
        """
        box = self._editor
        if box is None or not box.hasFocus():
            return False
        box.undo() if undo else box.redo()
        return True

    def _undo(self):
        if self._typing():
            return
        self.hint.setText("undone" if self.model.undo() else "nothing to undo")

    def _redo(self):
        if self._typing(undo=False):
            return
        self.hint.setText("redone" if self.model.redo() else "nothing to redo")

    # ---- dragging a dimension's reference end -----------------------------

    def handle_drag(self, phase, grab, view_pos):
        if phase == "press":
            kind, what, where = grab
            # read once, here: the gesture is one bargain or the other for as
            # long as it runs, and changing it halfway would mean the shape
            # held was measured off a profile that has already moved
            rigid = bool(self.view.drag_mods & Qt.ControlModifier)
            keep = bool(self.view.drag_mods & Qt.ShiftModifier)
            if kind == "add":
                return False        # it arms so a click reaches it on release
            if kind == "node":
                # the node is the END of the segment before it, and moving it
                # is that segment reshaped to finish somewhere else
                return self._shape_drag_start(what - 1, 1.0, rigid=rigid,
                                              keep_length=keep)
            if kind == "turn":
                # the node stays; what moves is the way the curve leaves it
                return self._shape_drag_start(what.segment, 1.0, aim="turn",
                                              rigid=rigid, keep_length=keep)
            if kind == "shape":
                return self._shape_drag_start(what, None, where, rigid=rigid,
                                              keep_length=keep)
            item = what
            local = self.view.item_local(item, view_pos)
            which = item.grab_at(local) if local is not None else None
            if which == "reference":
                # one gesture, two meanings: a length measures from a place
                # anywhere ALONG the curve, so it slides; an angle or a
                # cartesian offset only ever from a node, so it hops
                if isinstance(item, (AngleItem, PositionItem)):
                    return self._node_drag_start(item)
                return self._ref_drag_start(item)
            if which == "mode":
                return self._mode_drag_start(item)
            return False
        if self._shape_drag is not None:
            move, end = self._shape_drag_move, self._shape_drag_end
        elif self._node_drag is not None:
            move, end = self._node_drag_move, self._node_drag_end
        elif self._mode_drag is not None:
            move, end = self._mode_drag_move, self._mode_drag_end
        else:
            move, end = self._ref_drag_move, self._ref_drag_end
        if phase == "move":
            move(view_pos)
        else:
            end()
        return True

    # ---- dragging the curve, which changes the numbers behind it ----------

    def _fraction_at(self, i, point):
        """How far along segment i a scene point falls, as a fraction."""
        s = self.model.solved[i]
        t = np.linspace(0.0, 1.0, 60)
        x, y, _, _ = evaluate(s.start.x, s.start.y, s.start.theta,
                              s.k0, s.k1, s.L, t * s.L)
        near = float(t[int(np.argmin((x - point.x()) ** 2 + (y - point.y()) ** 2))])
        # never right at the start: that point belongs to everything upstream
        # and cannot move, so a grab there would be a drag that does nothing
        return min(1.0, max(GRAB_ENDS, near))

    def _shape_drag_start(self, i, fraction, point=None, aim="point",
                          rigid=False, keep_length=False):
        if i < 0:
            self.hint.setText("the profile starts here -- nothing before it "
                              "to reshape")
            return False
        if i >= len(self.model.solved):
            return False
        if fraction is None:
            fraction = self._fraction_at(i, point)
        drag = self.model.begin_shape(i, fraction, aim,
                                      keep_length=keep_length)
        if not drag:
            self.hint.setText(drag.reason)
            return False
        self.table.selectRow(i)        # so its measurements are on show
        self.model.begin_live()
        # measured off the shape the gesture starts from, before anything moves
        held = self.model.hold_downstream(i) if rigid else 0
        self._live_refresh = True
        self._shape_drag = {"drag": drag, "i": i, "fraction": fraction,
                            "slots": set(drag.slots), "moved": False,
                            "warn": None, "aim": aim, "held": held}
        self.apply_filter()
        # a held length is still a slot the drag writes, but it writes the
        # number back unchanged, so naming it would promise a movement that
        # cannot happen
        names = ", ".join(q for q in
                          (self.model.segments[i].constraints[k].quantity
                           for k in drag.slots)
                          if not (drag.keep_length and q == "length"))
        kept = "with its length held, " if drag.keep_length else ""
        if rigid and not held:
            self.hint.setText(f"nothing after segment {i} to hold -- "
                              f"{kept}dragging changes {names}")
        elif held:
            self.hint.setText(
                f"holding {held} segment{'' if held == 1 else 's'} after this "
                f"one in shape -- {kept}{names} here, and whatever says where "
                f"they sit is re-measured")
        elif aim == "turn":
            self.hint.setText(f"turning the end of segment {i} -- the node "
                              f"stays put; {names} follow")
        elif drag.holds_turn:
            self.hint.setText(f"dragging changes {names}, keeping the "
                              f"direction it leaves by")
        else:
            self.hint.setText(f"{kept}dragging changes {names}")
        return True

    def _shape_drag_move(self, view_pos):
        state = self._shape_drag
        if state is None:
            return
        i, fraction = state["i"], state["fraction"]
        cursor = self.view.mapToScene(view_pos.toPoint())
        turning = state["aim"] == "turn"
        aim = (cursor.x(), cursor.y())
        reached, missed, message = self.model.live_shape(state["drag"], aim)
        state["moved"] = True

        # where the grabbed point actually IS now, which is not where the
        # drag asked for when the chain refused it. A turn misses in degrees
        # rather than units: the node has not moved, the direction is short.
        end = self.model.solved[i].end
        here = grab_point(self.model.solved[i], fraction)
        if turning:
            wanted = state["drag"].wanted_angle(aim)
            short = abs(wanted - end.theta)
            over = short > math.radians(TURN_SLACK_DEG)
        else:
            short = math.hypot(here[0] - cursor.x(), here[1] - cursor.y())
            over = short > BAND_PX * self.view.px
        state["warn"] = i if (message is not None or over) else None
        self.view.set_band(here, (cursor.x(), cursor.y())
                           if state["warn"] is not None else None)
        self.update_selection()

        if message is not None:
            self.hint.setText(message)
        elif state["warn"] is not None and turning:
            self.hint.setText(f"segment {i} will not turn that far -- "
                              f"{math.degrees(short):.1f} deg short")
        elif state["warn"] is not None and state["drag"].holds_turn:
            self.hint.setText(f"segment {i} will not reach that while leaving "
                              f"at {math.degrees(end.theta):.2f} deg -- "
                              f"the lever at the node turns it")
        elif state["warn"] is not None and state["drag"].keep_length:
            # the slot count would be the wrong thing to quote here: one of
            # those values is the length, and it is the one being held still
            self.hint.setText(f"segment {i} will not reach that with its "
                              f"length held -- all it can do is bend")
        elif state["warn"] is not None:
            self.hint.setText(f"segment {i} will not reach that -- "
                              f"{len(state['slots'])} value(s) to spend here")
        elif turning:
            names = ", ".join(
                f"{self.model.segments[i].constraints[k].quantity} "
                f"{as_text(self.model.segments[i].constraints[k].value)}"
                for k in sorted(state["slots"]))
            self.hint.setText(f"leaving at {math.degrees(end.theta):.2f} deg "
                              f"-- {names}")
        else:
            names = ", ".join(
                f"{self.model.segments[i].constraints[k].quantity} "
                f"{as_text(self.model.segments[i].constraints[k].value)}"
                for k in sorted(state["slots"]))
            # the readout shows every slot, length included, because watching
            # that number sit still IS the feedback. Said once at the start
            # it would be gone by now: the first move overwrites that hint.
            if state["drag"].keep_length:
                names += "  |  length held"
            self.hint.setText(names)
        if state["held"] and state["warn"] is None and message is None:
            self.hint.setText(self.hint.text() + self._held_note())

    def _held_note(self):
        """What the hold is costing, in dimensions, as the drag runs."""
        rewrote, broke = self.model.rewrote, self.model.broke
        if not rewrote:
            return "  |  held, nothing re-measured yet"
        shown = ", ".join(f"{q} on {j}" for j, q in rewrote[:3])
        more = "" if len(rewrote) <= 3 else f" and {len(rewrote) - 3} more"
        note = f"  |  re-measuring {shown}{more}"
        if broke:
            note += ("  |  curvature now steps at node "
                     + ", ".join(str(j) for j, _ in broke))
        return note

    def _shape_drag_end(self):
        state, self._shape_drag = self._shape_drag, None
        self.view.set_band(None, None)
        self._live_refresh = False
        if state is None:
            return
        rewrote = list(self.model.rewrote) if state["held"] else []
        broke = list(self.model.broke) if state["held"] else []
        self.model.end_live(keep=state["moved"])
        self.refresh()
        i = state["i"]
        if not state["moved"] or i >= len(self.model.segments):
            self.hint.setText("nothing moved")
            return
        names = ", ".join(
            f"{self.model.segments[i].constraints[k].quantity} = "
            f"{as_text(self.model.segments[i].constraints[k].value)}"
            for k in sorted(state["slots"]))
        if state["drag"].keep_length:
            names += "  |  length held"
        if rewrote:
            # say it plainly: these are numbers the user typed somewhere else,
            # and the gesture has just written over them
            names += ("  |  re-measured " + ", ".join(
                f"{q} on segment {j}" for j, q in rewrote))
            if broke:
                # the one that is more than a number: name the nodes where the
                # curve is no longer G2, because nothing else on screen says so
                names += ("  |  no longer continuous at node "
                          + ", ".join(str(j) for j, _ in broke))
            names += "  (one undo takes it all back)"
        elif state["held"]:
            names += "  |  held, and nothing needed re-measuring"
        self.hint.setText(names)

    def show_menu(self, item, where, scene=None):
        """Right-click: what can be done to whatever is under the cursor.

        The canvas is meant to be where the modelling happens, and a menu is
        the one affordance that costs nothing until it is asked for. Glyphs on
        the curve have to stand somewhere, and among the measurements there is
        nowhere that stays clear.
        """
        if isinstance(item, AddItem):
            return                      # a button has nothing to offer
        if item is not None:
            self._picked(item)          # right-click selects, as left does
        menu = self.build_menu(item, scene)
        if menu is not None:
            menu.exec(where)

    def build_menu(self, item, scene=None):
        """The menu for whatever was clicked, or None if it offers nothing.

        `scene` is where the click landed, in model coordinates. Only the
        split uses it: a cut has a position, and the one the user pointed at
        is a better answer than the middle.
        """
        if isinstance(item, AddItem):
            return None
        menu = QMenu(self)
        mark = isinstance(item, AnnotationItem)
        index = item.segment if mark else getattr(item, "index", None)

        if mark:
            con = self.model.segments[index].constraints[item.slot]
            quantity = con.quantity

            # the same list the panel's dropdown offers, in the same order:
            # one slot, swapped to measure something else
            swaps = self.model.swappable(index, item.slot)
            if len(swaps) > 1:
                change = menu.addMenu("Change dimension")
                for option in swaps:
                    act = change.addAction(option)
                    act.setCheckable(True)
                    act.setChecked(option == quantity)
                    if option != quantity:
                        act.triggered.connect(
                            lambda *_, i=index, s=item.slot, q=option:
                            self._set_quantity(i, s, q))
            else:
                # everything else this type allows is already spoken for
                only = menu.addAction("Change dimension")
                only.setEnabled(False)
            if con.quantity in RADIUS_QUANTITIES:
                # a tick rather than two entries: it is one slot in one of two
                # states, and the tick says which without being read
                mode = menu.addAction("Continuous with previous")
                mode.setCheckable(True)
                mode.setChecked(is_continuous(con, index))
                mode.setEnabled(con.quantity in CONTINUABLE)
                if con.quantity not in CONTINUABLE:
                    mode.setToolTip("continuity at that node belongs to the "
                                    "next segment")
                mode.triggered.connect(
                    lambda on, i=index, s=item.slot:
                    self._set_radius_mode(i, s, on))
            menu.addSeparator()
            # no name needed, as with "Delete segment": the mark you
            # right-clicked is the one the entry is about, and it is selected
            act = menu.addAction("Delete dimension")
            # the last one cannot go: a segment with nothing said about it has
            # no shape to draw. The panel greys its "-" for the same reason
            if len(self.model.segments[index].constraints) <= min(KIND_OF_COUNT):
                act.setEnabled(False)
                act.setToolTip(f"a segment needs at least {min(KIND_OF_COUNT)} "
                               "dimension to have a shape")
            act.triggered.connect(
                lambda *_, i=index, s=item.slot: self._delete_constraint(i, s))
            # and nothing about the segment: the segment has its own menu, a
            # right-click away on the curve itself
            return menu

        if index is None:
            at = len(self.model.segments)
            menu.addAction("Add segment at the end").triggered.connect(
                lambda *_: self._insert_at(at))
        else:
            options = self.model.addable(index)
            if options:
                add = menu.addMenu("Add dimension")
                for option in options:
                    add.addAction(option).triggered.connect(
                        lambda *_, i=index, q=option:
                        self._add_constraint(i, q))
            else:
                # a spiral says all three things already: show why it is grey
                full = menu.addAction("Add dimension")
                full.setEnabled(False)
            menu.addSeparator()

            # the one way of adding a segment in the middle that always
            # works, so it leads the group
            at = (0.5 if scene is None or index >= len(self.model.solved)
                  else self._fraction_at(index, scene))
            # the only way of adding a segment in the middle: inserting one
            # asks the chain to absorb something it was not built around,
            # and a split asks it nothing
            menu.addAction("Split segment here" if scene is not None
                           else "Split segment").triggered.connect(
                lambda *_, i=index, t=at: self._split_segment(i, t))
            menu.addSeparator()
            menu.addAction("Delete segment"
                           ).triggered.connect(
                lambda *_, i=index: self._delete_segment(i))
        return menu

    def _reference_name(self, i, node):
        """How a node reads as a reference, in a sentence."""
        if node == i:
            return "the previous node"
        return f"node {node}"

    # ---- dragging a dimension's reference end -----------------------------

    def _profile_samples(self):
        """The whole profile in viewport pixels, with each point's arc length.

        Cached when a drag starts: the geometry cannot change until it ends.
        """
        xs, ys, ss, covered = [], [], [], 0.0
        for solved in self.model.solved:
            t = np.linspace(0.0, solved.L, 40)
            x, y, _, _ = evaluate(solved.start.x, solved.start.y,
                                  solved.start.theta, solved.k0, solved.k1,
                                  solved.L, t)
            for j in range(len(t)):
                point = self.view.mapFromScene(float(x[j]), float(y[j]))
                xs.append(point.x())
                ys.append(point.y())
                ss.append(covered + float(t[j]))
            covered += solved.L
        return np.array(xs), np.array(ys), np.array(ss)

    def _node_arc_lengths(self):
        out, covered = [0.0], 0.0
        for solved in self.model.solved:
            covered += solved.L
            out.append(covered)
        return out

    def _ref_drag_start(self, item):
        i = item.segment
        nodes = self._node_arc_lengths()
        self._ref_drag = {
            "item": item, "segment": i, "slot": item.slot,
            "valid": list(range(i + 1)), "nodes": nodes,
            "limit": nodes[i],              # cannot pass its own start node
            "samples": self._profile_samples(),
            "candidate": None, "off": False,
        }
        for node in self._ref_drag["valid"]:
            dot = self.node_items[node]
            dot.setRect(-TARGET_PX, -TARGET_PX, 2 * TARGET_PX, 2 * TARGET_PX)
            dot.setBrush(QBrush(TARGET))
        self.hint.setText("drag along the profile; it measures from where you "
                          "let go")
        return True

    def _ref_drag_move(self, view_pos):
        drag = self._ref_drag
        if drag is None:
            return
        xs, ys, ss = drag["samples"]
        squared = (xs - view_pos.x()) ** 2 + (ys - view_pos.y()) ** 2
        nearest = int(np.argmin(squared))
        drag["off"] = math.sqrt(float(squared[nearest])) > OFF_CURVE_PX
        here = min(max(float(ss[nearest]), 0.0), drag["limit"])

        # settle onto a node when close, since that is where it has to end up
        best, best_gap = None, SNAP_PX
        for node in drag["valid"]:
            gap = abs(here - drag["nodes"][node]) / max(self.view.px, 1e-12)
            if gap < best_gap:
                best, best_gap = node, gap
        if best is not None:
            here = drag["nodes"][best]
        drag["candidate"] = best
        drag["where"] = here

        item = drag["item"]
        points, ends = span_geometry(self.model, here, item.span[1], item.side,
                                     item.offset, item.px, item.anchor)
        if points is not None:
            item.prepareGeometryChange()
            item.points, item.ends = points, ends
            item.update()

        for node in drag["valid"]:
            self.node_items[node].setBrush(
                QBrush(SELECTED if node == best else TARGET))
        if drag["off"]:
            self.hint.setText("off the profile -- release to leave it as it was")
        else:
            span = item.span[1] - here
            self.hint.setText(f"length would be {as_text(span)}")

    def _ref_drag_end(self):
        drag, self._ref_drag = self._ref_drag, None
        for dot in self.node_items:                     # back to plain dots
            dot.setRect(-NODE_PX, -NODE_PX, 2 * NODE_PX, 2 * NODE_PX)
        self.update_selection()
        if drag is None or drag["off"]:
            self.rebuild_dimensions()                   # undo the preview
            self.hint.setText("reference unchanged")
            return
        node = drag["candidate"]
        if node is None:                                # nearest valid node
            gaps = [abs(drag["where"] - drag["nodes"][n]) for n in drag["valid"]]
            node = drag["valid"][gaps.index(min(gaps))]
        message = self.model.set_reference_to_node(drag["segment"], drag["slot"],
                                                   node)
        if message:
            self.rebuild_dimensions()
            self.hint.setText(message)
        else:
            self.hint.setText("now measured from "
                              + self._reference_name(drag["segment"], node))

    # ---- dropping a mark's reference on another node ----------------------
    #
    # An angle is taken hold of by its tangent, a cartesian offset by its
    # reference witness line. Both are the line drawn FROM the node being
    # measured from, both can only land on a node, and both re-form without
    # the solver -- so one drag serves them, and each mark says for itself
    # which nodes it could use and how it looks against one.

    def _node_drag_start(self, item):
        valid = item.drop_targets(self.model, self.view.px)
        if not valid:
            self.hint.setText(f"no other node to measure this "
                              f"{item.noun} from")
            return False
        self._node_drag = {"item": item, "segment": item.segment,
                           "slot": item.slot, "valid": valid,
                           "origin": item.ref_node, "candidate": None}
        for node in valid:
            dot = self.node_items[node]
            dot.setRect(-TARGET_PX, -TARGET_PX, 2 * TARGET_PX, 2 * TARGET_PX)
            dot.setBrush(QBrush(TARGET))
        self.hint.setText(f"drop it on a node to measure the {item.noun} "
                          f"from there")
        return True

    def _node_drag_move(self, view_pos):
        drag = self._node_drag
        if drag is None:
            return
        # the cursor is out in open space, not on the curve, so go by plain
        # distance to each node rather than by projecting onto the profile
        best, gap = None, None
        for node in drag["valid"]:
            at = self.view.mapFromScene(self.node_items[node].pos())
            away = math.hypot(at.x() - view_pos.x(), at.y() - view_pos.y())
            if gap is None or away < gap:
                best, gap = node, away
        drag["candidate"] = None if gap > OFF_CURVE_PX else best

        # re-referencing keeps the geometry and re-measures the value, so the
        # preview costs no solve at all -- only the mark is laid out again
        item = drag["item"]
        item.retarget_to(self.model,
                         best if drag["candidate"] is not None else drag["origin"],
                         self.view.px)
        for node in drag["valid"]:
            self.node_items[node].setBrush(
                QBrush(SELECTED if node == drag["candidate"] else TARGET))
        if drag["candidate"] is None:
            self.hint.setText("not near a node -- release to leave it as it was")
        else:
            self.hint.setText(
                f"{item.noun} would be {item.label} from "
                f"{self._reference_name(drag['segment'], best)}")

    def _node_drag_end(self):
        drag, self._node_drag = self._node_drag, None
        for dot in self.node_items:                     # back to plain dots
            dot.setRect(-NODE_PX, -NODE_PX, 2 * NODE_PX, 2 * NODE_PX)
        self.update_selection()
        node = None if drag is None else drag["candidate"]
        if node is None or node == drag["origin"]:
            self.rebuild_dimensions()                   # undo the preview
            self.hint.setText("reference unchanged")
            return
        message = self.model.set_reference_to_node(drag["segment"], drag["slot"],
                                                   node)
        if message:
            self.rebuild_dimensions()
            self.hint.setText(message)
        else:
            self.hint.setText(f"{drag['item'].noun} now measured from "
                              f"{self._reference_name(drag['segment'], node)}")

    def _add_constraint(self, i, quantity):
        was = self.model.segments[i].kind
        message = self.model.add_constraint(i, quantity)
        if message:
            self.hint.setText(message)
            return
        now = self.model.segments[i].kind
        article = "an" if now[:1] in "aeiou" else "a"
        self.hint.setText(f"added {quantity}"
                          + (f" -- the {was} is now {article} {now}"
                             if now != was else ""))

    # ---- dragging a radius onto its node, or off it -----------------------
    #
    # Continuity is not a mode stored beside the radius: it IS the radius
    # being measured from the node the segment begins at. So the gesture is
    # the reference drag again, with one target instead of a row of them --
    # drop the arrow on that node to hand the radius over, pull the "=" off
    # it to take a number back. Unlike the other reference drags this one
    # cannot preview itself: handing the radius over moves the profile, which
    # needs a solve, so the mark follows the cursor only by highlight.

    def _mode_drag_start(self, item):
        node = item.segment            # the node its own segment begins at
        if node >= len(self.node_items):
            return False
        to_continuous = not isinstance(item, ContinuityItem)
        self._mode_drag = {"segment": item.segment, "slot": item.slot,
                           "node": node, "to_continuous": to_continuous,
                           "ready": False}
        dot = self.node_items[node]
        dot.setRect(-TARGET_PX, -TARGET_PX, 2 * TARGET_PX, 2 * TARGET_PX)
        dot.setBrush(QBrush(TARGET))
        self.hint.setText(
            "drop it on the node to take the radius from the previous segment"
            if to_continuous else
            "pull it off the node to turn the radius into a number")
        return True

    def _mode_drag_move(self, view_pos):
        drag = self._mode_drag
        if drag is None:
            return
        at = self.view.mapFromScene(self.node_items[drag["node"]].pos())
        gap = math.hypot(at.x() - view_pos.x(), at.y() - view_pos.y())
        drag["ready"] = (gap <= OFF_CURVE_PX if drag["to_continuous"]
                         else gap > PULL_OFF_PX)
        self.node_items[drag["node"]].setBrush(
            QBrush(SELECTED if drag["ready"] else TARGET))
        if drag["to_continuous"]:
            self.hint.setText(
                "release to take the radius from the previous segment -- "
                "the shape will move to match" if drag["ready"] else
                "too far from the node -- release to leave the radius as it is")
        else:
            self.hint.setText(
                "release to freeze the radius at the value it has now"
                if drag["ready"] else
                "still on the node -- release to leave it continuous")

    def _mode_drag_end(self):
        drag, self._mode_drag = self._mode_drag, None
        for dot in self.node_items:
            dot.setRect(-NODE_PX, -NODE_PX, 2 * NODE_PX, 2 * NODE_PX)
        self.update_selection()
        if drag is None or not drag["ready"]:
            self.hint.setText("radius unchanged")
            return
        self._set_radius_mode(drag["segment"], drag["slot"],
                              drag["to_continuous"])

    def nudge_dimension(self, steps, modifiers=Qt.NoModifier):
        """Arrow keys on the selected dimension, by one step of its own size.

        Shift makes a step ten times as big and Ctrl a tenth, which is the
        usual pair and means tuning never needs the keyboard twice. Returns
        whether the keystroke was taken: with no dimension selected the
        arrows stay what they were, which is scrolling the canvas.
        """
        if self._editor is not None:
            return True        # a value box is open: the keys are its own
        if self.picked_mark is None:
            return False
        i, slot = self.picked_mark
        if i >= len(self.model.segments):
            return False
        scale = 1.0
        if modifiers & Qt.ShiftModifier:
            scale *= 10.0
        if modifiers & Qt.ControlModifier:
            scale /= 10.0

        quantity = self.model.segments[i].constraints[slot].quantity
        message = self.model.nudge(i, slot, steps, scale)
        if message:
            self.hint.setText(message)
            return True
        con = self.model.segments[i].constraints[slot]
        unit = " deg" if quantity == "angle" else ""
        self.hint.setText(f"{quantity} = {as_text(con.value)}{unit}")
        return True

    def _set_quantity(self, i, slot, quantity):
        """Swap what a slot measures. The geometry stays, the value is retaken
        against it, so this never moves the profile."""
        was = self.model.segments[i].constraints[slot].quantity
        message = self.model.set_quantity(i, slot, quantity)
        if message:
            self.hint.setText(message)
            return
        con = self.model.segments[i].constraints[slot]
        reads = ("continuous" if is_continuous(con, i)
                 else "f(...)" if callable(con.value)
                 else as_text(con.value))
        self.hint.setText(f"{was} is now {quantity} = {reads}")

    def _set_radius_mode(self, i, slot, continuous):
        """Switch a radius slot, and say which way it went and what it cost."""
        message = self.model.set_radius_mode(i, slot, continuous)
        if message:
            self.hint.setText(message)
            return
        con = self.model.segments[i].constraints[slot]
        if continuous:
            self.hint.setText("radius now continuous with the previous "
                              "segment -- the shape moved to match")
        else:
            self.hint.setText(f"radius fixed at {as_text(con.value)}")

    def _delete_constraint(self, i, slot):
        quantity = self.model.segments[i].constraints[slot].quantity
        was = self.model.segments[i].kind
        message = self.model.remove_constraint(i, slot)
        if message:
            self.hint.setText(message)
            return
        self.picked_mark = None        # the slots have shuffled under it
        now = self.model.segments[i].kind
        article = "an" if now[:1] in "aeiou" else "a"
        self.hint.setText(f"removed {quantity}"
                          + (f" -- the {was} is now {article} {now}"
                             if now != was else ""))

    def edit_dimension(self, item):
        """Open a value box on a dimension label."""
        if not item.editable:
            if isinstance(item, ContinuityItem):
                # typing a number IS the act of making it a value, so do that
                # instead of saying where to go and doing nothing. The radius
                # freezes at what it has now, so the box opens on the number
                # that was already on screen and nothing has moved.
                i, slot = item.segment, item.slot
                message = self.model.set_radius_mode(i, slot, False)
                if message:
                    self.hint.setText(message)
                    return
                fresh = next((it for j, it in self.dim_items
                              if j == i and isinstance(it, RadiusItem)
                              and it.slot == slot and it.editable), None)
                if fresh is None:
                    self.hint.setText("radius is a value now")
                    return
                self._picked(fresh)
                self.edit_dimension(fresh)
                return
            else:
                self.hint.setText("this one is worked out by a function, so "
                                  "there is no number here to edit")
            return
        self._close_editor()
        index, slot = item.segment, item.slot
        quantity = self.model.segments[index].constraints[slot].quantity
        edit = InlineEdit(self.view.viewport(),
                          lambda: self._commit_dimension(index, slot),
                          self._close_editor, quantity)
        edit.setText(as_text(item.value))
        edit.setAlignment(Qt.AlignCenter)
        # on the window before it is placed: _place_editor works on the open
        # box, and this IS the open box from here on
        self._editor, self._editor_at = edit, (index, slot, quantity)
        self._place_editor(item)
        edit.selectAll()
        edit.show()
        edit.setFocus()
        self.hint.setText(f"enter a value for {quantity}, arrows to step it, "
                          f"Esc to cancel")

    def _place_editor(self, item=None):
        """Put the open value box back over its label.

        The canvas can move under it -- a wheel zooms, a middle drag pans --
        and a box left where it was opened would be floating over the wrong
        part of the drawing. Rather than freeze the view while someone is
        typing, the box follows its mark.

        It cannot hold on to the mark itself: a zoom rebuilds every
        annotation, because they are laid out in pixels, so the item it was
        opened on is gone by then. It holds the slot instead and looks the
        mark up again. If that mark has gone for good, so has the thing being
        edited, and the box goes with it.
        """
        if self._editor is None or self._editor_at is None:
            return
        index, slot, quantity = self._editor_at
        # the slot has to still hold what the box was opened on. Deleting a
        # dimension shuffles the ones after it down, so the slot can survive
        # while meaning something else entirely, and a box left open over it
        # would write a length into what is now an angle
        segments = self.model.segments
        if (index >= len(segments) or slot >= len(segments[index].constraints)
                or segments[index].constraints[slot].quantity != quantity):
            self._close_editor()
            return
        if item is None:
            item = next((it for i, it in self.dim_items
                         if i == index and getattr(it, "slot", None) == slot
                         and hasattr(it, "label_rect")), None)
            if item is None:
                self._close_editor()
                return
        box = item.label_rect()
        origin = self.view.mapFromScene(item.pos())
        rect = QRectF(origin.x() + box.x(), origin.y() + box.y(),
                      box.width(), box.height()).adjusted(-16, -4, 16, 4)
        self._editor.setGeometry(rect.toRect())

    def _close_editor(self):
        self._editor_at = None
        editor, self._editor = self._editor, None
        if editor is not None:
            editor.setParent(None)
            editor.deleteLater()

    def _commit_dimension(self, index, slot):
        if self._editor is None:
            return
        text = self._editor.text()
        self._close_editor()
        try:
            value = float(text.replace(",", "."))
        except ValueError:
            self.hint.setText(f"{text!r} is not a number")
            return
        quantity = self.model.segments[index].constraints[slot].quantity
        message = self.model.set_value(index, slot, value)
        self.hint.setText(message or f"{quantity} set to {as_text(value)}")

    def _picked(self, item):
        """A click on the canvas: the "+", a measurement, a segment, or air."""
        if isinstance(item, AddItem):
            self.view.setFocus()
            self._insert_at(len(self.model.segments))   # it means "at the end"
            return
        mark = isinstance(item, AnnotationItem)
        was = self.picked_mark
        self.picked_mark = (item.segment, item.slot) if mark else None
        if self.picked_mark != was:
            # a run of arrow-key nudges belongs to one dimension while it
            # stays selected; picking another one ends it
            self.model.end_nudge_run()
        if item is None:
            self.table.clearSelection()
        else:
            # a measurement selects its segment too, so the panel shows the
            # slot the canvas is pointing at
            self.table.selectRow(item.segment if mark else item.index)
        self.apply_filter()
        if mark:
            quantity = self.model.segments[item.segment].constraints[item.slot]
            self.hint.setText(f"{quantity.quantity} selected -- Delete removes "
                              f"it, which makes the segment a plainer type")
        self.view.setFocus()

    @property
    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def hint_message(self, text):
        self.hint.setText(text)

    def _selection_changed(self):
        self.delete_button.setEnabled(self.selected is not None)
        self.update_selection()
        self.inspector.set_index(self.selected)

    # ---- rendering --------------------------------------------------------

    def _bounds(self):
        pts = [(self.model.start.x, self.model.start.y)]
        for s in self.model.solved:
            ss = np.linspace(0, s.L, 48)
            x, y, _, _ = evaluate(s.start.x, s.start.y, s.start.theta,
                                  s.k0, s.k1, s.L, ss)
            pts.extend(zip(x, y))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def refresh(self):
        if self._live_refresh:
            # mid-drag: only the drawing has to keep up. Rebuilding the table
            # and the inspector on every mouse move costs more than the solve.
            self.rebuild_scene()
            self.update_selection()
            return
        self.refresh_table()
        self.rebuild_scene()
        self.update_selection()
        self.inspector.set_index(self.selected)
        self.delete_button.setEnabled(self.selected is not None)
        self.undo_button.setEnabled(self.model.can_undo)
        self.redo_button.setEnabled(self.model.can_redo)

    def refresh_table(self):
        keep = self.selected
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.model.segments))
        for i, seg in enumerate(self.model.segments):
            for col, value in enumerate((str(i), seg.kind)):
                self.table.setItem(i, col, QTableWidgetItem(value))
        self.table.blockSignals(False)
        if keep is not None and keep < self.table.rowCount():
            self.table.selectRow(keep)

    def rebuild_scene(self):
        """Recreate the items. Only on a model change -- never on selection,
        which would delete the very item whose click is being handled."""
        self.scene.clear()
        self.comb_items = []        # scene.clear() has already taken these
        self.seg_items = []
        self.node_items = []
        self.turn_items = []
        self.dim_items = []

        for i, s in enumerate(self.model.solved):
            # one point every few pixels of its drawn length, within reason
            n = int(round(s.L / self.view.px / CURVE_PX_PER_SAMPLE))
            ss = np.linspace(0, s.L, max(MIN_CURVE_PTS, min(n, MAX_CURVE_PTS)))
            x, y, _, _ = evaluate(s.start.x, s.start.y, s.start.theta,
                                  s.k0, s.k1, s.L, ss)
            path = QPainterPath(QPointF(x[0], y[0]))
            for j in range(1, len(ss)):
                path.lineTo(x[j], y[j])
            item = SegmentItem(path, i)
            self.scene.addItem(item)
            self.seg_items.append(item)

        nodes = [(self.model.start.x, self.model.start.y)]
        nodes += [(s.end.x, s.end.y) for s in self.model.solved]
        for k, (nx, ny) in enumerate(nodes):
            dot = NodeItem(k)
            dot.setPos(nx, ny)
            self.scene.addItem(dot)
            self.node_items.append(dot)

        # a lever on every node whose segment has a number to spare for the
        # direction. Which of them is shown is a matter of selection, done in
        # update_selection(); building them all keeps that to a flag.
        for i, s in enumerate(self.model.solved):
            if len(free_slots(self.model.segments[i], i)) < 3:
                continue
            handle = TurnHandleItem(i + 1, i)
            handle.setPos(s.end.x, s.end.y)
            handle.aim(s.end.theta)
            handle.setVisible(False)
            self.scene.addItem(handle)
            self.turn_items.append(handle)

        self.add_item = AddItem()
        self.scene.addItem(self.add_item)
        self.place_add_button()

        self.rebuild_comb()
        self.rebuild_dimensions()

    def _rescaled(self):
        """A zoom: everything laid out in pixels has to be laid out again."""
        self.rebuild_comb()
        self.rebuild_dimensions()

    def rebuild_comb(self):
        """The curvature comb, if it is switched on. Cheap enough to redo."""
        for item in self.comb_items:
            self.scene.removeItem(item)
        self.comb_items = []
        if not self.comb.shows():
            return
        for item in comb_items(self.model.solved, self.view.px):
            self.scene.addItem(item)
            self.comb_items.append(item)

    def rebuild_dimensions(self):
        """Dimensions only -- they are laid out in pixels, so a zoom moves them."""
        for _, item in self.dim_items:
            self.scene.removeItem(item)
        self.dim_items = []
        for index, item in annotation_items(self.model, self.view.px):
            self.scene.addItem(item)
            self.dim_items.append((index, item))
        self.apply_filter()
        self._place_editor()        # a zoom moved the mark it sits on

    def apply_filter(self):
        """Who gets drawn: everything of a checked kind, plus whatever belongs
        to the selected segment.

        Mid-drag the highlight means something narrower: not "this segment"
        but "these are the numbers your drag is writing". A segment's other
        constraints stay drawn and stay plain, which is how you can see that
        a continuous radius is being held rather than spent.
        """
        sel = self.selected
        drag = self._shape_drag
        if self.picked_mark is not None and self.picked_mark[0] != sel:
            self.picked_mark = None        # the selection moved on
        for index, item in self.dim_items:
            if drag is None:
                item.selected = index == sel
            else:
                item.selected = (index == drag["i"]
                                 and item.slot in drag["slots"])
            item.picked = (index, item.slot) == self.picked_mark
            item.setVisible(self.filters.shows(item.category) or index == sel)
            item.update()

    def place_add_button(self):
        """Keep the "+" at the end of the profile, pointing the way on."""
        if self.add_item is None:
            return
        # with nothing yet, it waits at the start, where the profile begins
        state = self.model.solved[-1].end if self.model.solved else self.model.start
        # both want the tangent ahead of the last node: where a lever is out
        # there too, the "+" goes beyond it rather than on top of it
        last = len(self.model.solved) - 1
        shared = any(h.segment == last and h.isVisible() for h in self.turn_items)
        ahead = PLUS_CLEAR_PX if shared else PLUS_AHEAD_PX
        self.add_item.prepareGeometryChange()
        self.add_item.offset = QPointF(math.cos(state.theta) * ahead,
                                       -math.sin(state.theta) * ahead)
        self.add_item.setPos(state.x, state.y)
        self.add_item.update()

    def update_selection(self):
        """Restyle existing items -- cheap, and safe during a click."""
        sel = self.selected
        drag = self._shape_drag
        warn = drag["warn"] if drag else None
        # everything a held drag is carrying along. Dashed and nothing else:
        # it is still the profile, and still exactly the shape it was, so it
        # keeps the curve's own colour -- what the dash says is that this
        # part is being moved rather than reshaped
        held = (range(drag["i"] + 1, drag["i"] + 1 + drag["held"])
                if drag and drag["held"] else ())
        for i, item in enumerate(self.seg_items):
            pen = QPen(WARN if i == warn else SEGMENT)
            pen.setCosmetic(True)
            pen.setWidthF(4.5 if i == sel else 2.4)
            pen.setCapStyle(Qt.RoundCap)
            if i in held:
                pen.setDashPattern([6.0, 3.0])
            item.setPen(pen)
            item.setZValue(2 if i == sel else 1)
        for k, dot in enumerate(self.node_items):
            on_sel = sel is not None and k in (sel, sel + 1)
            dot.setBrush(QBrush(SELECTED if on_sel else NODE))
        # one lever at a time: the selected segment's. All of them at once
        # would be as much clutter as all the measurements at once.
        for handle in self.turn_items:
            handle.setVisible(handle.segment == sel)
        self.apply_filter()
        for _, item in self.dim_items:
            item.update()
        self.place_add_button()

    def _cursor(self, x, y, px):
        self.coords.setText(f"x {x:8.2f}   y {y:8.2f}      {1 / px:.2f} px/unit")


DEMO = [
    # 0: the fade. 'length' needs no reference: on its own it means this
    # segment's own length
    Segment([Constraint("length", 12.0)]),
    # 1: continuous where it begins (radius 0 at node 1), and reaching out to
    # x = 38 in world coordinates
    Segment([Constraint("radius_start", 0.0, 1),
             Constraint("radius_end", 45.0),
             Constraint("x", 38.0)]),
    # 2: an arc, turning 20 degrees from where it begins
    Segment([Constraint("radius", 0.0, 2),
             Constraint("angle", 20.0, 2)]),
    # 3: measured from node 2, a node it neither begins at nor the datum --
    # the kind of reference the tangent drag is for
    Segment([Constraint("radius_start", 0.0, 3),
             Constraint("radius_end", -60.0),
             Constraint("angle", 25.0, 2)]),
    # an overall length and a tip height, which between them fix the tip and
    # leave the radius to fall out of them
    Segment([Constraint("length", 100.0, 0),
             Constraint("y", 44.0)]),
]


def load_demo(model):
    """The --demo profile: something to look at, rather than empty canvas.

    Between them these cover all three segment types, every quantity there is,
    radii both as a value and continuous, and references of all three kinds:
    the previous node, a named one and the start.
    """
    for segment in DEMO:
        message = model.append(segment)
        if message:                            # never expected, but say so
            print(message)
            return


def main(argv):
    # before anything else: frozen and windowed there is no stderr, so an
    # unhandled exception would close the window without a word
    crashlog.install()
    app = QApplication(argv)
    win = EditorWindow()
    if "--demo" in argv:
        load_demo(win.model)
        win.table.clearSelection()
    if "--shot" in argv:                       # render once, no event loop
        path = argv[argv.index("--shot") + 1]
        win.show()
        app.processEvents()
        win.view.fit(win._bounds())
        app.processEvents()
        img = QImage(win.size(), QImage.Format_ARGB32)
        win.render(img)
        img.save(path)
        print(f"wrote {path}")
        return 0
    win.show()
    # after show, so the viewport has its real size to fit into
    QTimer.singleShot(0, lambda: win.view.fit(win._bounds()))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
