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

    python editor.py                 open the window on a small demo profile
    python editor.py --empty         open it on a blank canvas instead
    python editor.py --shot out.png  render once and exit (for screenshots)
"""

import math
import sys

import numpy as np
from PySide6.QtCore import QModelIndex, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QKeySequence,
                           QPainter, QPainterPath, QPainterPathStroker,
                           QPen, QShortcut)
from PySide6.QtWidgets import (QApplication, QGraphicsEllipseItem,
                               QGraphicsPathItem, QGraphicsScene, QGraphicsView,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMainWindow, QPushButton, QSplitter,
                               QCheckBox, QFrame, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from constraints import PREV, START, Constraint, Segment
from dimensions import (AngleItem, AnnotationItem, ContinuityItem, LengthItem,
                        PositionItem, annotation_items, span_geometry)
from inspector import SegmentInspector
from model import KINDS, ProfileModel, describe
from profile import evaluate

BG = QColor("#fbfbfd")
GRID = QColor("#e3e6ec")
GRID_COARSE = QColor("#cdd3dd")
AXIS = QColor("#9aa3b2")
NODE = QColor("#2b3445")
SELECTED = QColor("#111827")

SEGMENT = QColor("#2f7fd4")          # the profile; selection shows as width alone

PX_PER_GRID = 48          # aim for roughly this many pixels between grid lines
START_SCALE = 8.0         # pixels per model unit on opening
NODE_PX = 4.0             # node dot radius, in pixels, at any zoom
TARGET_PX = 7.0           # ... and while it is a drop target for a reference
TARGET = QColor("#2f7fd4")
SNAP_PX = 26.0            # how close a drop has to be to settle on a node
DRAG_SLOP_PX = 4.0        # a press that moves less than this is a click
OFF_CURVE_PX = 110.0      # further than this from the profile abandons the drag
MIN_SPAN = 0.05           # a segment may not be dragged away to nothing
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
    """A value box placed over the canvas, on top of a dimension label."""

    def __init__(self, parent, on_commit, on_cancel):
        super().__init__(parent)
        self._on_commit, self._on_cancel = on_commit, on_cancel
        self.returnPressed.connect(on_commit)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self._on_cancel()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self._on_cancel()          # clicking away abandons the edit


class FilterBar(QFrame):
    """The "Show ..." switches, sitting over the top-left of the canvas.

    Unchecked, a kind of constraint is drawn only for the selected segment --
    everything at once is more than anyone can read. Checked, it is drawn for
    the whole profile.
    """

    KINDS = (("radius", "Show radius", True),
             ("length", "Show length", True),
             ("angle", "Show angles", True),
             ("position", "Show positions", True))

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
        self.boxes = {}
        for key, text, ready in self.KINDS:
            box = QCheckBox(text, self)
            box.setFont(font)
            box.setEnabled(ready)
            if not ready:
                box.setToolTip("nothing drawn for these yet")
            box.toggled.connect(on_change)
            layout.addWidget(box)
            self.boxes[key] = box
        self.adjustSize()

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
                 on_edit=None, on_handle=None):
        super().__init__(scene)
        self._pan = None
        self._on_cursor = on_cursor
        self._on_pick = on_pick
        self._on_scale = on_scale
        self._on_edit = on_edit
        self._on_handle = on_handle       # (phase, item, view_pos)
        self._dragging = False
        self._armed = None                # (item, where) pressed, not yet moved
        self.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(BG)
        self.setMouseTracking(True)
        self.scale(START_SCALE, -START_SCALE)     # model y points up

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
        if event.button() == Qt.LeftButton and self._on_handle is not None:
            # scan them all: at a shared node two dimensions overlap, and only
            # one of them has a handle under the cursor
            for item in self.items(event.position().toPoint()):
                if not isinstance(item, AnnotationItem):
                    continue
                local = self.item_local(item, event.position())
                if local is None or not item.grab_at(local):
                    continue
                # armed, not started: a press that never moves is a CLICK, and
                # a click still has to select. An angle mark is grabbed by its
                # whole tangent, which is long and lies over the profile, so
                # starting here would swallow every click along its length.
                self._armed = (item, event.position())
                event.accept()
                return
        if event.button() == Qt.LeftButton and self._on_pick is not None:
            # topmost SegmentItem under the cursor; node dots sit above the
            # curves, so pick by type rather than taking items()[0]
            index = None
            for item in self.items(event.position().toPoint()):
                if isinstance(item, SegmentItem):
                    index = item.index
                    break
                if isinstance(item, AnnotationItem):
                    index = item.segment
                    break
            self._on_pick(index)          # None clears the selection
            event.accept()
            return
        super().mousePressEvent(event)

    def item_local(self, item, view_pos):
        """A viewport point in an item's own coordinates.

        mapFromScene is wrong for items that ignore transformations -- their
        local axes are device pixels -- so go through the device transform.
        """
        transform, ok = item.deviceTransform(self.viewportTransform()).inverted()
        return transform.map(QPointF(view_pos)) if ok else None

    def mouseMoveEvent(self, event):
        if self._armed is not None:
            item, where = self._armed
            if (event.position() - where).manhattanLength() < DRAG_SLOP_PX:
                event.accept()
                return
            self._armed = None
            if self._on_handle("press", item, where):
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

    def mouseReleaseEvent(self, event):
        if self._armed is not None and event.button() == Qt.LeftButton:
            item, self._armed = self._armed[0], None
            if self._on_pick is not None:       # it was a click after all
                self._on_pick(item.segment)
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

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Home:
            self.fit()
            return
        super().keyPressEvent(event)

    def fit(self, rect=None):
        """Fit `rect` (model coords), keeping the y flip and equal scale."""
        if rect is None or rect.isEmpty():
            self.resetTransform()
            self.scale(START_SCALE, -START_SCALE)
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
        self.setWindowTitle("Profile editor -- prototype")
        self.resize(1250, 740)
        self.model = ProfileModel()
        self.model.subscribe(self.refresh)

        self.scene = QGraphicsScene(self)
        self.scene.setSceneRect(QRectF(-5000, -5000, 10000, 10000))
        self.view = ProfileView(self.scene, on_cursor=self._cursor,
                                on_pick=self._picked,
                                on_scale=self.rebuild_dimensions,
                                on_edit=self.edit_dimension,
                                on_handle=self.handle_drag)
        # parented to the view, not its viewport: the viewport repaints the
        # scene over anything placed inside it
        self.filters = FilterBar(self.view, self.apply_filter)
        self.filters.move(12, 12)
        self.filters.raise_()
        self.seg_items = []
        self.node_items = []
        self.dim_items = []
        self._editor = None
        self._ref_drag = None
        self._len_drag = None
        self._node_drag = None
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

        self.view.fit()
        self.refresh()

    # ---- the panel --------------------------------------------------------

    def _panel(self):
        box = QWidget(self)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 8, 8, 8)

        self.where = QLabel("", box)
        self.where.setWordWrap(True)
        f = QFont()
        f.setPointSize(9)
        self.where.setFont(f)

        self.table = SegmentTable(0, 4, box)
        self.table.setHorizontalHeaderLabels(["#", "name", "type", "constraints"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        h.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        h.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        h.setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._selection_changed)

        buttons = QHBoxLayout()
        for kind in KINDS:
            b = QPushButton(f"+ {kind}", box)
            b.clicked.connect(lambda _=False, k=kind: self._add(k))
            buttons.addWidget(b)

        tail = QHBoxLayout()
        self.undo_button = QPushButton("Undo", box)
        self.undo_button.clicked.connect(self._undo)
        self.redo_button = QPushButton("Redo", box)
        self.redo_button.clicked.connect(self._redo)
        self.delete_button = QPushButton("Delete", box)
        self.delete_button.clicked.connect(self._delete)
        tail.addWidget(self.delete_button)
        tail.addStretch(1)
        tail.addWidget(self.undo_button)
        tail.addWidget(self.redo_button)

        self.inspector = SegmentInspector(self.model, self.hint_message, box)

        lay.addWidget(self.table, 1)
        lay.addWidget(self.inspector)
        lay.addWidget(self.where)
        lay.addLayout(buttons)
        lay.addLayout(tail)
        return box

    # ---- edits ------------------------------------------------------------

    @property
    def insert_at(self):
        """Insert after the selected segment; append when nothing is selected."""
        sel = self.selected
        return len(self.model.segments) if sel is None else sel + 1

    def _add(self, kind):
        was_empty = not self.model.segments
        at = self.insert_at
        err = self.model.insert(at, self.model.default_segment(kind, at))
        if err:
            self.hint.setText(err)
            return
        self.hint.setText(f"inserted {kind} at position {at}")
        self.table.selectRow(at)
        if was_empty:
            self.view.fit(self._bounds())

    def _delete(self):
        i = self.selected
        if i is None:
            self.hint.setText("select a segment to delete")
            return
        name = self.model.segments[i].name or f"#{i}"
        message = self.model.delete(i)
        if message:
            self.hint.setText(message)
            return
        note = self.model.note
        self.hint.setText(f"deleted '{name}'" + (f" -- {note}" if note else ""))
        if self.model.segments:                 # keep a neighbour selected
            self.table.selectRow(min(i, len(self.model.segments) - 1))

    def _undo(self):
        self.hint.setText("undone" if self.model.undo() else "nothing to undo")

    def _redo(self):
        self.hint.setText("redone" if self.model.redo() else "nothing to redo")

    # ---- dragging a dimension's reference end -----------------------------

    def handle_drag(self, phase, item, view_pos):
        if phase == "press":
            local = self.view.item_local(item, view_pos)
            which = item.grab_at(local) if local is not None else None
            if which == "length":
                return self._len_drag_start(item, view_pos)
            if which == "reference":
                # one gesture, two meanings: a length measures from a place
                # anywhere ALONG the curve, so it slides; an angle or a
                # cartesian offset only ever from a node, so it hops
                if isinstance(item, (AngleItem, PositionItem)):
                    return self._node_drag_start(item)
                return self._ref_drag_start(item)
            return False
        if self._len_drag is not None:
            move, end = self._len_drag_move, self._len_drag_end
        elif self._node_drag is not None:
            move, end = self._node_drag_move, self._node_drag_end
        else:
            move, end = self._ref_drag_move, self._ref_drag_end
        if phase == "move":
            move(view_pos)
        else:
            end()
        return True

    def _reference_name(self, i, node):
        """How a node reads as a reference, in a sentence."""
        if node == 0:
            return "the start"
        if node == i:
            return "the previous node"
        name = self.model.segments[node - 1].name
        return f"'{name}'" if name else "that node"

    # ---- dragging the far end, which changes the length -------------------

    def _project(self, view_pos):
        """(arc length, pixel distance) of the profile point nearest a cursor.

        Past the end of the profile the arc length is carried on along the end
        tangent. Without that, lengthening the LAST segment is impossible: the
        nearest point pins to the tip, so the span never grows and the curve
        never catches up with the cursor. Shortening always worked because
        there is curve behind the tip to project onto.
        """
        xs, ys, ss = self._profile_samples()
        squared = (xs - view_pos.x()) ** 2 + (ys - view_pos.y()) ** 2
        nearest = int(np.argmin(squared))
        where, distance = float(ss[nearest]), math.sqrt(float(squared[nearest]))
        if nearest == len(xs) - 1 and len(xs) > 1:
            tx, ty = xs[-1] - xs[-2], ys[-1] - ys[-2]
            span = math.hypot(tx, ty)
            if span > 1e-9:
                ux, uy = tx / span, ty / span
                dx, dy = view_pos.x() - xs[-1], view_pos.y() - ys[-1]
                beyond = dx * ux + dy * uy
                if beyond > 0.0:
                    where += beyond * self.view.px      # pixels -> model units
                    distance = abs(dx * -uy + dy * ux)  # only the sideways part
        return where, distance

    def _len_drag_start(self, item, view_pos):
        nodes = self._node_arc_lengths()
        i, slot = item.segment, item.slot
        reference = item.span[0]
        self._len_drag = {
            "segment": i, "slot": slot, "reference": reference,
            # the span can shrink to the segment's own start node, no further
            "floor": nodes[i] - reference + MIN_SPAN,
            "applied": False,
        }
        self.model.begin_live()
        self._live_refresh = True
        self.hint.setText("drag along the profile to set the length")
        return True

    def _len_drag_move(self, view_pos):
        drag = self._len_drag
        if drag is None:
            return
        # projected on the LIVE profile, so the handle keeps up with the curve
        where, distance = self._project(view_pos)
        if distance > OFF_CURVE_PX:
            self.hint.setText("off the profile -- release to leave it as it was")
            drag["off"] = True
            return
        drag["off"] = False
        span = max(where - drag["reference"], drag["floor"])
        if self.model.live_value(drag["segment"], drag["slot"], span):
            drag["applied"] = True
            self.hint.setText(f"length {span:.4g}")
        else:
            self.hint.setText(f"length {span:.4g} does not solve")

    def _len_drag_end(self):
        drag, self._len_drag = self._len_drag, None
        keep = bool(drag and drag.get("applied") and not drag.get("off"))
        self._live_refresh = False            # the last notify brings it all back
        self.model.end_live(keep)
        value = self.model.segments[drag["segment"]].constraints[drag["slot"]].value
        self.hint.setText(f"length set to {float(value):.4g}" if keep
                          else "length unchanged")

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
            self.hint.setText(f"length would be {span:.4g}")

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

    def edit_dimension(self, item):
        """Open a value box on a dimension label."""
        if not item.editable:
            if isinstance(item, ContinuityItem):
                self.hint.setText("'=' marks a radius continuous with the "
                                  "previous segment -- switch it to a value in "
                                  "the panel to type one")
            else:
                self.hint.setText("this one is worked out by a function, so "
                                  "there is no number here to edit")
            return
        self._close_editor()
        index, slot = item.segment, item.slot
        box = item.label_rect()
        origin = self.view.mapFromScene(item.pos())
        rect = QRectF(origin.x() + box.x(), origin.y() + box.y(),
                      box.width(), box.height()).adjusted(-16, -4, 16, 4)
        edit = InlineEdit(self.view.viewport(),
                          lambda: self._commit_dimension(index, slot),
                          self._close_editor)
        edit.setText(f"{item.value:g}")
        edit.setAlignment(Qt.AlignCenter)
        edit.setGeometry(rect.toRect())
        edit.selectAll()
        edit.show()
        edit.setFocus()
        self._editor = edit
        self.hint.setText(f"enter a value for "
                          f"{self.model.segments[index].constraints[slot].quantity}"
                          ", Esc to cancel")

    def _close_editor(self):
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
        self.hint.setText(message or f"{quantity} set to {value:g}")

    def _picked(self, index):
        """A click on the canvas: select that segment's row, or clear."""
        if index is None:
            self.table.clearSelection()
        else:
            self.table.selectRow(index)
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
        self._update_where()

    def _update_where(self):
        i = self.selected
        if i is None:
            self.where.setText("Nothing selected -- a new segment is appended at "
                               "the end.")
        else:
            name = self.model.segments[i].name or f"#{i}"
            self.where.setText(f"A new segment is inserted after '{name}', "
                               f"at position {i + 1}.")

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
        self._update_where()
        self.delete_button.setEnabled(self.selected is not None)
        self.undo_button.setEnabled(self.model.can_undo)
        self.redo_button.setEnabled(self.model.can_redo)

    def refresh_table(self):
        keep = self.selected
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.model.segments))
        for i, seg in enumerate(self.model.segments):
            text = ",  ".join(describe(c) for c in seg.constraints)
            for col, value in enumerate((str(i), seg.name, seg.kind, text)):
                item = QTableWidgetItem(value)
                if col == 3:
                    item.setToolTip(text)
                self.table.setItem(i, col, item)
        self.table.blockSignals(False)
        if keep is not None and keep < self.table.rowCount():
            self.table.selectRow(keep)

    def rebuild_scene(self):
        """Recreate the items. Only on a model change -- never on selection,
        which would delete the very item whose click is being handled."""
        self.scene.clear()
        self.seg_items = []
        self.node_items = []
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
        for nx, ny in nodes:
            dot = QGraphicsEllipseItem(-NODE_PX, -NODE_PX, 2 * NODE_PX, 2 * NODE_PX)
            dot.setPos(nx, ny)
            # constant screen size, and immune to the y flip
            dot.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations, True)
            dot.setPen(QPen(Qt.white, 1.2))
            dot.setZValue(5)
            self.scene.addItem(dot)
            self.node_items.append(dot)

        self.rebuild_dimensions()

    def rebuild_dimensions(self):
        """Dimensions only -- they are laid out in pixels, so a zoom moves them."""
        for _, item in self.dim_items:
            self.scene.removeItem(item)
        self.dim_items = []
        for index, item in annotation_items(self.model, self.view.px):
            self.scene.addItem(item)
            self.dim_items.append((index, item))
        self.apply_filter()

    def apply_filter(self):
        """Who gets drawn: everything of a checked kind, plus whatever belongs
        to the selected segment."""
        sel = self.selected
        for index, item in self.dim_items:
            item.selected = index == sel
            item.setVisible(self.filters.shows(item.category) or index == sel)

    def update_selection(self):
        """Restyle existing items -- cheap, and safe during a click."""
        sel = self.selected
        for i, item in enumerate(self.seg_items):
            pen = QPen(SEGMENT)
            pen.setCosmetic(True)
            pen.setWidthF(4.5 if i == sel else 2.4)
            pen.setCapStyle(Qt.RoundCap)
            item.setPen(pen)
            item.setZValue(2 if i == sel else 1)
        for k, dot in enumerate(self.node_items):
            on_sel = sel is not None and k in (sel, sel + 1)
            dot.setBrush(QBrush(SELECTED if on_sel else NODE))
        self.apply_filter()
        for _, item in self.dim_items:
            item.update()

    def _cursor(self, x, y, px):
        self.coords.setText(f"x {x:8.2f}   y {y:8.2f}      {1 / px:.2f} px/unit")


DEMO = [
    Segment("line", [Constraint("length", 12.0)], name="fade"),
    # how far out the working section reaches, in world x
    Segment("spiral", [Constraint("radius_start", 0.0, PREV),
                       Constraint("radius_end", 45.0),
                       Constraint("x", 38.0)], name="working"),
    # an angle against a named node a segment back
    Segment("arc", [Constraint("radius", 0.0, PREV),
                    Constraint("angle", 20.0, "working")], name="hold"),
    # an absolute heading: an angle against the start
    Segment("spiral", [Constraint("radius_start", 0.0, PREV),
                       Constraint("radius_end", -60.0),
                       Constraint("angle", 42.0)], name="reflex"),
    # an overall length and a tip height, which between them fix the tip and
    # leave the radius to fall out of them
    Segment("arc", [Constraint("length", 100.0, START),
                    Constraint("y", 44.0)], name="tip"),
]


def load_demo(model):
    """Open with something to look at, rather than an empty canvas.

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
    app = QApplication(argv)
    win = EditorWindow()
    if "--empty" not in argv:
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
