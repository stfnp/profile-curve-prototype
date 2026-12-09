#!/usr/bin/env python3
"""
inspector.py -- the editing form for one segment.

A segment has a fixed number of slots -- line 1, arc 2, spiral 3 -- so there is
no adding or removing of constraints, only changing what each slot measures,
which node it measures against, and its value. The form is therefore a fixed
little grid, never a list with +/- buttons.

What can be known statically is prevented rather than reported: a quantity the
type does not have, or one already used by another slot, is not offered; the
reference list holds only nodes that come earlier in the chain, so a forward
reference cannot be picked. What cannot be known statically -- dependent
constraint sets, values out of reach, a downstream anchor that breaks -- goes
through the model's transactional commit and comes back as a message.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QComboBox, QDoubleSpinBox,
                               QGridLayout, QLabel, QLineEdit, QPushButton,
                               QSizePolicy, QWidget)

from constraints import (CONTINUABLE, DECIMALS, KIND_OF_COUNT, QUANTITIES,
                         RADIUS_QUANTITIES, as_text, is_continuous, measure)
from model import NUDGE_STEP


class ValueBox(QDoubleSpinBox):
    """A value with arrows, stepping exactly as the arrow keys on the canvas.

    The arrows do not change the box. They ask the model to nudge the slot,
    and the box shows whatever the model then holds -- so a step that will
    not solve is refused with a message instead of leaving a number on screen
    that the profile does not have. It also means the two ways of stepping a
    value are one piece of code: same step per quantity, same run-merged undo,
    same guard against writing a radius of 0 where that would read as a join.

    singleStep is only what the widget would do on its own; the real step
    comes from model.stepped, which moves a radius by curvature rather than
    by the number on screen.
    """

    def __init__(self, on_step, on_typed, step):
        super().__init__()
        self.setRange(-1e9, 1e9)
        self.setDecimals(DECIMALS)
        self.setSingleStep(step)
        self.setKeyboardTracking(False)     # commit on Enter, not per digit
        self.setAlignment(Qt.AlignRight)
        self._on_step = on_step
        self.editingFinished.connect(lambda: on_typed(self.value()))

    def textFromValue(self, value):
        # the one formatter, shared with the canvas so a value cannot read
        # one way in the panel and another on the drawing
        return as_text(value)

    def stepBy(self, steps):
        scale = 1.0
        keys = QApplication.keyboardModifiers()
        if keys & Qt.ShiftModifier:
            scale *= 10.0
        if keys & Qt.ControlModifier:
            scale /= 10.0
        self._on_step(steps, scale)

UNITS = {"angle": "deg", "length": "", "x": "", "y": "",
         "radius": "radius, 0 = straight",
         "radius_start": "radius, 0 = straight",
         "radius_end": "radius, 0 = straight"}


def reference_options(segments, i):
    """Every node a constraint on segment i is allowed to look back to.

    Node j is the end of segment j - 1, so the ones it can reach are 0 .. i --
    the last being the node the segment itself begins at.
    """
    return [(f"node {node}", node) for node in range(i + 1)]


def reference_of(constraint, at):
    """The node a slot measures from, resolving the quantity's default."""
    if constraint.reference is not None:
        return constraint.reference
    default = QUANTITIES[constraint.quantity][1]
    return at if not isinstance(default, int) else default


def same_reference(a, b, at):
    """Do two references denote the same node of a constraint on segment `at`?

    Compared by the node they resolve to, not by how they are written. A node
    They are plain node indices now, so this is just equality -- kept as a
    function because the list still has to be matched against a slot that may
    be leaving its reference to the quantity's default.
    """
    return a == b


class SegmentInspector(QWidget):
    """Edits the selected segment. Rebuilt from the model on every change."""

    def __init__(self, model, on_message, parent=None):
        super().__init__(parent)
        self.model = model
        self.on_message = on_message
        self.index = None
        self._rows = []        # the widgets of each slot, for updating in place
        self._built = None     # the shape they were built for
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 6, 0, 0)
        self.grid.setHorizontalSpacing(6)
        self.grid.setVerticalSpacing(4)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.rebuild()

    # ---- plumbing ---------------------------------------------------------

    def set_index(self, index):
        self.index = index
        self.rebuild()

    def _shape(self):
        """What the form LOOKS like, as against what it says.

        Two states of the same shape want the same widgets, so the form can
        be brought up to date rather than torn down and built again. That
        matters now the values have arrows: a step is a model change, and a
        rebuild would destroy the very button being clicked -- and with it
        the focus, and any hope of holding the arrow down.
        """
        i = self.index
        if i is None or i >= len(self.model.segments):
            return None
        return (i, len(self.model.segments),
                tuple((con.quantity, callable(con.value),
                       is_continuous(con, i))
                      for con in self.model.segments[i].constraints))

    def _sync(self):
        """Put the current numbers into the widgets already on screen."""
        i = self.index
        if not self._rows or i is None or i >= len(self.model.segments):
            return False
        seg = self.model.segments[i]
        if len(self._rows) != len(seg.constraints):
            return False
        for slot, con in enumerate(seg.constraints):
            row = self._rows[slot]
            for widget in row.values():
                widget.blockSignals(True)
            row["quantity"].setCurrentText(con.quantity)
            reference = row["reference"]
            if reference.isEnabled() and reference.count() > 2:
                current = reference_of(con, i)
                for k in range(reference.count()):
                    if same_reference(reference.itemData(k), current, i):
                        reference.setCurrentIndex(k)
                        break
            value = row["value"]
            if isinstance(value, ValueBox):
                value.setValue(float(con.value))
            for widget in row.values():
                widget.blockSignals(False)
        return True

    def _clear(self):
        self._rows = []
        self._built = None
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w is not None:
                # Silence it first. A QLineEdit losing focus counts that as
                # the user finishing an edit, so a row torn down while it has
                # focus writes its own stale text back into the model -- and
                # the text is rounded for display, so it comes back wrong as
                # well as old.
                w.blockSignals(True)
                # unparent at once: deleteLater alone leaves it able to paint
                # over the rebuilt row until the event loop collects it
                w.setParent(None)
                w.deleteLater()

    def _apply(self, call):
        """Run a model edit and report whatever it says."""
        message = call()
        self.on_message(message or "")
        if message:
            self.rebuild()          # put the widgets back to the real state

    # ---- building ---------------------------------------------------------

    def rebuild(self):
        shape = self._shape()
        if shape is not None and shape == self._built and self._sync():
            return
        self._clear()
        i = self.index
        if i is None or i >= len(self.model.segments):
            label = QLabel("No segment selected.")
            label.setEnabled(False)
            self.grid.addWidget(label, 0, 0, 1, 4)
            return
        seg = self.model.segments[i]

        # No caption: the type is in the list above, and here it would only
        # repeat what the number of rows already shows.
        for slot, con in enumerate(seg.constraints):
            row = slot
            self.grid.addWidget(QLabel(f"{slot + 1}"), row, 0)

            quantity = QComboBox()
            # the same list the canvas's "Change dimension" offers, from the
            # same place, so the two cannot drift apart
            for q in self.model.swappable(i, slot):
                quantity.addItem(q, q)
            quantity.setCurrentText(con.quantity)
            quantity.currentIndexChanged.connect(
                lambda _, i=i, s=slot, w=quantity: self._apply(
                    lambda: self.model.set_quantity(i, s, w.currentData())))
            self.grid.addWidget(quantity, row, 1)
            drop = QPushButton("\u2212")
            drop.setFixedWidth(24)
            drop.setToolTip("Say one thing less about this segment. It becomes "
                            "a plainer type, and the shape will move.")
            drop.setEnabled(len(seg.constraints) > min(KIND_OF_COUNT))
            drop.clicked.connect(
                lambda _=False, i=i, s=slot: self._apply(
                    lambda: self.model.remove_constraint(i, s)))
            self.grid.addWidget(drop, row, 4)

            radius = con.quantity in RADIUS_QUANTITIES
            # the same question the canvas asks, asked the same way. A
            # reference that was never written is the quantity's default,
            # which for every radius is node 0 -- and on segment 0 that node
            # is also where the segment begins, so resolving the default
            # first would read a plain value there as a join, and the panel
            # would say "continuous" over a canvas drawing an arrow.
            continuous = is_continuous(con, i)
            reference = QComboBox()
            if radius and con.quantity not in CONTINUABLE:
                # radius_end is always a number: continuity at the far node is
                # the next segment's to ask for
                reference.addItem("value", False)
                reference.setEnabled(False)
                reference.setToolTip("only the start of a segment can be "
                                     "continuous with what came before")
            elif radius:
                # a radius is either a number or continuous with what came
                # before; referring it to some other node is never wanted
                reference.addItem("value", False)
                reference.addItem("continuous", True)
                reference.setCurrentIndex(1 if continuous else 0)
                reference.currentIndexChanged.connect(
                    lambda _, i=i, s=slot, w=reference: self._apply(
                        lambda: self.model.set_radius_mode(i, s, w.currentData())))
            else:
                current = reference_of(con, i)
                for text, ref in reference_options(self.model.segments, i):
                    reference.addItem(text, ref)
                    if same_reference(ref, current, i):
                        reference.setCurrentIndex(reference.count() - 1)
                reference.currentIndexChanged.connect(
                    lambda _, i=i, s=slot, w=reference: self._apply(
                        lambda: self.model.set_reference(i, s, w.currentData())))
            self.grid.addWidget(reference, row, 2)

            if continuous or callable(con.value):
                value = QLineEdit()
            else:
                value = ValueBox(
                    lambda steps, scale, i=i, s=slot: self._apply(
                        lambda: self.model.nudge(i, s, steps, scale)),
                    lambda number, i=i, s=slot: self._apply(
                        lambda: self.model.set_value(i, s, number)),
                    NUDGE_STEP.get(con.quantity, 1.0))
            if continuous:
                # nothing to type: the radius is whatever arrives. Show it, so
                # the field still says what the geometry is, but greyed out.
                inherited = measure(con.quantity, 0, i, self.model.segments,
                                    self.model.start, self.model.solved)
                value.setText(as_text(inherited))
                value.setAlignment(Qt.AlignRight)
                value.setEnabled(False)
                value.setToolTip("continuous with the previous segment")
            elif callable(con.value):
                value.setText("f(...)")
                value.setReadOnly(True)
                value.setToolTip("Computed by a function. Change the quantity or "
                                 "the reference to replace it with a number.")
            else:
                value.setValue(float(con.value))
            unit = UNITS.get(con.quantity, "")
            value.setToolTip(value.toolTip() or (f"in {unit}" if unit else ""))
            self.grid.addWidget(value, row, 3)
            self._rows.append({"quantity": quantity, "reference": reference,
                               "value": value})

        row = len(seg.constraints)
        more = QPushButton("+ dimension")
        more.setToolTip("Say one more thing about this segment. It becomes a "
                        "richer type, and the new slot is measured off the "
                        "shape it has now, so nothing moves.")
        more.setEnabled(len(seg.constraints) < max(KIND_OF_COUNT))
        more.clicked.connect(
            lambda _=False, i=i: self._apply(
                lambda: self.model.add_constraint(i)))
        self.grid.addWidget(more, row, 1, 1, 3)

        self.grid.setColumnStretch(1, 2)
        self.grid.setColumnStretch(2, 2)
        self.grid.setColumnStretch(3, 1)
        self._built = shape

