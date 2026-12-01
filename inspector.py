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
from PySide6.QtWidgets import (QComboBox, QFrame, QGridLayout, QLabel, QLineEdit,
                               QSizePolicy, QWidget)

from constraints import ALLOWED, PREV, QUANTITIES, START
from model import KINDS

UNITS = {"angle": "deg", "length": "", "x": "", "y": "",
         "radius": "radius, 0 = straight",
         "radius_start": "radius, 0 = straight",
         "radius_end": "radius, 0 = straight"}


def reference_options(segments, i):
    """START, PREV, and the end node of every segment before i."""
    out = [("START", START), ("PREV", PREV)]
    for j in range(i):
        name = segments[j].name
        if name:
            out.append((f"end of {name}", name))
    return out


def reference_of(constraint):
    """The concrete reference a slot uses, resolving the quantity's default."""
    if constraint.reference is not None:
        return constraint.reference
    return QUANTITIES[constraint.quantity][1]


def same_reference(a, b):
    return a is b if not isinstance(a, str) else a == b


class SegmentInspector(QWidget):
    """Edits the selected segment. Rebuilt from the model on every change."""

    def __init__(self, model, on_message, parent=None):
        super().__init__(parent)
        self.model = model
        self.on_message = on_message
        self.index = None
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

    def _clear(self):
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w is not None:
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
        self._clear()
        i = self.index
        if i is None or i >= len(self.model.segments):
            label = QLabel("No segment selected.")
            label.setEnabled(False)
            self.grid.addWidget(label, 0, 0, 1, 4)
            return
        seg = self.model.segments[i]

        self.grid.addWidget(QLabel("type"), 0, 0)
        kind = QComboBox()
        kind.addItems(KINDS)
        kind.setCurrentText(seg.kind)
        kind.currentTextChanged.connect(
            lambda text, i=i: self._apply(lambda: self.model.set_type(i, text)))
        self.grid.addWidget(kind, 0, 1, 1, 3)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        self.grid.addWidget(line, 1, 0, 1, 4)

        used = {c.quantity for c in seg.constraints}
        for slot, con in enumerate(seg.constraints):
            row = 2 + slot
            self.grid.addWidget(QLabel(f"{slot + 1}"), row, 0)

            quantity = QComboBox()
            for q in sorted(ALLOWED[seg.kind]):
                if q == con.quantity or q not in used:    # no duplicates
                    quantity.addItem(q, q)
            quantity.setCurrentText(con.quantity)
            quantity.currentIndexChanged.connect(
                lambda _, i=i, s=slot, w=quantity: self._apply(
                    lambda: self.model.set_quantity(i, s, w.currentData())))
            self.grid.addWidget(quantity, row, 1)

            reference = QComboBox()
            current = reference_of(con)
            for text, ref in reference_options(self.model.segments, i):
                reference.addItem(text, ref)
                if same_reference(ref, current):
                    reference.setCurrentIndex(reference.count() - 1)
            reference.currentIndexChanged.connect(
                lambda _, i=i, s=slot, w=reference: self._apply(
                    lambda: self.model.set_reference(i, s, w.currentData())))
            self.grid.addWidget(reference, row, 2)

            value = QLineEdit()
            if callable(con.value):
                value.setText("f(...)")
                value.setReadOnly(True)
                value.setToolTip("Computed by a function. Change the quantity or "
                                 "the reference to replace it with a number.")
            else:
                value.setText(f"{float(con.value):g}")
                value.setAlignment(Qt.AlignRight)
                value.editingFinished.connect(
                    lambda i=i, s=slot, w=value: self._value_entered(i, s, w))
            unit = UNITS.get(con.quantity, "")
            value.setToolTip(value.toolTip() or (f"in {unit}" if unit else ""))
            self.grid.addWidget(value, row, 3)

        self.grid.setColumnStretch(1, 2)
        self.grid.setColumnStretch(2, 2)
        self.grid.setColumnStretch(3, 1)

    def _value_entered(self, i, slot, widget):
        try:
            value = float(widget.text().replace(",", "."))
        except ValueError:
            self.on_message(f"{widget.text()!r} is not a number")
            self.rebuild()
            return
        self._apply(lambda: self.model.set_value(i, slot, value))
