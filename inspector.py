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
                               QPushButton,
                               QSizePolicy, QWidget)

from constraints import (ALLOWED, CONTINUABLE, KIND_OF_COUNT, PREV, QUANTITIES,
                         RADIUS_QUANTITIES, START, measure)

UNITS = {"angle": "deg", "length": "", "x": "", "y": "",
         "radius": "radius, 0 = straight",
         "radius_start": "radius, 0 = straight",
         "radius_end": "radius, 0 = straight"}


def reference_options(segments, i):
    """START, PREV, and every node a constraint here is allowed to look back to.

    Node j is the end of segment j - 1, so the nodes in between are 1 .. i - 1;
    node 0 is START and node i is PREV, which are offered under those names
    because that is what they mean.
    """
    out = [("START", START), ("PREV", PREV)]
    for node in range(1, i):
        out.append((f"node {node}", node))
    return out


def reference_of(constraint):
    """The concrete reference a slot uses, resolving the quantity's default."""
    if constraint.reference is not None:
        return constraint.reference
    return QUANTITIES[constraint.quantity][1]


def same_reference(a, b, at):
    """Do two references denote the same node of a constraint on segment `at`?

    Compared by the node they resolve to, not by how they are written. A node
    index that happens to equal 0 or `at` says the same thing as START or PREV
    and has to select that entry, or the list would show the wrong one.
    """
    return _resolved(a, at) == _resolved(b, at)


def _resolved(ref, at):
    if ref is START:
        return 0
    if ref is PREV:
        return at
    return ref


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
        self._clear()
        i = self.index
        if i is None or i >= len(self.model.segments):
            label = QLabel("No segment selected.")
            label.setEnabled(False)
            self.grid.addWidget(label, 0, 0, 1, 4)
            return
        seg = self.model.segments[i]

        # The type is shown, not chosen. It follows from how many constraints
        # there are, so the only way to change it is to say more or less about
        # the segment -- which is what the buttons at the ends of the rows do.
        self.grid.addWidget(QLabel("type"), 0, 0)
        kind = QLabel(f"<b>{seg.kind}</b>")
        kind.setToolTip(f"{len(seg.constraints)} constraint(s) make it this. "
                        "Add one and it becomes the next type up; remove one "
                        "and it drops back.")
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
            continuous = (radius and con.quantity in CONTINUABLE
                          and reference_of(con) is PREV)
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
                current = reference_of(con)
                for text, ref in reference_options(self.model.segments, i):
                    reference.addItem(text, ref)
                    if same_reference(ref, current, i):
                        reference.setCurrentIndex(reference.count() - 1)
                reference.currentIndexChanged.connect(
                    lambda _, i=i, s=slot, w=reference: self._apply(
                        lambda: self.model.set_reference(i, s, w.currentData())))
            self.grid.addWidget(reference, row, 2)

            value = QLineEdit()
            if continuous:
                # nothing to type: the radius is whatever arrives. Show it, so
                # the field still says what the geometry is, but greyed out.
                inherited = measure(con.quantity, START, i, self.model.segments,
                                    self.model.start, self.model.solved)
                value.setText(f"{inherited:.4g}")
                value.setAlignment(Qt.AlignRight)
                value.setEnabled(False)
                value.setToolTip("continuous with the previous segment")
            elif callable(con.value):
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

        row = 2 + len(seg.constraints)
        more = QPushButton("+ constraint")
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

    def _value_entered(self, i, slot, widget):
        try:
            value = float(widget.text().replace(",", "."))
        except ValueError:
            self.on_message(f"{widget.text()!r} is not a number")
            self.rebuild()
            return
        self._apply(lambda: self.model.set_value(i, slot, value))
