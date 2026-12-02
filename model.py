#!/usr/bin/env python3
"""
model.py -- the editable profile: a start state and a list of segments.

Deliberately free of any GUI toolkit, so the editor's views can be replaced
without touching this. Listeners are plain callables.

Structural edits are transactional. Inserting a segment can make a segment
FURTHER DOWN unsolvable -- a node pinned by x/y constraints absorbs an upstream
change only while its target is still reachable -- so insert() solves first and
rolls back if anything broke, reporting which segment failed.

A newly inserted segment is given neutral defaults: it continues the curvature it
inherits and does not bend. A line just has a length; an arc holds the incoming
curvature; a spiral holds it at both ends, so it starts out as an arc and only
becomes a spiral when its curvature constraints are changed. That keeps every
insertion valid on the spot and disturbs the existing profile as little as the
model allows.
"""


from dataclasses import replace

import numpy as np

from constraints import (ALLOWED, CONTINUABLE, DOF, PREV, RADIUS_QUANTITIES,
                         START, Constraint, Segment, State, compile_segments,
                         is_continuous, measure, solve_profile, to_radius)
from profile import MAX_TURN_DEG, SegmentError, solve_segment
from shaping import Drag

KINDS = ("line", "arc", "spiral")

# When a type change needs extra slots, fill them in this order. The first entry
# is the degree of freedom the type actually gains -- an arc gains its own
# curvature over a line, a spiral gains an independent start curvature over an
# arc -- so measuring that one off the current geometry keeps the shape.
PAD_ORDER = {
    "line":   ("length", "x", "y"),
    "arc":    ("radius", "length", "angle", "x", "y"),
    "spiral": ("radius_start", "radius_end", "length", "angle", "x", "y"),
}
DEFAULT_LENGTH = 20.0        # for the very first segment, in model units


class ProfileModel:
    def __init__(self, start=None):
        self.start = start or State(0.0, 0.0, 0.0, 0.0)
        self.segments = []
        self.solved = []
        self.error = None
        self._listeners = []
        self.note = ""          # a remark about the last successful edit
        self._undo = []
        self._redo = []
        self._live = None

    # ---- notification -----------------------------------------------------

    def subscribe(self, fn):
        self._listeners.append(fn)

    def _notify(self):
        for fn in self._listeners:
            fn()

    # ---- state ------------------------------------------------------------

    def solve(self):
        self.solved, self.error = solve_profile(self.start, self.segments)

    @property
    def total_length(self):
        return sum(s.L for s in self.solved)

    def names(self):
        return {s.name for s in self.segments if s.name}

    def _unique_name(self, kind):
        used = self.names()
        n = 1
        while f"{kind}{n}" in used:
            n += 1
        return f"{kind}{n}"

    def _commit(self, candidate, what="edit"):
        """Solve `candidate` and adopt it only if the whole profile solves.

        Nothing is mutated until the solve has succeeded, so there is no broken
        intermediate state and nothing to roll back; a refused edit costs one
        solve, not two. Undo and redo hold already-solved states, so stepping
        through history does not solve at all.
        """
        self.note = ""
        solved, error = solve_profile(self.start, candidate)
        if error is not None:
            i, msg = error
            where = candidate[i].name or f"#{i}" if i < len(candidate) else "?"
            return f"{what} refused: segment {i} ({where}) does not solve -- {msg}"
        self._undo.append((list(self.segments), self.solved))
        self._redo.clear()          # a fresh edit invalidates the redo history
        self.segments, self.solved, self.error = candidate, solved, None
        self._notify()
        return None

    # ---- building a segment ----------------------------------------------

    def incoming_radius(self, index):
        """The radius arriving at node `index`."""
        if index <= 0:
            return to_radius(self.start.kappa)
        return to_radius(self.solved[index - 1].k1)

    def default_segment(self, kind, index=None):
        """A valid segment that bends as little as the type allows."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        at = len(self.segments) if index is None else index
        # match what is already there, so a new segment is never jarringly
        # smaller or larger than its neighbours
        L = (self.total_length / len(self.solved)) if self.solved else DEFAULT_LENGTH
        L = max(L, 1e-3)
        if kind == "line":
            cons = [Constraint("length", L)]
        elif kind == "arc":
            # same radius as arriving: G2, and the curvature does not change
            cons = [Constraint("radius", 0.0, PREV), Constraint("length", L)]
        else:
            # start continuous, end at the same radius stated outright --
            # radius_end is never continuous, so it carries the number
            cons = [Constraint("radius_start", 0.0, PREV),
                    Constraint("radius_end", self.incoming_radius(at)),
                    Constraint("length", L)]
        return Segment(kind, cons, name=self._unique_name(kind))

    # ---- structural edits -------------------------------------------------

    def insert(self, index, segment):
        """Insert at `index`. Returns None, or a message if the profile broke."""
        index = max(0, min(index, len(self.segments)))
        candidate = self.segments[:index] + [segment] + self.segments[index:]
        return self._commit(candidate, "insert")

    def append(self, segment):
        return self.insert(len(self.segments), segment)

    def delete(self, index):
        """Remove a segment.

        Constraints further down that referenced it BY NAME would dangle, so
        they are frozen first: rewritten against START with the value they hold
        right now, which keeps what they meant instead of breaking. PREV
        references need nothing -- they are relative, so after the removal they
        simply mean "continuous with whatever is in front of me now".
        """
        if not 0 <= index < len(self.segments):
            return "nothing to delete"
        name = self.segments[index].name
        candidate, frozen = [], []
        for i, seg in enumerate(self.segments):
            if i == index:
                continue
            cons = list(seg.constraints)
            if name and i > index:
                for slot, con in enumerate(cons):
                    if isinstance(con.reference, str) and con.reference == name:
                        cons[slot] = Constraint(
                            con.quantity,
                            measure(con.quantity, START, i, self.segments,
                                    self.start, self.solved),
                            START)
                        frozen.append(f"{seg.name or f'#{i}'}.{con.quantity}")
            candidate.append(replace(seg, constraints=cons))

        message = self._commit(candidate, "delete")
        if message is None and frozen:
            self.note = (f"froze {len(frozen)} constraint(s) that referenced "
                         f"'{name}': {', '.join(frozen)}")
        return message

    def _with_segment(self, i, seg):
        return self.segments[:i] + [seg] + self.segments[i + 1:]

    def _with_constraints(self, i, cons):
        return self._with_segment(i, replace(self.segments[i], constraints=cons))

    # ---- editing one slot -------------------------------------------------

    def set_value(self, i, slot, value):
        cons = list(self.segments[i].constraints)
        cons[slot] = replace(cons[slot], value=float(value))
        return self._commit(self._with_constraints(i, cons), "value")

    def set_quantity(self, i, slot, quantity):
        """Swap what the slot measures, keeping the geometry where it is."""
        cons = list(self.segments[i].constraints)
        old = cons[slot]
        if quantity in CONTINUABLE and is_continuous(old):
            cons[slot] = Constraint(quantity, 0.0, PREV)     # stay continuous
        else:
            # any radius that is not continuous is absolute; other quantities
            # keep whatever node they were measured against
            ref = START if quantity in RADIUS_QUANTITIES else old.reference
            cons[slot] = Constraint(
                quantity, measure(quantity, ref, i, self.segments, self.start,
                                  self.solved), ref)
        return self._commit(self._with_constraints(i, cons), "quantity")

    def set_radius_mode(self, i, slot, continuous):
        """Switch a radius slot between an absolute value and continuity.

        Turning continuity OFF freezes the radius it currently has, so the shape
        does not move. Turning it ON does change the shape -- the segment adopts
        whatever radius arrives -- which is the point of asking for it.
        """
        cons = list(self.segments[i].constraints)
        quantity = cons[slot].quantity
        if continuous and quantity not in CONTINUABLE:
            return (f"{quantity} cannot be continuous -- continuity at that node "
                    "belongs to the next segment")
        if continuous:
            cons[slot] = Constraint(quantity, 0.0, PREV)
        else:
            cons[slot] = Constraint(
                quantity, measure(quantity, START, i, self.segments, self.start,
                                  self.solved), START)
        return self._commit(self._with_constraints(i, cons), "radius mode")

    def set_reference(self, i, slot, reference):
        """Swap the node a slot is measured against, keeping the geometry."""
        cons = list(self.segments[i].constraints)
        q = cons[slot].quantity
        value = measure(q, reference, i, self.segments, self.start, self.solved)
        cons[slot] = Constraint(q, value, reference)
        return self._commit(self._with_constraints(i, cons), "reference")

    def set_reference_to_node(self, i, slot, node):
        """Point a slot at a node of the profile, by index.

        The three reference forms come out of one gesture: node 0 is START, the
        segment's own start node is PREV, and anything between is the name of
        the segment that ends there -- given one if it has none, since that is
        the moment the name starts carrying weight.
        """
        if not 0 <= node <= i:
            return "a constraint can only look back"
        segments = list(self.segments)
        if node == 0:
            reference = START
        elif node == i:
            reference = PREV
        else:
            target = segments[node - 1]
            reference = target.name or self._unique_name(target.kind)
            if not target.name:
                segments[node - 1] = replace(target, name=reference)

        cons = list(segments[i].constraints)
        quantity = cons[slot].quantity
        cons[slot] = Constraint(
            quantity,
            measure(quantity, reference, i, segments, self.start, self.solved),
            reference)
        segments[i] = replace(segments[i], constraints=cons)
        return self._commit(segments, "reference")

    def set_type(self, i, kind):
        """Change the segment type. Promoting keeps the shape: the constraints
        that still apply are kept and the new slots are measured off the current
        geometry. Demoting drops slots, so it does change the shape."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        seg = self.segments[i]
        keep = [c for c in seg.constraints if c.quantity in ALLOWED[kind]][:DOF[kind]]
        used = {c.quantity for c in keep}
        was_continuous = any(is_continuous(c) for c in seg.constraints)
        for q in PAD_ORDER[kind]:
            if len(keep) >= DOF[kind]:
                break
            if q in ALLOWED[kind] and q not in used:
                if q in CONTINUABLE and was_continuous:
                    keep.append(Constraint(q, 0.0, PREV))   # keep the intent
                else:
                    keep.append(Constraint(
                        q, measure(q, None, i, self.segments, self.start,
                                   self.solved)))
                used.add(q)
        return self._commit(
            self._with_segment(i, replace(seg, kind=kind, constraints=keep)), "type")

    # ---- a live edit, for dragging ----------------------------------------

    def begin_live(self):
        """Start a run of edits that will share one undo entry."""
        self._live = (list(self.segments), self.solved)

    def live_value(self, i, slot, value):
        """Try a value mid-drag. Adopts it if the whole profile still solves,
        and records nothing: the history gets one entry when the drag ends."""
        if self._live is None:
            return False
        cons = list(self.segments[i].constraints)
        cons[slot] = replace(cons[slot], value=float(value))
        candidate = self._with_constraints(i, cons)
        solved, error = solve_profile(self.start, candidate)
        if error is not None:
            return False
        self.segments, self.solved, self.error = candidate, solved, None
        self._notify()
        return True

    def begin_shape(self, i, fraction):
        """Take hold of segment i, a fraction of the way along it.

        The grab is built once and kept for the whole gesture. Nothing
        upstream of the segment can move while it runs, so the hold stays
        valid -- and starting every move from the ORIGINAL shape rather than
        from the last one makes the drag path-independent: go out and come
        back and the profile is exactly where it began.
        """
        return Drag(self.start, self.segments, self.solved, i, fraction)

    def live_shape(self, drag, target):
        """Try a drag position. Adopts it if the whole profile still solves.

        Returns (reached, missed, message): where the grabbed point got to,
        how far short of the cursor that was, and why it was refused if it
        was. Like live_value it records nothing -- the history gets one entry
        when the drag ends.
        """
        if self._live is None:
            return None, None, "not dragging"
        if not drag:
            return None, None, drag.reason
        values, reached, missed, segment = drag.at(target)
        if segment is None:
            return reached, missed, "this segment will not take that shape"
        cons = list(self.segments[drag.i].constraints)
        for slot, value in values.items():
            cons[slot] = replace(cons[slot], value=float(value))
        candidate = self._with_constraints(drag.i, cons)
        # Nothing upstream of the dragged segment can have moved, and the
        # segment itself has already been solved from these very numbers to
        # check they mean what the drag meant. So only what comes after it is
        # left to work out -- which matters, because a segment constrained by
        # a position costs a search, and a drag runs this on every mouse move.
        solved, error = self._solve_after(candidate, drag.i, segment)
        if error is not None:
            i, msg = error
            where = candidate[i].name or f"#{i}"
            return reached, missed, f"would break '{where}' -- {msg}"
        self.segments, self.solved, self.error = candidate, solved, None
        self._notify()
        return reached, missed, None

    def _solve_after(self, candidate, i, segment):
        """Solve from segment i + 1 on, with segment i already in hand."""
        compiled = compile_segments(self.start, candidate)
        solved = list(self.solved[:i]) + [segment]
        state = segment.end
        for j in range(i + 1, len(candidate)):
            try:
                state_j = solve_segment(compiled[j], state, solved,
                                        np.radians(MAX_TURN_DEG))
            except SegmentError as e:
                return None, (j, str(e))
            solved.append(state_j)
            state = state_j.end
        return solved, None

    def end_live(self, keep):
        """Finish the run: one undo entry if kept, otherwise put it all back."""
        before, self._live = self._live, None
        if before is None:
            return
        if keep and before[0] != self.segments:
            self._undo.append(before)
            self._redo.clear()
        elif not keep:
            self.segments, self.solved = before
            self.error = None
        self._notify()

    # ---- undo -------------------------------------------------------------

    @property
    def can_undo(self):
        return bool(self._undo)

    @property
    def can_redo(self):
        return bool(self._redo)

    def undo(self):
        if not self._undo:
            return False
        self._redo.append((list(self.segments), self.solved))
        self.segments, self.solved = self._undo.pop()
        self.error = None           # only solved states ever reach the stacks
        self._notify()
        return True

    def redo(self):
        if not self._redo:
            return False
        self._undo.append((list(self.segments), self.solved))
        self.segments, self.solved = self._redo.pop()
        self.error = None
        self._notify()
        return True


# ---------------------------------------------------------------------------

def describe(constraint):
    """Short text for one constraint, as the list shows it."""
    v = constraint.value
    value = "f(...)" if callable(v) else f"{float(v):g}"
    ref = constraint.reference
    label = "" if ref is None else (ref.label if hasattr(ref, "label") else str(ref))
    suffix = "" if label in ("", "START") else f" [{label}]"
    return f"{constraint.quantity} = {value}{suffix}"
