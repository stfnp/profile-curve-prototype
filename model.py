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

from constraints import PREV, Constraint, Segment, State, solve_profile

KINDS = ("line", "arc", "spiral")
DEFAULT_LENGTH = 20.0        # for the very first segment, in model units


class ProfileModel:
    def __init__(self, start=None):
        self.start = start or State(0.0, 0.0, 0.0, 0.0)
        self.segments = []
        self.solved = []
        self.error = None
        self._listeners = []
        self._undo = []
        self._redo = []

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

    def _snapshot(self):
        # constraints are never mutated in place, so sharing them is safe
        return [replace(s, constraints=list(s.constraints)) for s in self.segments]

    # ---- building a segment ----------------------------------------------

    def default_segment(self, kind):
        """A valid segment that bends as little as the type allows."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        # match what is already there, so a new segment is never jarringly
        # smaller or larger than its neighbours
        L = (self.total_length / len(self.solved)) if self.solved else DEFAULT_LENGTH
        L = max(L, 1e-3)
        if kind == "line":
            cons = [Constraint("length", L)]
        elif kind == "arc":
            # hold the curvature coming in: G2 and no change of curvature
            cons = [Constraint("curvature", 0.0, PREV), Constraint("length", L)]
        else:
            cons = [Constraint("curvature_start", 0.0, PREV),
                    Constraint("curvature", 0.0, PREV),
                    Constraint("length", L)]
        return Segment(kind, cons, name=self._unique_name(kind))

    # ---- structural edits -------------------------------------------------

    def insert(self, index, segment):
        """Insert at `index`. Returns None, or a message if the profile broke."""
        index = max(0, min(index, len(self.segments)))
        before = self._snapshot()
        self.segments.insert(index, segment)
        self.solve()
        if self.error is not None:
            i, msg = self.error
            where = (self.segments[i].name or f"#{i}") if i < len(self.segments) else "?"
            self.segments = before
            self.solve()
            self._notify()
            return f"insert refused: segment {i} ({where}) no longer solves -- {msg}"
        self._undo.append(before)
        self._redo.clear()          # a fresh edit invalidates the redo history
        self._notify()
        return None

    def append(self, segment):
        return self.insert(len(self.segments), segment)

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
        self._redo.append(self._snapshot())
        self.segments = self._undo.pop()
        self.solve()
        self._notify()
        return True

    def redo(self):
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        self.segments = self._redo.pop()
        self.solve()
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
