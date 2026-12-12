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


import math
from dataclasses import replace

import numpy as np

from constraints import (ALLOWED, CONTINUABLE, DOF, KIND_OF_COUNT,
                         RADIUS_QUANTITIES, Constraint, Segment, State, _a,
                         compile_segments, is_continuous, measure,
                         solve_profile, to_curvature, to_radius)
from profile import MAX_TURN_DEG, SegmentError, solve_segment
from shaping import Drag


# When a type change needs extra slots, fill them in this order. The first entry
# is the degree of freedom the type actually gains -- an arc gains its own
# curvature over a line, a spiral gains an independent start curvature over an
# arc -- so measuring that one off the current geometry keeps the shape.
# A quantity that the new type cannot express, and what it becomes instead.
# Anything not in here has no sensible reading and is simply dropped.
REMAP = {
    ("radius", "spiral"): "radius_start",       # the radius it starts at
    ("radius_start", "arc"): "radius",          # its one radius throughout
    ("radius_end", "arc"): "radius",
}
PAD_ORDER = {
    "line":   ("length", "x", "y"),
    "arc":    ("radius", "length", "angle", "x", "y"),
    "spiral": ("radius_start", "radius_end", "length", "angle", "x", "y"),
}
DEFAULT_LENGTH = 20.0        # for the very first segment, in model units

# A segment said in quantities that no rigid motion can change: its length,
# and the curvature at each end. Every one of these is a linear row in the
# solver's variables, so a segment described this way gets an explicit solve
# with no search and no branch to choose -- it is a forward integration, and
# there is nothing in it that can refuse.
#
# Two things want exactly that. A split, so that the half lands on the
# geometry it was taken from; and a rigid drag, so that everything downstream
# is carried along in the shape it already had.
INTRINSIC_FORM = {"line": ("length",),
                  "arc": ("radius", "length"),
                  "spiral": ("radius_start", "radius_end", "length")}
SPLIT_MARGIN = 0.05          # how far from either end a cut is kept

# Re-measuring a dimension that did not really move must not rewrite it: a
# continuous radius reads back as 0 give or take an ulp, and is_continuous
# asks for exactly 0. Below this it is the same number as before.
REMEASURE_TOL = 1e-9

# What one press of an arrow key is worth, in the unit the value is written
# in: model units for a length or a position, degrees for an angle.
NUDGE_STEP = {"angle": 1.0, "length": 1.0, "x": 1.0, "y": 1.0}

# A radius is the odd one out. Stepping it by a fixed amount is even in the
# number and wildly uneven in the shape: one unit off a radius of 5 bends the
# segment right round, one unit off 500 does nothing you can see. So a radius
# steps in CURVATURE, which is what the shape actually follows -- and by the
# SAME amount everywhere on the range, which keeps the slack end of the range
# usable: a step that shrank with the curvature would leave a nearly straight
# segment crawling, a thousand presses from any curve worth having.
#
# The value lands on multiples of the step, so a run of presses walks round
# curvatures (0.004, 0.003, 0.002 ...) whatever it started from, and comes
# back along the same numbers.
#
# Arrow up raises the number on screen: a radius grows as its curvature falls,
# so up is a step DOWN in curvature. Keep going and the curvature reaches
# zero, where the segment is straight, and then bends the other way. That is
# the one place the number on screen jumps -- a large positive radius to a
# large negative one -- while the shape passes through straight without a
# break, which is the whole reason for stepping this way.
CURVATURE_STEP = 0.001   # what one press is worth, anywhere on the range
SNAP_TOL = 1e-3          # in steps: how far off the grid still counts as on it
SPLIT_TOL = 1e-6             # a node that moves more than this is a failure


def stepped(quantity, value, steps, scale=1.0):
    """Where a value lands after `steps` presses of an arrow key.

    The arrow keys on the canvas, the panel's spin boxes and the box over a
    label all come through here, so the three agree to the last digit.

    A radius is taken to the curvature, moved by whole steps there -- down,
    since up the radius is down the curvature -- and brought back. A value
    that was off the grid is pulled onto it by the first press, which is why
    the rounding is outward: the press has to move the number, not just tidy
    it.
    """
    if quantity not in RADIUS_QUANTITIES:
        return value + steps * NUDGE_STEP.get(quantity, 1.0) * scale
    size = CURVATURE_STEP * scale
    grid = to_curvature(value) / size
    count = (math.ceil(grid - SNAP_TOL) if steps > 0
             else math.floor(grid + SNAP_TOL)) - steps
    return to_radius(round(count * size, 12))


def _carry_over(keep, kind):
    """Which of `keep` survives becoming `kind`, and the quantities they take.

    Returns the fitted constraints and the set of quantities they occupy, so
    the caller can see what is left over without committing to anything.
    """
    fitted, used = [], set()
    for con in keep:
        quantity = con.quantity
        if quantity not in ALLOWED[kind]:
            quantity = REMAP.get((quantity, kind))
        if quantity is None or quantity in used or len(fitted) >= DOF[kind]:
            continue
        fitted.append(con if quantity == con.quantity
                      else replace(con, quantity=quantity))
        used.add(quantity)
    return fitted, used


def _node_reference(constraint):
    """The node index a constraint names outright, or None.

    Every reference is one now, so this is simply the stored value -- kept as
    a function because what a reference to a segment's own start node should
    do on an insert is still an open question, and this is where the answer
    will go.
    """
    ref = constraint.reference
    if isinstance(ref, int) and not isinstance(ref, bool):
        return ref
    return None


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
        self._nudging = None   # (segment, slot) of a run of arrow-key nudges
        self._frozen = None    # (i, [Segment]) downstream held through a drag
        self._joins = set()    # (segment, slot) that were joins before it
        self.rewrote = []      # (segment, quantity) re-measured by the last one
        self.broke = []        # those of them that stopped being a join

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

    def _commit(self, candidate, what="edit", merge=False):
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
            return f"{what} refused: segment {i} does not solve -- {msg}"
        if not merge:
            # merging means the entry already on top is the state this run of
            # edits began from, so adding another would only make undo walk
            # back through the middle of one gesture
            self._undo.append((list(self.segments), self.solved))
        self._redo.clear()          # a fresh edit invalidates the redo history
        self._nudging = None        # any other edit ends a run of nudges
        self.segments, self.solved, self.error = candidate, solved, None
        self._notify()
        return None

    # ---- building a segment ----------------------------------------------

    def incoming_radius(self, index):
        """The radius arriving at node `index`."""
        if index <= 0:
            return to_radius(self.start.kappa)
        return to_radius(self.solved[index - 1].k1)

    def default_segment(self, index=None):
        """A new segment: the plainest thing that has a shape at all.

        One constraint, so a line. There is no type to pick -- say more about
        it afterwards and it becomes an arc, then a spiral.
        """
        at = len(self.segments) if index is None else index
        # match what is already there, so a new segment is never jarringly
        # smaller or larger than its neighbours
        L = (self.total_length / len(self.solved)) if self.solved else DEFAULT_LENGTH
        L = max(L, 1e-3)
        return Segment([Constraint("length", L)],
                       )

    # ---- structural edits -------------------------------------------------

    def _renumbered_for_insert(self, at):
        """Every segment with its node references moved up past `at`.

        Inserting adds a node, so the ones after it all shift up by one and a
        constraint that said "node 3" has to go on meaning the same place.
        Node `at` and anything before it are untouched, which is why appending
        at the end never renumbers anything.
        """
        out = []
        for seg in self.segments:
            cons = list(seg.constraints)
            for slot, con in enumerate(cons):
                node = _node_reference(con)
                if node is not None and node > at:
                    cons[slot] = replace(con, reference=node + 1)
            out.append(replace(seg, constraints=cons))
        return out

    def insert(self, index, segment):
        """Insert at `index`. Returns None, or a message if the profile broke."""
        index = max(0, min(index, len(self.segments)))
        moved = self._renumbered_for_insert(index)
        candidate = moved[:index] + [segment] + moved[index:]
        return self._commit(candidate, "insert")

    def append(self, segment):
        return self.insert(len(self.segments), segment)

    def split(self, index, fraction=0.5):
        """Cut a segment in two without moving the profile at all.

        Inserting a segment between two others asks the chain to absorb
        something it was not built around, and it usually cannot. A split asks
        nothing: the two halves are handed the geometry the solver has just
        worked out, so a solution is known to exist before the solve begins.

        The halves divide the original's dimensions by which END they talk
        about. The second half ends where the original ended, so everything
        said about that end -- x, y, angle, the far radius -- is still true
        word for word and is carried across untouched. The first half begins
        where the original began, so the start-side intent is its to keep:
        notably a continuous radius, which stays a join at the same node. What
        is left of the first half is measured off the geometry.

        The cut is G2 by construction -- both halves meet at one curvature --
        so a continuity constraint on the second half holds exactly too, once
        it is re-pointed at the node that now begins it.
        """
        if not 0 <= index < len(self.segments):
            return f"there is no segment {index} to split"
        if index >= len(self.solved):
            return "a segment has to be solved before it can be split"
        kind = self.segments[index].kind
        if kind not in INTRINSIC_FORM:
            return f"a {kind} cannot be split"

        t = min(max(float(fraction), SPLIT_MARGIN), 1.0 - SPLIT_MARGIN)
        solved = self.solved[index]
        k_cut = solved.k0 + (solved.k1 - solved.k0) * t
        measured = {"length": t * solved.L,
                    "radius": to_radius(k_cut),
                    "radius_start": to_radius(solved.k0),
                    "radius_end": to_radius(k_cut)}

        # the join the original had, if it had one, belongs to the half that
        # still begins at that node
        joined = any(is_continuous(c, index)
                     for c in self.segments[index].constraints)
        first = Segment([
            Constraint(q, 0.0, index) if joined and q in CONTINUABLE
            else Constraint(q, measured[q])
            for q in INTRINSIC_FORM[kind]])

        second = []
        for con in self.segments[index].constraints:
            node = _node_reference(con)
            if is_continuous(con, index):
                # "no jump where I begin" has to follow the segment to the
                # node that begins it now, which is the one the cut made
                con = replace(con, reference=index + 1)
            elif con.quantity == "length" and node in (None, index):
                # only an OWN length is shortened by the cut. One measured
                # from an earlier node is the arc length from there to the
                # end, which the cut leaves exactly as it was
                con = replace(con, value=(1.0 - t) * solved.L)
            elif con.quantity == "radius_start":
                # it describes the start, and this half starts at the cut
                con = replace(con, value=measured["radius_end"])
            elif node is not None and node > index:
                con = replace(con, reference=node + 1)
            second.append(con)

        moved = self._renumbered_for_insert(index)
        candidate = (moved[:index] + [first, Segment(second)]
                     + moved[index + 1:])

        kept = [(s.end.x, s.end.y, s.end.theta) for s in self.solved]
        message = self._commit(candidate, "split")
        if message:
            return message

        # The second half keeps whatever positional dimensions the original
        # had, and a position can have more than one answer. The geometry is
        # known here, so rather than trust the branch the solver picked, check
        # it: every node that existed before has to still be where it was.
        now = [(s.end.x, s.end.y, s.end.theta) for s in self.solved]
        # these are segment ENDS, so the original segment `index` ends where
        # the second half now ends: everything from it on has shifted by one
        gap = max((math.dist(was[:2], now[i if i < index else i + 1][:2])
                   for i, was in enumerate(kept)), default=0.0)
        if gap > SPLIT_TOL:
            self.undo()
            return (f"split refused: it would have moved the profile by "
                    f"{gap:.3g}")
        self.note = (f"segment {index} split in two at {t:.0%} of its length; "
                     f"the profile did not move ({gap:.1g})")
        return None

    def delete(self, index):
        """Remove a segment, and move every reference to where it now belongs.

        Deleting MERGES the segment's two nodes into one: the node it ended at
        is gone, the node it began at stays, and the segment that used to
        follow now begins there. So anything pointing at the end node moves to
        the start node, and everything past the pair shifts down by one.

        Both of those are the same sum -- a reference above node `index` drops
        by one -- because the end node is node index + 1 and the start node is
        node index. The merge is not a special case, it is the first step of
        the shift.

        VALUES are left alone. A constraint states a relationship, and keeping
        the relationship is the point even though the shape moves: a radius of
        0 at the node a segment begins at still says "no jump where I begin"
        once that is a different node, where re-measuring it against the new
        node would hold the old shape and quietly stop being continuity.
        """
        if not 0 <= index < len(self.segments):
            return "nothing to delete"
        gone = index + 1                 # the node that will not exist
        candidate, merged = [], []
        for i, seg in enumerate(self.segments):
            if i == index:
                continue
            cons = list(seg.constraints)
            for slot, con in enumerate(cons):
                node = _node_reference(con)
                if node is None or node <= index:
                    continue             # node 0 .. index are where they were
                cons[slot] = replace(con, reference=node - 1)
                if node == gone:
                    # i - 1: its index once this one is gone, which is the
                    # number the user will be looking at
                    merged.append(f"segment {i - 1}.{con.quantity}")
            candidate.append(replace(seg, constraints=cons))

        message = self._commit(candidate, "delete")
        if message is None and merged:
            self.note = (f"moved {len(merged)} reference(s) from node {gone} "
                         f"to node {index}: {', '.join(merged)}")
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

    def end_nudge_run(self):
        """Break a run of nudges, so the next one starts its own undo entry.

        The model cannot see the selection change that ought to end a run --
        selecting is not an edit -- so the window says when.
        """
        self._nudging = None

    def nudge(self, i, slot, steps, scale=1.0):
        """Move a slot's value by `steps` of whatever a step means for it.

        Consecutive nudges of the SAME slot share one undo entry, so holding
        an arrow key down is one thing to take back rather than forty. Any
        other edit ends the run.
        """
        con = self.segments[i].constraints[slot]
        if is_continuous(con, i):
            return ("this radius is continuous -- give it a value of its own "
                    "to nudge it")
        if callable(con.value):
            return "this one is worked out by a function, so there is no " \
                   "number to nudge"

        value = stepped(con.quantity, float(con.value), steps, scale)
        if (value == 0.0 and con.reference == i
                and con.quantity in CONTINUABLE):
            # a radius of 0 is straight, but on a slot measured from its own
            # start node it is how continuity is spelled, so step past it
            # rather than turn a value into a join behind the user's back
            value = stepped(con.quantity, value, steps, scale)

        cons = list(self.segments[i].constraints)
        cons[slot] = replace(cons[slot], value=value)
        run = self._nudging == (i, slot)
        message = self._commit(self._with_constraints(i, cons), "nudge",
                               merge=run)
        if message is None:
            self._nudging = (i, slot)     # _commit cleared it; this is the run
        return message

    def set_quantity(self, i, slot, quantity):
        """Swap what the slot measures, keeping the geometry where it is."""
        cons = list(self.segments[i].constraints)
        old = cons[slot]
        if quantity in CONTINUABLE and is_continuous(old, i):
            cons[slot] = Constraint(quantity, 0.0, i)        # stay continuous
        else:
            # any radius that is not continuous is absolute -- node 0, left
            # unwritten so that on segment 0 it cannot be read back as the
            # join it is not. Other quantities keep the node they had.
            ref = None if quantity in RADIUS_QUANTITIES else old.reference
            cons[slot] = Constraint(
                quantity, measure(quantity, ref, i, self.segments, self.start,
                                  self.solved), ref)
        return self._commit(self._with_constraints(i, cons), "quantity")

    def swappable(self, i, slot):
        """What this slot could measure instead, its own quantity included.

        Swapping does not change how many things are said about the segment,
        so the type stays put and the choice is what that type allows, less
        whatever the other slots already say. Sorted by name, because this is
        a list to pick from rather than an order of preference -- unlike
        addable(), where the first entry is the one that would be chosen.
        """
        seg = self.segments[i]
        taken = {c.quantity for k, c in enumerate(seg.constraints) if k != slot}
        return [q for q in sorted(ALLOWED[seg.kind]) if q not in taken]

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
            cons[slot] = Constraint(quantity, 0.0, i)
        else:
            # measured from node 0, written as the default rather than as a
            # node index. The two say the same thing -- every radius defaults
            # to node 0 -- but on segment 0 node 0 IS where the segment
            # begins, and a WRITTEN reference there is how continuity is
            # spelled. Writing it would hand back the very join being
            # switched off.
            cons[slot] = Constraint(
                quantity, measure(quantity, 0, i, self.segments, self.start,
                                  self.solved), None)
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

        The node's index outright, whichever node it is -- including the one
        the segment itself begins at.
        """
        if not 0 <= node <= i:
            return "a dimension can only look back"
        segments = list(self.segments)
        reference = node

        cons = list(segments[i].constraints)
        quantity = cons[slot].quantity
        cons[slot] = Constraint(
            quantity,
            measure(quantity, reference, i, segments, self.start, self.solved),
            reference)
        segments[i] = replace(segments[i], constraints=cons)
        return self._commit(segments, "reference")

    def add_constraint(self, i, quantity=None):
        """Say one more thing about a segment, which makes it a richer type.

        A line told a second thing becomes an arc, an arc told a third becomes
        a spiral. The new slot is measured off the geometry the segment has
        right now, so saying more about it does not move it.

        `quantity` picks which thing to say; without one the padding order
        chooses, which is what the panel's button does.
        """
        seg = self.segments[i]
        if len(seg.constraints) + 1 not in KIND_OF_COUNT:
            return (f"a segment can carry at most {max(KIND_OF_COUNT)} "
                    "dimensions")
        kind = KIND_OF_COUNT[len(seg.constraints) + 1]
        if quantity is not None and quantity not in self.addable(i):
            return f"{_a(kind)} here has no free slot for {quantity!r}"
        return self._retype(i, list(seg.constraints), kind, "add", quantity)

    def addable(self, i):
        """The quantities a new slot on segment i could take, likeliest first.

        Adding changes the type, and the type decides what the existing slots
        become -- an arc's radius becomes a spiral's starting radius. So the
        free quantities are what the richer type allows minus what the carried
        slots already hold, which is why this asks _carry_over rather than
        looking at the quantities as they read now.
        """
        seg = self.segments[i]
        count = len(seg.constraints) + 1
        if count not in KIND_OF_COUNT:
            return []
        kind = KIND_OF_COUNT[count]
        _, used = _carry_over(list(seg.constraints), kind)
        return [q for q in PAD_ORDER[kind]
                if q in ALLOWED[kind] and q not in used]

    def remove_constraint(self, i, slot):
        """Say one thing less, which makes it a plainer type.

        This one does move the profile: the thing that slot was holding still
        is now free, and the type that takes its place decides it instead.
        """
        seg = self.segments[i]
        if len(seg.constraints) - 1 not in KIND_OF_COUNT:
            return (f"a segment needs at least {min(KIND_OF_COUNT)} "
                    "dimension to have a shape")
        keep = [c for k, c in enumerate(seg.constraints) if k != slot]
        return self._retype(i, keep, KIND_OF_COUNT[len(keep)], "remove")

    def _retype(self, i, keep, kind, what, prefer=None):
        """Fit `keep` to what `kind` can express, then pad it out to the count.

        Quantities are carried across where there is an obvious reading: an
        arc's radius becomes the radius a spiral starts at, and either of a
        spiral's radii becomes the one radius an arc has. Only what has no
        reading at all is dropped -- an angle cannot survive on a line.
        """
        seg = self.segments[i]
        was_continuous = any(is_continuous(c, i) for c in seg.constraints)
        fitted, used = _carry_over(keep, kind)
        for q in ((prefer,) if prefer else ()) + PAD_ORDER[kind]:
            if len(fitted) >= DOF[kind]:
                break
            if q in ALLOWED[kind] and q not in used:
                if q in CONTINUABLE and was_continuous:
                    fitted.append(Constraint(q, 0.0, i))     # keep the intent
                else:
                    fitted.append(Constraint(
                        q, measure(q, None, i, self.segments, self.start,
                                   self.solved)))
                used.add(q)
        return self._commit(
            self._with_segment(i, replace(seg, constraints=fitted)), what)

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

    # ---- holding the downstream still ------------------------------------

    def hold_downstream(self, i):
        """Freeze every segment after i in the shape it has right now.

        The ordinary drag asks the segments after the grabbed one to satisfy
        their own dimensions from wherever segment i now leaves off, and
        refuses the whole gesture when one of them cannot. This is the other
        bargain: downstream keeps its SHAPE exactly, is carried along, and
        the dimensions that say where it sits are re-read afterwards.

        What survives being carried is length and curvature, which is what
        INTRINSIC_FORM says. What does not is x, y, and an angle measured
        across the grabbed segment -- those are re-measured, which changes
        the number while leaving the quantity and the node it is measured
        from exactly as the user wrote them.

        Measured ONCE, here, off the shape the gesture started from. Taking
        it again on every mouse move would let the downstream drift as the
        re-measured numbers were fed back in.

        Returns how many segments are being held.
        """
        after = range(i + 1, len(self.segments))
        held = [self._rigid_form(j, self.solved) for j in after]
        # which slots were joins BEFORE any of this: asking the candidate
        # later would be asking a constraint this gesture has already
        # rewritten, and from the second mouse move on it would say no
        self._joins = {(j, slot)
                       for j in after
                       for slot, c in enumerate(self.segments[j].constraints)
                       if is_continuous(c, j)}
        self._frozen = (i, held) if held else None
        self.rewrote, self.broke = [], []
        return len(held)

    def _rigid_form(self, j, solved):
        """Segment j said in quantities a rigid motion cannot change."""
        return Segment([
            Constraint(q, measure(q, None, j, self.segments, self.start, solved))
            for q in INTRINSIC_FORM[self.segments[j].kind]])

    def _remeasured(self, con, j, solved):
        """`con` with the number it would need to describe where j now is."""
        if callable(con.value):
            return con, False       # it works its own value out; leave it be
        want = measure(con.quantity, con.reference, j, self.segments,
                       self.start, solved)
        if abs(want - float(con.value)) <= REMEASURE_TOL * max(1.0, abs(want)):
            return con, False       # the same number: do not touch what was typed
        return replace(con, value=float(want)), True

    def _solve_after_rigid(self, candidate, i, segment, frozen):
        """Solve from segment i + 1 on with the downstream shapes held.

        Two passes. First the frozen spelling is integrated forward from
        segment i's new end, which cannot fail: there is no inverse problem
        left in it, and each segment's turn is what it always was, so the cap
        it passed before it passes now. Then the dimensions the user actually
        wrote are re-read off that geometry.
        """
        rigid = list(candidate[:i + 1]) + list(frozen)
        compiled = compile_segments(self.start, rigid)
        solved = list(self.solved[:i]) + [segment]
        state = segment.end
        for j in range(i + 1, len(rigid)):
            try:
                state_j = solve_segment(compiled[j], state, solved,
                                        np.radians(MAX_TURN_DEG))
            except SegmentError as e:        # not reachable by construction
                return None, None, (j, str(e)), None
            solved.append(state_j)
            state = state_j.end

        out, rewrote, broke = list(candidate[:i + 1]), [], []
        for j in range(i + 1, len(candidate)):
            cons = []
            for slot, con in enumerate(candidate[j].constraints):
                fresh, moved = self._remeasured(con, j, solved)
                cons.append(fresh)
                if moved:
                    rewrote.append((j, con.quantity))
                    # the one rewrite that changes what was MEANT and not
                    # just the number: holding segment j at the curvature it
                    # had, while the segment before it was reshaped, is what
                    # pulls a G2 join apart. The curve still has no kink in
                    # its tangent -- that is structural -- but its curvature
                    # now steps at this node
                    if ((j, slot) in self._joins
                            and not is_continuous(fresh, j)):
                        broke.append((j, con.quantity))
            out.append(replace(candidate[j], constraints=cons))
        return out, solved, rewrote, broke

    def begin_shape(self, i, fraction, aim="point", keep_length=False):
        """Take hold of segment i, a fraction of the way along it.

        `aim` says what the gesture moves: "point" puts the grabbed point
        where the cursor is, "turn" holds it still and points the end of the
        segment at the cursor instead. `keep_length` holds the segment's
        arclength while it moves, which costs the gesture one of its numbers
        and so changes what it can reach -- see shaping.py.

        The grab is built once and kept for the whole gesture. Nothing
        upstream of the segment can move while it runs, so the hold stays
        valid -- and starting every move from the ORIGINAL shape rather than
        from the last one makes the drag path-independent: go out and come
        back and the profile is exactly where it began.
        """
        return Drag(self.start, self.segments, self.solved, i, fraction, aim,
                    keep_length=keep_length)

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
        if self._frozen is not None and self._frozen[0] == drag.i:
            # the downstream is held in the shape it had when the gesture
            # began, so this cannot be refused by anything after segment i
            candidate, solved, rewrote, broke = self._solve_after_rigid(
                candidate, drag.i, segment, self._frozen[1])
            if solved is None:
                i, msg = rewrote
                return reached, missed, f"would break segment {i} -- {msg}"
            self.rewrote, self.broke = rewrote, broke
        else:
            # Nothing upstream of the dragged segment can have moved, and the
            # segment itself has already been solved from these very numbers to
            # check they mean what the drag meant. So only what comes after it is
            # left to work out -- which matters, because a segment constrained by
            # a position costs a search, and a drag runs this on every mouse move.
            solved, error = self._solve_after(candidate, drag.i, segment)
            if error is not None:
                i, msg = error
                return reached, missed, f"would break segment {i} -- {msg}"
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
        self._frozen, self._joins = None, set()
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
        self._nudging = None     # a fresh nudge starts its own entry
        self._redo.append((list(self.segments), self.solved))
        self.segments, self.solved = self._undo.pop()
        self.error = None           # only solved states ever reach the stacks
        self._notify()
        return True

    def redo(self):
        if not self._redo:
            return False
        self._nudging = None     # a fresh nudge starts its own entry
        self._undo.append((list(self.segments), self.solved))
        self.segments, self.solved = self._redo.pop()
        self.error = None
        self._notify()
        return True
