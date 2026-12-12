#!/usr/bin/env python3
"""
shaping.py -- dragging the curve itself, by changing the numbers behind it.

Solving goes constraints -> shape. Dragging goes the other way: the user puts
a point of the curve somewhere and the constraint VALUES have to follow. There
is one gesture underneath both of the ones the editor offers -- take hold of
the curve at a fraction along a segment and move that point to a target. A
node is that at fraction 1.0, a segment is it at wherever it was grabbed.

What may move is not the segment's degrees of freedom. Those are all spent
already: an arc has two and carries exactly two constraints. What may move is
the subset of its constraints whose VALUES a drag is allowed to rewrite --
anything in "continuous" mode is a relation, not a number, and silently
turning a G2 joint into a corner is not what dragging a node means. A lambda
is not ours to rewrite either. So:

    free = slots holding a plain number, in value mode

and that count, 0 to 3, decides what the gesture feels like. With two, the
point follows the cursor. With one it slides along a one-parameter family,
which is the constraint structure showing through and worth seeing rather
than hiding. With none, nothing moves.

With three -- a spiral carrying three plain numbers -- a point in the plane
leaves one number over, and where that one goes decides how the gesture
feels. Spent on an arbitrary slot it goes into the EXIT DIRECTION, which then
swings about as the point is dragged, and since everything downstream hangs
off that direction the whole profile pivots with it. Spent on holding the
exit direction still instead, the drag is local: the node goes where it is
put and the rest of the profile follows without turning. Turning the exit
direction is then a gesture of its own -- aim="turn" -- which holds the node
and moves the direction, the same three numbers divided the other way.

A drag may also be asked to hold the segment's LENGTH. That is one more row of
the same kind, and it costs one of those numbers wherever it is not already
implied. An arc has one left and its grabbed point then slides along a
one-parameter family -- bending tighter or looser at a fixed arclength, which
is what an inextensible strip does. A spiral has two, and gives up holding its
exit direction to pay for it, so the profile downstream pivots. A line has
none: a line's length IS its shape, and that drag is refused.

The arithmetic is done in the solver's own unknowns, (L, dtheta, A), where
every constraint except x and y is a linear row -- the same rows solve_segment
builds. Type and frozen constraints pin some rows; what is left is an affine
subspace of dimension `free`, and the drag is a tiny least-squares over it.
Each trial costs one evaluate() and no solving at all, so a drag is as cheap
as the single commit at the end of it.

Having found a shape, the values that produce it come from measure(), the same
shape-preserving read used when a reference is dragged from one node to
another. The user keeps the quantities they chose: dragging the tip of the
demo rewrites 'length' and 'y', not some pair the solver found convenient.
"""

import math
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from constraints import compile_segments, is_continuous, measure, plan
from profile import (L_MAX, L_MIN, MAX_TURN_DEG, Solved, State, end_point,
                     evaluate, max_turn, solve_segment)

# rows are  aL * L + aT * dtheta + aA * A = b
TYPE_ROWS = {
    "line": [(0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)],
    "arc": [(0.0, 0.0, 1.0, 0.0)],
    "spiral": [],
}
RANK_TOL = 1e-9
FAITHFUL_TOL = 1e-6       # how exactly the numbers have to mean this shape


def _row(key, target, theta_in):
    """One already-fixed constraint as a row, or None if it is not linear.

    x and y are not: they are what the solver searches for rather than solves
    with. A slot holding one of those can still MOVE in a drag -- it just
    cannot be one of the ones held still.
    """
    if key == "length":
        return (1.0, 0.0, 0.0, target)
    if key == "angle":
        return (0.0, 1.0, 0.0, math.radians(target) - theta_in)
    if key == "kappa":                      # k1 = target
        return (-target, 1.0, 1.0, 0.0)
    if key == "kappa_start":                # k0 = target
        return (-target, 1.0, -1.0, 0.0)
    return None


def _null(rows):
    """The directions left to move in once every row is held still.

    u0 already satisfies all of them -- it IS the current solution -- so the
    null space is the whole of what a drag may search.
    """
    if not rows:
        return np.eye(3)                # a turn drag holds nothing still
    matrix = np.array([r[:3] for r in rows], dtype=float).reshape(len(rows), 3)
    _, sv, vt = np.linalg.svd(matrix)
    rank = int(np.sum(sv > RANK_TOL * max(1.0, sv[0])))
    return vt[rank:].T


def free_slots(segment, at):
    """Which of a segment's constraints a drag may rewrite.

    `at` is the segment's own index, which is what makes a reference count as
    continuity: a radius measured from the node the segment begins at.
    """
    return [k for k, c in enumerate(segment.constraints)
            if not callable(c.value) and not is_continuous(c, at)]


def _unknowns(s):
    """A solved segment as (L, dtheta, A)."""
    return np.array([s.L, 0.5 * (s.k0 + s.k1) * s.L, 0.5 * (s.k1 - s.k0) * s.L])


def _shape(u):
    """(L, k0, k1) from the unknowns, or None where there is no curve."""
    L = float(u[0])
    if not np.isfinite(u).all() or L <= L_MIN:
        return None
    return L, float((u[1] - u[2]) / L), float((u[1] + u[2]) / L)


def _valid(u, scale):
    """Is this a shape the solver would also accept?

    L_MIN and L_MAX bound the solver's SCALED unknown, L / ref -- they are
    ratios, not lengths, so they have to be read against the same yardstick
    the solve will use. Measured against raw model units instead they put a
    hard ceiling of forty on the length of anything dragged, which is why a
    segment used to bend freely and refuse to grow.
    """
    got = _shape(u)
    if got is None:
        return False
    L, k0, k1 = got
    return (L_MIN * scale <= L <= L_MAX * scale
            and max_turn(k0, k1, L) <= math.radians(MAX_TURN_DEG) * (1.0 + 1e-9))


def _point(st, u, fraction):
    """Where the grabbed point lands, for a trial set of unknowns."""
    got = _shape(u)
    if got is None:
        return None
    L, k0, k1 = got
    x, y, _, _ = evaluate(st.x, st.y, st.theta, k0, k1, L, fraction * L)
    return float(x[0]), float(y[0])


def arc_seed(st, target, fraction):
    """The plain arc from the start through the target, as (L, dtheta, A).

    There is exactly one circle tangent to the start direction that passes
    through a given point, and the arc of it that stops there is the shape a
    drag almost always means. It is worth working out because the search that
    follows is LOCAL and the map from shape to point is not one to one: the
    same point is hit again by going the long way round the same circle, half
    a turn further or more. Started only at the shape it has now, the search
    settles on one of those whenever the target is on the far side of
    straight -- a perfectly good root of the residual, a shape the segment is
    not allowed to take, and nowhere near where the cursor was.

    Returned for the whole segment, not the grabbed part: both length and turn
    scale with arclength along an arc, so dividing by the fraction grabbed
    puts the grabbed point on the target.
    """
    if fraction <= 0.0:
        return None
    dx, dy = target[0] - st.x, target[1] - st.y
    c, sn = math.cos(st.theta), math.sin(st.theta)
    a, b = c * dx + sn * dy, -sn * dx + c * dy       # into the start's frame
    if abs(a) < 1e-12 and abs(b) < 1e-12:
        return None
    turn = 2.0 * math.atan2(b, a)
    if abs(b) <= 1e-12 * max(1.0, abs(a)):
        length = abs(a)                              # straight at it
    else:
        length = abs((a * a + b * b) / (2.0 * b) * turn)
    if not math.isfinite(length) or length <= 0.0:
        return None
    return np.array([length / fraction, turn / fraction, 0.0])


def grab_point(solved, fraction):
    """Where a solved segment is, a fraction of the way along it."""
    x, y, _, _ = evaluate(solved.start.x, solved.start.y, solved.start.theta,
                          solved.k0, solved.k1, solved.L, fraction * solved.L)
    return float(x[0]), float(y[0])


class Drag:
    """One grab: what can move, and where the cursor can take it.

    Built once when the gesture starts, then asked for a shape on every mouse
    move. Holding it across the drag is what keeps each move a local step from
    the last one rather than a fresh search -- local, but not only local: see
    at(), which also tries the arc that goes straight to the cursor, because a
    purely local search cannot cross from one way round a circle to the other.
    """

    def __init__(self, start, segments, solved, i, fraction, aim="point",
                 keep_length=False):
        self.reason = None            # why nothing can move, if so
        self.slots = []               # the constraint slots this drag writes
        self.i, self.fraction = i, fraction
        self.aim = aim                # "point": move it. "turn": turn it.
        self.holds_turn = False
        self.keep_length = bool(keep_length)
        self.segments, self.start, self.solved = segments, start, solved
        if not 0 <= i < len(solved):
            self.reason = "that segment has not been solved"
            return
        self.st = solved[i].start
        self.u0 = _unknowns(solved[i])
        self.anchor = grab_point(solved[i], fraction)   # where the grab is now

        try:
            lowered = plan(start, segments)[i]
        except Exception as e:                      # a profile that will not
            self.reason = str(e)                    # plan cannot be dragged
            return

        free = free_slots(segments[i], i)
        if not free:
            self.reason = ("every dimension here is continuous or computed, "
                           "so there is no number for a drag to change")
            return

        rows = list(TYPE_ROWS[segments[i].kind])
        held = [k for k in range(len(segments[i].constraints)) if k not in free]
        movable = list(free)
        for k in held:
            low = lowered[k]
            row = _row(low.key, float(low.fn(solved)), self.st.theta)
            if row is None:
                self.reason = (f"'{low.quantity}' cannot be held still while "
                               "the rest of this segment moves")
                return
            rows.append(row)

        # the one number a point in the plane leaves over, spent on holding
        # the exit direction. dtheta is the second unknown, so that is the
        # row (0, 1, 0) -- as linear as any constraint the solver is given.
        if aim == "turn":
            if keep_length:
                # three residuals -- the node in x and y, and the direction --
                # want three numbers, and the length has taken one of them
                self.reason = ("turning the end of a segment spends all three "
                               "of its numbers, so there is none left over to "
                               "hold the length with")
                return
            if len(movable) != 3:
                self.reason = ("turning the end of a segment needs three "
                               f"numbers to spend, and this one has "
                               f"{len(movable)}")
                return
        elif len(movable) == 3 and not keep_length:
            self.holds_turn = True
            rows.append((0.0, 1.0, 0.0, float(self.u0[1])))

        self.basis = _null(rows)
        if self.basis.shape[1] != len(movable) - (1 if self.holds_turn else 0):
            self.reason = "this segment's dimensions repeat each other"
            return

        # Holding the length is one more row, (1, 0, 0) -- the same row a
        # 'length' constraint lowers to. It goes in AFTER the count above so
        # that check still means what it says: a length already pinned by a
        # held constraint adds no rank, and a row folded in earlier would make
        # that read as the segment's dimensions repeating each other.
        if keep_length:
            rows.append((1.0, 0.0, 0.0, float(self.u0[0])))
            self.basis = _null(rows)
            if not self.basis.shape[1]:
                self.reason = (
                    "a line's length is its shape -- hold it and there is "
                    "nothing left for a drag to move"
                    if segments[i].kind == "line" else
                    "every number this segment has left goes on holding its "
                    "length, so nothing can move")
                return
        self.slots = movable

    def __bool__(self):
        return self.reason is None

    def _scale(self, target):
        """The yardstick the solver will measure this segment's length by.

        _ref_length() builds it from whatever the segment is told: how far the
        end has to go, the length it is given, the lengths around it. The drag
        knows the same things -- the cursor is where the end has to go -- so it
        can ask for the same number instead of a fixed one.
        """
        cand = [self.solved[self.i].L,
                math.dist((self.st.x, self.st.y), target)]
        if self.i:
            cand.append(float(np.mean([h.L for h in self.solved[:self.i]])))
        cand = [v for v in cand if math.isfinite(v) and v > 1e-12]
        return max(cand) if cand else 1.0

    def _feasible(self, t, scale):
        """As far along t as the shape is still one the solver would take.

        Where the whole step is legal this is the step. Where it is not --
        a drag that would turn the segment past its limit, say -- the old
        code halved t until something stuck, which could give up most of a
        legal move to land well short of the limit. Bisecting instead stops
        AT the limit, so the curve follows the cursor until it genuinely
        cannot and then holds there. Each trial is one evaluate(), no solve.
        """
        if _valid(self.u0 + self.basis @ t, scale):
            return t
        lo, hi = 0.0, 1.0              # lo is legal (t = 0 is where it is now)
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            if _valid(self.u0 + self.basis @ (t * mid), scale):
                lo = mid
            else:
                hi = mid
        return t * lo

    def wanted_angle(self, target):
        """Which way the cursor is asking the end to point.

        Measured from the node the handle turns about, and brought to within
        half a turn of where it points now -- so a lever swung right round
        asks for the nearest reading of that direction, not one a whole turn
        away that the segment would have to wind up to reach.
        """
        now = self.st.theta + float(self.u0[1])
        aim = math.atan2(target[1] - self.anchor[1],
                         target[0] - self.anchor[0])
        return now + (aim - now + math.pi) % (2.0 * math.pi) - math.pi

    def at(self, target):
        """Aim the grabbed point at target -- or, for a turn, the exit
        direction at it, with the grabbed point held where it is.

        Returns (values, reached, missed, segment): the new value for each
        slot, where the point actually ended up, how far short of the cursor
        that was (in radians for a turn), and segment i as the SOLVER reads
        those values back -- which is the expensive thing to work out and
        would otherwise be worked out twice, once here and once by whoever
        commits the result.
        """
        if self.reason is not None:
            return None, None, None, None
        tx, ty = target
        scale = self._scale(target)
        want = self.wanted_angle(target) if self.aim == "turn" else None

        if self.aim == "turn":
            # three residuals, three numbers: hold the node, turn the exit.
            # The angle is weighted by a length so that a radian of it counts
            # for about as much as the segment is long, which is what keeps
            # the fit from trading away the node to gain a degree.
            weight = max(float(self.u0[0]), 1e-9)

            def residual(t):
                u = self.u0 + self.basis @ t
                got = _point(self.st, u, self.fraction)
                if got is None:
                    return np.array([1e6, 1e6, 1e6])
                return np.array([got[0] - self.anchor[0],
                                 got[1] - self.anchor[1],
                                 weight * (self.st.theta + float(u[1]) - want)])
        else:
            def residual(t):
                got = _point(self.st, self.u0 + self.basis @ t, self.fraction)
                if got is None:
                    return np.array([1e6, 1e6])
                return np.array([got[0] - tx, got[1] - ty])

        # from where it is, and from the arc that goes straight to the cursor
        starts = [np.zeros(self.basis.shape[1])]
        seed = None if self.aim == "turn" else arc_seed(self.st, target,
                                                        self.fraction)
        if seed is not None:
            starts.append(self.basis.T @ (seed - self.u0))

        t, best = starts[0], math.inf
        for t0 in starts:
            fit = least_squares(residual, t0, method="lm",
                                xtol=1e-10, ftol=1e-10)
            trial = np.asarray(fit.x, dtype=float)
            if not np.isfinite(trial).all():
                continue
            trial = self._feasible(trial, scale)
            miss = float(np.linalg.norm(residual(trial)))
            if miss < best:
                t, best = trial, miss

        # Walk back towards where it was until the shape is one the solver
        # would accept AND one the numbers still describe. t = 0 is the
        # current geometry, which is both, so this always lands somewhere.
        values, segment = None, None
        for _ in range(40):
            u = self.u0 + self.basis @ t
            if _valid(u, scale):
                values = self._values(u)
                segment = self._readback(values, u)
                if segment is not None:
                    break
            t = t * 0.5
        else:
            t = np.zeros_like(t)
            values = self._values(self.u0)
            segment = self._readback(values, self.u0)

        u = self.u0 + self.basis @ t
        reached = _point(self.st, u, self.fraction)
        if self.aim == "turn":
            missed = abs(self.st.theta + float(u[1]) - want)
        else:
            missed = math.hypot(reached[0] - tx, reached[1] - ty)
        return values, reached, missed, segment

    def _readback(self, values, u):
        """Segment i as the solver reads these numbers back, or None if that
        is not the shape they were meant to describe.

        It need not be. A pair like (length, y) can be satisfied by two
        different arcs, and nothing promises the solver returns to the one the
        drag had in mind -- cross the fold between them and the segment would
        snap to the other. So the shape is checked against its own numbers,
        and a drag that would cross stops at the fold instead of jumping over
        it. The solve is kept rather than thrown away: it is the same one the
        commit needs.
        """
        cons = list(self.segments[self.i].constraints)
        for slot, value in values.items():
            cons[slot] = replace(cons[slot], value=float(value))
        candidate = list(self.segments)
        candidate[self.i] = replace(candidate[self.i], constraints=cons)
        try:
            compiled = compile_segments(self.start, candidate)
            got = solve_segment(compiled[self.i], self.st, self.solved[:self.i],
                                math.radians(MAX_TURN_DEG))
        except Exception:
            return None
        want = _point(self.st, u, self.fraction)
        here = grab_point(got, self.fraction)
        if math.dist(here, want) > FAITHFUL_TOL * max(1.0, abs(u[0])):
            return None
        # and the length, which the grabbed point does not pin on its own:
        # a shape that agrees about the point while being a different length
        # is the fold under another name, and when the gesture is holding the
        # length it is the one thing it promised not to change
        if abs(float(got.L) - float(u[0])) > FAITHFUL_TOL * max(1.0, abs(u[0])):
            return None
        # and the same for where it ends up pointing: a turn is a gesture of
        # its own now, and a shape that agrees about the point while winding
        # a different way to get there is the fold under another name
        turn = abs((got.end.theta - self.st.theta) - float(u[1]))
        return got if turn <= FAITHFUL_TOL * max(1.0, abs(float(u[1]))) else None

    def _values(self, u):
        """The numbers that produce this shape, in the quantities the slots
        actually hold -- not in whatever the solver found convenient."""
        L, k0, k1 = _shape(u)
        ex, ey, eth = end_point(self.st, k0, k1, L)
        candidate = Solved(self.segments[self.i], self.st,
                           State(ex, ey, eth, k1), L, k0, k1, "drag",
                           k0 - self.st.kappa)
        history = list(self.solved[:self.i]) + [candidate]
        values = {}
        for slot in self.slots:
            constraint = self.segments[self.i].constraints[slot]
            values[slot] = measure(constraint.quantity, constraint.reference,
                                   self.i, self.segments, self.start, history)
        return values
