#!/usr/bin/env python3
"""
constraints.py -- declarative constraints for profile.py.

A constraint says one thing:

    <quantity> of this segment, measured against <reference node>, is <value>

and it lowers onto the callable constraints that profile.py already understands,
so the solver is untouched.

Nodes
    A chain of n segments has n + 1 nodes. Node i is the end of segment i - 1 and
    the start of segment i. Node 0 is the start State of the whole profile.

References -- only three forms
    0               node 0, the datum of the whole profile; any
                    earlier node is written the same way
    "<name>"        the end node of the segment with that name; it must already
                    be solved, i.e. appear earlier in the chain

    There is no absolute frame: every quantity is a difference against its
    reference node. With the usual start State (origin, theta = 0, kappa = 0),
    a reference of node 0 reproduces plain absolute values -- and moving or
    rotating the start State carries the whole profile with it.

Quantities (default reference in brackets)
    length            [own]    arc length from the reference node to the END of
                               this segment. From its own start node that is just this
                               segment's own length; from node 0 it is the total
                               length of the profile so far, so a segment can be
                               told to end at a given overall length.
    angle             [0]      tangent angle. From its own start node, the turn.
    x, y              [0]      coordinates, in world axes.
    radius            [0]      an arc's radius. The curvature is its inverse,
                               with radius 0 meaning straight rather than
                               infinitely tight.
    radius_end        [0]      a spiral's radius at its END node.
    radius_start      [0]      a spiral's radius at its start node, on this
                               segment's side of it. Against its own start node it is therefore
                               the jump at that node, so C("radius_start", 0.0,
                               its own start node) means "same radius arriving and leaving" --
                               that is, stay G2.

Degrees of freedom -- a segment takes exactly as many constraints as it has
    line 1, arc 2, spiral 3.

Values
    A value is a number, or a callable f(solved) -> float receiving the segments
    solved so far. The reference offset is applied on top of whatever it returns,
    so C("y", f, 0) with the usual datum is the raw escape hatch.
"""

from dataclasses import dataclass, field
from typing import Callable, Union

import numpy as np

import profile as _profile
from profile import State  # re-exported for convenience


class _Ref:
    """Sentinel for a node reference that is not a segment name."""

    def __init__(self, label):
        self.label = label

    def __repr__(self):
        return self.label


# Not a reference anyone writes or picks: only the DEFAULT for `length`, so
# that a bare Constraint("length", 12) still says "this segment is 12 long"
# rather than "the profile is 12 long by the time it ends". Lowering turns it
# into the segment's own start node and it is never stored.
_OWN = _Ref("own start node")

Value = Union[float, Callable]


# quantity -> (solver key, default reference)
# A radius of zero means a straight piece, not an infinitely tight one. That is
# not mathematically right, but it is what a user means by "0", and it makes the
# whole real line usable: R and 1/R are a bijection with 0 <-> 0.
R_MAX = 1e6                 # anything straighter than this counts as straight


def to_radius(kappa):
    return 0.0 if abs(kappa) * R_MAX <= 1.0 else 1.0 / kappa


def to_curvature(radius):
    return 0.0 if abs(radius) * R_MAX <= 1.0 else 1.0 / radius


# How fine a number the editor keeps. The panel's spin boxes hold this many
# decimals, so it is the finest thing a user can type -- and therefore the
# finest thing worth showing anywhere. Below it is arithmetic residue, not a
# number anyone meant.
DECIMALS = 4


def as_text(value):
    """A value as text, the one way, for the panel and the canvas both.

    Rounding BEFORE formatting is the whole point. A dimension measured off
    a shape that already runs straight up comes out at 1.2e-15 rather than
    0, because that is what the cosine of a right angle is in binary. A
    plain format prints that in full, so the canvas read 1.225e-15 where the
    panel -- whose spin box rounds first -- read 0: the same number with two
    answers, and the absurd one on the drawing. Round first and they agree.

    Adding zero folds -0.0 back to 0.0, so a tiny negative reads as "0" and
    not as "-0".
    """
    return f"{round(float(value), DECIMALS) + 0.0:.12g}"


QUANTITIES = {
    "length":        ("length",      _OWN),
    "angle":         ("angle",       0),
    "x":             ("x",           0),
    "y":             ("y",           0),
    "radius":        ("kappa",       0),       # arc: one radius throughout
    "radius_start":  ("kappa_start", 0),       # spiral: at its start node
    "radius_end":    ("kappa",       0),       # spiral: at its end node
}

# The radius family. In the UI these take only two forms -- an absolute value,
# or continuity with the previous segment (value 0 at the segment's own start
# node) -- although the model itself would accept any reference.
RADIUS_QUANTITIES = ("radius", "radius_start", "radius_end")

# Only these can be continuous. A continuous slot is one measured from the
# segment's OWN start node, which says "no jump where I begin" -- real G2 with
# whatever came before. radius_end sits at the far node, where continuity is
# the next segment's business, not this one's.
CONTINUABLE = ("radius", "radius_start")


def is_continuous(constraint, at):
    """A radius slot tied to the previous segment rather than to a number.

    `at` is the index of the segment holding it, because that is what makes a
    node index mean "where I begin": for a constraint on segment i it is node
    i, and nothing about the constraint alone can say so.
    """
    return (constraint.quantity in CONTINUABLE
            and constraint.reference == at
            and not callable(constraint.value)
            and float(constraint.value) == 0.0)

DOF = {"line": 1, "arc": 2, "spiral": 3}
KIND_OF_COUNT = {count: kind for kind, count in DOF.items()}

ALLOWED = {
    "line":   {"length", "x", "y"},
    "arc":    {"length", "angle", "radius", "x", "y"},
    "spiral": {"length", "angle", "radius_start", "radius_end", "x", "y"},
}


def _a(kind):
    return ("an " if kind[0] in "aeiou" else "a ") + kind


@dataclass
class Constraint:
    quantity: str
    value: Value
    reference: Union[_Ref, int] = None      # None -> the quantity's default

@dataclass
class Segment:
    """A piece of profile, and everything said about it.

    What TYPE it is does not appear here, because it is not a separate thing
    to decide. A segment has three unknowns -- a length and two curvatures --
    and the type is whatever supplies the ones the constraints do not: say one
    thing and the other two rows have to come from somewhere, so it is
    straight; say two and one row is left, so the curvature is constant; say
    three and nothing is left over, so the curvature is free to vary.

    So the count decides the type, and it is read off rather than stored.
    There is no way to hold a segment that claims to be an arc while carrying
    three constraints, because there is nowhere to write such a claim down.
    """

    constraints: list = field(default_factory=list)

    @property
    def kind(self):
        return KIND_OF_COUNT.get(len(self.constraints), "?")


class ProfileError(Exception):
    """A constraint that cannot be lowered: bad quantity, reference or count."""

    def __init__(self, index, message):
        super().__init__(message)
        self.index = index


# =============================================================================
# Node lookup, at solve time
# =============================================================================

def _node_state(solved, q, start):
    """State at node q, given the segments solved so far."""
    return start if q == 0 else solved[q - 1].end


def _node_s(solved, q):
    """Arc length from node 0 to node q."""
    return float(sum(solved[j].L for j in range(q)))


# =============================================================================
# Lowering
# =============================================================================

def _node_index(ref, i, quantity):
    """Which node does `ref` denote, for the segment at index i?

    Almost always a plain node index. Node 0, the datum the whole profile
    hangs off, is written 0 like any other; it never moves, so it needs no
    name of its own.

    Indices move when the profile is edited, so inserting and deleting
    renumber them -- see ProfileModel. What a reference to a segment's own
    start node should do when something is inserted directly in front of it
    is still open; today it stays on the node it names.
    """
    if ref is _OWN:                 # the default for `length`, never stored
        return i
    if isinstance(ref, int) and not isinstance(ref, bool):
        if not 0 <= ref <= i:
            raise ProfileError(i, f"{quantity!r} references node {ref}, which is "
                                  "not solved yet -- a dimension can only look "
                                  f"back, so at most node {i} here")
        return ref
    raise ProfileError(i, f"{quantity!r} has reference {ref!r}; use the index "
                          "of an earlier node")


@dataclass
class Lowered:
    """A constraint with its reference resolved -- what the solver and the
    annotator both work from."""
    quantity: str
    key: str                 # the solver's own constraint key
    value: Value             # as declared: a number or f(solved) -> float
    ref_node: int            # node index the quantity is measured against
    ref_label: str           # the node index
    at_node: int             # node the quantity belongs to
    fn: Callable             # f(solved) -> the value the solver wants

    def realized(self, solved):
        """The declared value, with any callable evaluated."""
        return float(self.value(solved)) if callable(self.value) else float(self.value)


def _lower(con, i, start):
    """One Constraint -> one Lowered."""
    key, default = QUANTITIES[con.quantity]
    ref = con.reference if con.reference is not None else default
    q = _node_index(ref, i, con.quantity)
    label = ref.label if isinstance(ref, _Ref) else ref
    # curvature_start belongs to this segment's start node, everything else to
    # its end node
    at = i if con.quantity == "radius_start" else i + 1

    if callable(con.value):
        val = con.value
    else:
        val = lambda h, v=float(con.value): v

    if con.quantity == "length":
        # arc length from node q to the end of this segment, minus what is
        # already covered between node q and this segment's start node
        fn = lambda h: val(h) + _node_s(h, q) - _node_s(h, i)
    elif con.quantity == "angle":
        fn = lambda h: val(h) + np.degrees(_node_state(h, q, start).theta)
    elif con.quantity == "x":
        fn = lambda h: val(h) + _node_state(h, q, start).x
    elif con.quantity == "y":
        fn = lambda h: val(h) + _node_state(h, q, start).y
    else:
        # radius / radius_start: the value is a difference of RADII, so that
        # radius_start = 0 at its own start node still says "same radius arriving and
        # leaving", which is exactly G2
        fn = lambda h: to_curvature(
            to_radius(_node_state(h, q, start).kappa) + val(h))
    return Lowered(con.quantity, key, con.value, q, label, at, fn)


def plan(start, segments):
    """Resolve every constraint. Returns one list of Lowered per segment."""
    out = []
    for i, seg in enumerate(segments):
        if len(seg.constraints) not in KIND_OF_COUNT:
            raise ProfileError(
                i, f"a segment takes {min(KIND_OF_COUNT)} to "
                   f"{max(KIND_OF_COUNT)} dimensions, but "
                   f"{len(seg.constraints)} were given")
        lowered, seen = [], set()
        for con in seg.constraints:
            if con.quantity not in QUANTITIES:
                raise ProfileError(i, f"unknown quantity {con.quantity!r}; "
                                      f"known: {sorted(QUANTITIES)}")
            if con.quantity not in ALLOWED[seg.kind]:
                # the count made this segment what it is, so say that rather
                # than blame a type the user never picked
                raise ProfileError(
                    i, f"{con.quantity!r} does not apply to "
                       f"{_a(seg.kind)}, which is what {len(seg.constraints)} "
                       f"dimensions make this; allowed here: "
                       f"{sorted(ALLOWED[seg.kind])}")
            low = _lower(con, i, start)
            if low.key in seen:
                raise ProfileError(i, f"{con.quantity!r} is constrained twice")
            seen.add(low.key)
            lowered.append(low)
        out.append(lowered)
    return out


def compile_segments(start, segments):
    """Declarative segments -> profile.Segment with callable constraints."""
    return [_profile.Segment(seg.kind, {l.key: l.fn for l in p})
            for seg, p in zip(segments, plan(start, segments))]


def measure(quantity, reference, i, segments, start, solved):
    """The value (quantity, reference) needs in order to reproduce the geometry
    currently solved for segment i.

    Re-seeding a slot with this when its quantity or reference is changed makes
    the swap shape-preserving: the other constraints are untouched and the system
    is square, so the shape in front of the user is still a solution. It is also
    the "freeze" operation -- moving a constraint onto node 0 with
    this value keeps the geometry and drops the dependency.
    """
    if quantity not in QUANTITIES:
        raise ProfileError(i, f"unknown quantity {quantity!r}")
    ref = reference if reference is not None else QUANTITIES[quantity][1]
    q = _node_index(ref, i, quantity)
    at = i if quantity == "radius_start" else i + 1

    if quantity == "length":
        return _node_s(solved, at) - _node_s(solved, q)
    here, there = _node_state(solved, at, start), _node_state(solved, q, start)
    if quantity == "angle":
        return float(np.degrees(here.theta - there.theta))
    if quantity == "x":
        return here.x - there.x
    if quantity == "y":
        return here.y - there.y
    kappa = solved[at].k0 if quantity == "radius_start" else solved[at - 1].k1
    return to_radius(kappa) - to_radius(there.kappa)


def solve_profile(start, segments, max_turn_deg=_profile.MAX_TURN_DEG):
    """Compile and solve. Returns (solved, error) exactly like solve_chain."""
    try:
        compiled = compile_segments(start, segments)
    except ProfileError as e:
        return [], (e.index, str(e))
    return _profile.solve_chain(start, compiled, max_turn_deg)
