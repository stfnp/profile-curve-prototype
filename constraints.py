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
    START           node 0, the datum of the whole profile
    PREV            this segment's own start node
    "<name>"        the end node of the segment with that name; it must already
                    be solved, i.e. appear earlier in the chain

    There is no absolute frame: every quantity is a difference against its
    reference node. With the usual start State (origin, theta = 0, kappa = 0),
    a reference of START reproduces plain absolute values -- and moving or
    rotating the start State carries the whole profile with it.

Quantities (default reference in brackets)
    length            [PREV]   arc length from the reference node to the END of
                               this segment. With PREV that is just this
                               segment's own length; with START it is the total
                               length of the profile so far, so a segment can be
                               told to end at a given overall length.
    angle             [START]  tangent angle. With PREV this is the turn.
    x, y              [START]  coordinates, in world axes.
    radius            [START]  an arc's radius. The curvature is its inverse,
                               with radius 0 meaning straight rather than
                               infinitely tight.
    radius_end        [START]  a spiral's radius at its END node.
    radius_start      [START]  a spiral's radius at its START node, on this
                               segment's side of it. Against PREV it is therefore
                               the jump at that node, so C("radius_start", 0.0,
                               PREV) means "same radius arriving and leaving" --
                               that is, stay G2.

Degrees of freedom -- a segment takes exactly as many constraints as it has
    line 1, arc 2, spiral 3.

Values
    A value is a number, or a callable f(solved) -> float receiving the segments
    solved so far. The reference offset is applied on top of whatever it returns,
    so C("y", f, START) with the usual datum is the raw escape hatch.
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


START = _Ref("START")
PREV = _Ref("PREV")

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


QUANTITIES = {
    "length":        ("length",      PREV),
    "angle":         ("angle",       START),
    "x":             ("x",           START),
    "y":             ("y",           START),
    "radius":        ("kappa",       START),   # arc: one radius throughout
    "radius_start":  ("kappa_start", START),   # spiral: at its start node
    "radius_end":    ("kappa",       START),   # spiral: at its end node
}

# The radius family. In the UI these take only two forms -- an absolute value,
# or continuity with the previous segment (value 0 against PREV) -- although the
# model itself would accept any reference.
RADIUS_QUANTITIES = ("radius", "radius_start", "radius_end")

# Only these can be continuous. PREV is the segment's OWN start node, so a
# continuous slot there means "no jump where I begin" -- real G2 with whatever
# came before. radius_end sits at the far node, where continuity is the next
# segment's business, not this one's.
CONTINUABLE = ("radius", "radius_start")


def is_continuous(constraint):
    """A radius slot tied to the previous segment rather than to a number."""
    return (constraint.quantity in CONTINUABLE
            and constraint.reference is PREV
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
    reference: Union[_Ref, str] = None      # None -> the quantity's default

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
    name: str = ""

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

def _node_index(ref, i, names, quantity):
    """Which node does `ref` denote, for the segment at index i?"""
    if ref is START:
        return 0
    if ref is PREV:
        return i
    if isinstance(ref, str):
        if ref not in names:
            raise ProfileError(i, f"{quantity!r} references segment {ref!r}, "
                                  f"which does not exist")
        j = names[ref]
        if j >= i:
            raise ProfileError(i, f"{quantity!r} references segment {ref!r}, which is "
                                  "not solved yet -- a constraint can only look back")
        return j + 1
    raise ProfileError(i, f"{quantity!r} has reference {ref!r}; use START, PREV "
                          "or the name of an earlier segment")


@dataclass
class Lowered:
    """A constraint with its reference resolved -- what the solver and the
    annotator both work from."""
    quantity: str
    key: str                 # the solver's own constraint key
    value: Value             # as declared: a number or f(solved) -> float
    ref_node: int            # node index the quantity is measured against
    ref_label: str           # "START", "PREV" or the segment name
    at_node: int             # node the quantity belongs to
    fn: Callable             # f(solved) -> the value the solver wants

    def realized(self, solved):
        """The declared value, with any callable evaluated."""
        return float(self.value(solved)) if callable(self.value) else float(self.value)


def _lower(con, i, names, start):
    """One Constraint -> one Lowered."""
    key, default = QUANTITIES[con.quantity]
    ref = con.reference if con.reference is not None else default
    q = _node_index(ref, i, names, con.quantity)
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
        # radius_start = 0 against PREV still says "same radius arriving and
        # leaving", which is exactly G2
        fn = lambda h: to_curvature(
            to_radius(_node_state(h, q, start).kappa) + val(h))
    return Lowered(con.quantity, key, con.value, q, label, at, fn)


def plan(start, segments):
    """Resolve every constraint. Returns one list of Lowered per segment."""
    names = {}
    for j, seg in enumerate(segments):
        if seg.name:
            if seg.name in names:
                raise ProfileError(j, f"duplicate segment name {seg.name!r}")
            names[seg.name] = j

    out = []
    for i, seg in enumerate(segments):
        if len(seg.constraints) not in KIND_OF_COUNT:
            raise ProfileError(
                i, f"a segment takes {min(KIND_OF_COUNT)} to "
                   f"{max(KIND_OF_COUNT)} constraints, but "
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
                       f"constraints make this; allowed here: "
                       f"{sorted(ALLOWED[seg.kind])}")
            low = _lower(con, i, names, start)
            if low.key in seen:
                raise ProfileError(i, f"{con.quantity!r} is constrained twice")
            seen.add(low.key)
            lowered.append(low)
        out.append(lowered)
    return out


def compile_segments(start, segments):
    """Declarative segments -> profile.Segment with callable constraints."""
    return [_profile.Segment(seg.kind, {l.key: l.fn for l in p}, seg.name)
            for seg, p in zip(segments, plan(start, segments))]


def measure(quantity, reference, i, segments, start, solved):
    """The value (quantity, reference) needs in order to reproduce the geometry
    currently solved for segment i.

    Re-seeding a slot with this when its quantity or reference is changed makes
    the swap shape-preserving: the other constraints are untouched and the system
    is square, so the shape in front of the user is still a solution. It is also
    the "freeze" operation -- moving a constraint from a named node to START with
    this value keeps the geometry and drops the dependency.
    """
    if quantity not in QUANTITIES:
        raise ProfileError(i, f"unknown quantity {quantity!r}")
    names = {s.name: j for j, s in enumerate(segments) if s.name}
    ref = reference if reference is not None else QUANTITIES[quantity][1]
    q = _node_index(ref, i, names, quantity)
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
