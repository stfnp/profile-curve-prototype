#!/usr/bin/env python3
"""
profile_g1.py -- G1 profile curve: tangent continuous, curvature free at every node.

Prototype of the simplified scheme. Each segment inherits position and tangent
angle from its predecessor; curvature is NOT inherited, so every segment type has
a fixed number of degrees of freedom and takes exactly that many constraints:

    line     1   (L)                        curvature is 0 throughout
    arc      2   (L, kappa)                 curvature constant
    spiral   3   (L, kappa_start, kappa_end) curvature linear in arc length

Every segment is therefore a square system -- no optimisation, no weights, no
escalation. Continuity of curvature is still available when you want it: write it
as a constraint, e.g. kappa_start = lambda h: h[-1].k1.

The unknowns
    Each segment is written in (L, dtheta, A):
        theta(s) = theta_in + k0 s + (k1 - k0)/(2 L) s^2
        dtheta   = (k0 + k1) L / 2     total turning over the segment
        A        = (k1 - k0) L / 2     bend: how far the curvature ramps
    so  k0 = (dtheta - A)/L  and  k1 = (dtheta + A)/L.

    In these variables EVERY constraint except x and y is linear:
        length        L = L_t
        angle/turn    dtheta = turn_t
        kappa         dtheta + A = kappa_t * L
        kappa_start   dtheta - A = kappa_start_t * L
    and each type contributes its own linear equations:
        line          dtheta = 0  and  A = 0
        arc           A = 0
        spiral        --

    So a segment is always k linear equations plus (3 - k) positional ones:
        k = 3   explicit 3x3 solve
        k = 2   1D search along a line in (L, dtheta, A)
        k = 1   2D search on a plane      (this subsumes G1 Hermite)
    k = 0 cannot occur: there are only two positional constraints.

Constraint keys (all refer to the END of the segment unless noted)
    length              arc length L
    angle               absolute tangent angle [deg]
    turn                change of tangent angle over the segment [deg]
    kappa / radius      curvature / radius at the end
    kappa_start / radius_start   curvature at the start (spiral only; an arc's
                        curvature is constant, so use kappa / radius)
    x, y                end coordinates
Values are numbers or callables f(history) -> float, where history is the list of
segments already solved.

Branch selection (deterministic)
    A segment must not turn more than MAX_TURN_DEG away from its start tangent
    (no loops). Among the remaining solutions the one with the smallest L wins;
    if L is fixed by the constraints, the smallest |dtheta|.

Requires numpy and scipy. Drawing lives in plots.py.
"""

from dataclasses import dataclass, field
from itertools import product
import numpy as np
from scipy.optimize import brentq, least_squares, minimize_scalar

MAX_TURN_DEG = 180.0      # max |theta(s) - theta_start| within one segment
N_GAUSS = 32              # quadrature points per segment

# search box for the scaled unknowns (L/ref, dtheta, A)
L_MIN, L_MAX = 1e-4, 40.0
A_MAX = 8.0 * np.pi
TOUCH_TOL = 1e-9     # a target the curve grazes rather than crosses
N_SCAN = 6000             # samples along a line  (k = 2)
N_GRID = 90               # samples per axis on a plane  (k = 1)


# =============================================================================
# Data types
# =============================================================================

@dataclass
class State:
    x: float
    y: float
    theta: float   # rad
    kappa: float


@dataclass
class Segment:
    kind: str                      # "line", "arc", "spiral"
    constraints: dict = field(default_factory=dict)
    name: str = ""


@dataclass
class Solved:
    segment: Segment
    start: State
    end: State
    L: float
    k0: float                      # curvature at s = 0 (after the jump)
    k1: float                      # curvature at s = L
    method: str
    jump: float = 0.0              # k0 minus the curvature coming in


class SegmentError(Exception):
    pass


# =============================================================================
# Geometry
# =============================================================================

_T, _W = np.polynomial.legendre.leggauss(N_GAUSS)
_U, _W = 0.5 * (_T + 1.0), 0.5 * _W


def evaluate(x0, y0, th0, k0, k1, L, s):
    """Curve with curvature linear from k0 to k1 over length L, evaluated at s."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    dk = (k1 - k0) / L
    ss = s[:, None] * _U[None, :]
    th = th0 + k0 * ss + 0.5 * dk * ss**2
    x = x0 + s * (np.cos(th) @ _W)
    y = y0 + s * (np.sin(th) @ _W)
    return x, y, th0 + k0 * s + 0.5 * dk * s**2, k0 + dk * s


def end_point(st, k0, k1, L):
    x, y, th, _ = evaluate(st.x, st.y, st.theta, k0, k1, L, L)
    return x[0], y[0], th[0]


def max_turn(k0, k1, L):
    """max over s in [0, L] of |theta(s) - theta(0)|."""
    f = lambda s: k0 * s + 0.5 * (k1 - k0) / L * s**2
    cand = [abs(f(L))]
    if k1 != k0:
        s_star = -k0 * L / (k1 - k0)
        if 0.0 < s_star < L:
            cand.append(abs(f(s_star)))
    return max(cand)


# --- array versions of the two above, for the scans in _solve --------------
# The searches evaluate thousands of candidate (L, k0, k1) triples; doing that
# one Python call at a time dominates the solve time.

def end_points(st, k0, k1, L):
    """End points of many arcs at once. Same quadrature as evaluate()."""
    k0, k1, L = (np.asarray(v, dtype=float) for v in (k0, k1, L))
    dk = (k1 - k0) / L
    ss = L[:, None] * _U[None, :]
    th = st.theta + k0[:, None] * ss + 0.5 * dk[:, None] * ss**2
    return (st.x + L * (np.cos(th) @ _W),
            st.y + L * (np.sin(th) @ _W),
            st.theta + k0 * L + 0.5 * dk * L**2)


def max_turns(k0, k1, L):
    """max_turn() over arrays."""
    k0, k1, L = (np.asarray(v, dtype=float) for v in (k0, k1, L))
    diff = k1 - k0
    out = np.abs(0.5 * (k0 + k1) * L)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(diff != 0.0, -k0 * L / diff, np.nan)
        inner = np.isfinite(s) & (s > 0.0) & (s < L)
        peak = np.abs(k0 * s + 0.5 * diff / L * s**2)
    return np.where(inner, np.maximum(out, peak), out)


# =============================================================================
# Constraints
# =============================================================================

DOF = {"line": 1, "arc": 2, "spiral": 3}

ALLOWED = {
    "line":   {"length", "x", "y"},
    "arc":    {"length", "angle", "turn", "kappa", "radius", "x", "y"},
    "spiral": {"length", "angle", "turn", "kappa", "radius",
               "kappa_start", "radius_start", "x", "y"},
}


def _a(kind):
    return ("an " if kind[0] in "aeiou" else "a ") + kind


def _curvature(c, key_k, key_r):
    if key_k in c and key_r in c:
        raise SegmentError(f"give either '{key_k}' or '{key_r}', not both")
    if key_k in c:
        return c[key_k]
    if key_r in c:
        r = c[key_r]
        return 0.0 if np.isinf(r) else 1.0 / r
    return None


def _ref_length(st, c, history):
    """Characteristic length, used to keep the unknowns O(1)."""
    cand = []
    if "x" in c:
        cand.append(abs(c["x"] - st.x))
    if "y" in c:
        cand.append(abs(c["y"] - st.y))
    if "x" in c and "y" in c:
        cand.append(np.hypot(c["x"] - st.x, c["y"] - st.y))
    if "length" in c:
        cand.append(c["length"])
    if history:
        cand.append(float(np.mean([h.L for h in history])))
    cand = [v for v in cand if np.isfinite(v) and v > 1e-12]
    if not cand:
        # Nothing positional to take a scale from. That happens when the one
        # position given is ZERO -- which is exactly what an arc measures
        # when its chord stands square to the axis being asked about, so it
        # is reached by the ordinary act of adding an x dimension to an arc.
        # A curvature still carries a length, the radius it implies, and
        # using it beats falling back to 1.0: with that fallback the search
        # sweeps lengths up to 40 while the curve it is looking for is 150
        # long, finds only the degenerate root at no length at all, and
        # refuses a shape that was sitting right there.
        turn = None
        if "angle" in c:
            turn = np.radians(c["angle"]) - st.theta
        elif "turn" in c:
            turn = np.radians(c["turn"])
        for kk, kr in (("kappa", "radius"), ("kappa_start", "radius_start"),
                       ("kappa_mid", "radius_mid")):
            k = _curvature(c, kk, kr)
            if k is None or not np.isfinite(k) or abs(k) <= 1e-12:
                continue
            # radius TIMES turn, where there is a turn: that is the arc
            # length itself, which is the scale wanted. The radius alone
            # would be wildly too big for a 4000-radius arc bending a
            # thousandth of a degree, and put the curve under the floor
            # instead of over the ceiling.
            if turn is not None and abs(turn) > 1e-9:
                cand.append(abs(turn) / abs(k))
            else:
                cand.append(1.0 / abs(k))
    return max(cand) if cand else 1.0


def solve_segment(seg, st, history, max_turn_rad):
    kind = seg.kind
    if kind not in DOF:
        raise SegmentError(f"unknown segment type '{kind}' (line, arc or spiral)")

    c = {k: (v(history) if callable(v) else float(v))
         for k, v in seg.constraints.items()}
    bad = set(c) - ALLOWED[kind]
    if bad:
        hint = (" (an arc has constant curvature -- use 'kappa'/'radius')"
                if kind == "arc" and bad & {"kappa_start", "radius_start"} else "")
        raise SegmentError(f"constraint(s) {sorted(bad)} not allowed for {_a(kind)}{hint}")
    if "angle" in c and "turn" in c:
        raise SegmentError("give either 'angle' or 'turn', not both")

    kc = _curvature(c, "kappa", "radius")
    ks = _curvature(c, "kappa_start", "radius_start")
    n = (("length" in c) + ("angle" in c or "turn" in c)
         + (kc is not None) + (ks is not None) + ("x" in c) + ("y" in c))
    if n != DOF[kind]:
        raise SegmentError(f"{_a(kind)} has {DOF[kind]} degree(s) of freedom, but "
                           f"{n} constraint(s) were given: {sorted(c)}")

    turn_target = None
    if "angle" in c:
        turn_target = np.radians(c["angle"]) - st.theta
    elif "turn" in c:
        turn_target = np.radians(c["turn"])

    ref = _ref_length(st, c, history)

    # rows are  aL * (L/ref) + aT * dtheta + aA * A = b
    lin, pos = [], []
    if kind == "line":
        lin.append((0.0, 1.0, 0.0, 0.0, "line: turn = 0"))
        lin.append((0.0, 0.0, 1.0, 0.0, "line: curvature = 0"))
    elif kind == "arc":
        lin.append((0.0, 0.0, 1.0, 0.0, "arc: curvature constant"))
    if "length" in c:
        lin.append((1.0, 0.0, 0.0, c["length"] / ref, "length"))
    if turn_target is not None:
        lin.append((0.0, 1.0, 0.0, turn_target, "angle/turn"))
    if kc is not None:
        lin.append((-kc * ref, 1.0, 1.0, 0.0, "kappa"))
    if ks is not None:
        lin.append((-ks * ref, 1.0, -1.0, 0.0, "kappa_start"))
    if "x" in c:
        pos.append(("x", c["x"]))
    if "y" in c:
        pos.append(("y", c["y"]))
    assert len(lin) + len(pos) == 3, (kind, sorted(c))

    return _solve(seg, st, lin, pos, ref, max_turn_rad)


# =============================================================================
# Solver
# =============================================================================

def _unpack(u, ref):
    """(L/ref, dtheta, A) -> (L, k0, k1)."""
    L = u[0] * ref
    return L, (u[1] - u[2]) / L, (u[1] + u[2]) / L


def _scan(st, us, ref, box_lo, box_hi, max_turn_rad):
    """End coordinates for many candidate (L/ref, dtheta, A) rows at once.

    Rows outside the search box, with a non-positive length, or turning past the
    limit come back as NaN -- exactly the rows the scalar in_box()/valid() pair
    rejects one at a time.
    """
    us = np.atleast_2d(us)
    ok = (np.all(us >= box_lo - 1e-12, axis=1) & np.all(us <= box_hi + 1e-12, axis=1)
          & np.all(np.isfinite(us), axis=1))
    L = us[:, 0] * ref
    ok &= L > 0.0
    Ls = np.where(ok, L, 1.0)
    k0, k1 = (us[:, 1] - us[:, 2]) / Ls, (us[:, 1] + us[:, 2]) / Ls
    ok &= max_turns(k0, k1, Ls) <= max_turn_rad * (1.0 + 1e-9)
    x, y, _ = end_points(st, k0, k1, Ls)
    return np.where(ok, x, np.nan), np.where(ok, y, np.nan)


def _solve(seg, st, lin, pos, ref, max_turn_rad):
    box_lo = np.array([L_MIN, -max_turn_rad, -A_MAX])
    box_hi = np.array([L_MAX, max_turn_rad, A_MAX])

    def in_box(u):
        return bool(np.all(u >= box_lo - 1e-12) and np.all(u <= box_hi + 1e-12))

    def valid(u):
        # L_MIN, not merely positive: a length of 1e-15 is positive and
        # still not a curve. That gap is how a segment told x = 0 -- which
        # is what an arc whose chord stands square to the x axis measures --
        # came back as a collapsed thing of no length carrying a curvature
        # of 1e10, instead of the arc that was sitting there all along.
        # Only the floor: the rest of the box is the scan's range to sweep,
        # not a verdict on whether a curve someone already has is real.
        if not (u[0] >= L_MIN and np.all(np.isfinite(u))):
            return False
        L, k0, k1 = _unpack(u, ref)
        return max_turn(k0, k1, L) <= max_turn_rad * (1 + 1e-9)

    def coord(u, which):
        L, k0, k1 = _unpack(u, ref)
        x, y, _ = end_point(st, k0, k1, L)
        return x if which == "x" else y

    def bending(u):
        """This curve's place in the branch order -- see branch_key."""
        L, k0, k1 = _unpack(u, ref)
        return (np.inf, 0.0, 0.0, 0.0) if not (L > 0.0) else branch_key(L, k0, k1)

    def finish(u, method):
        L, k0, k1 = _unpack(u, ref)
        x, y, th = end_point(st, k0, k1, L)
        return Solved(seg, st, State(x, y, th, k1), L, k0, k1, method, k0 - st.kappa)

    M = np.array([r[:3] for r in lin], dtype=float).reshape(len(lin), 3)
    b = np.array([r[3] for r in lin], dtype=float)
    k = len(lin)
    if k and np.linalg.matrix_rank(M, tol=1e-10) < k:
        names = [r[4] for r in lin]
        raise SegmentError(f"constraints {names} are not independent")

    # ---- 3 linear equations: explicit
    if k == 3:
        u = np.linalg.solve(M, b)
        L = u[0] * ref
        if L <= 0:
            raise SegmentError(f"explicit solution has non-positive length L = {L:.4g}")
        if not valid(u):
            raise SegmentError(f"solution turns more than "
                               f"{np.degrees(max_turn_rad):.0f} deg within the segment")
        return finish(u, "explicit")

    u_p = np.linalg.lstsq(M, b, rcond=None)[0]
    N = np.linalg.svd(M)[2][k:]            # orthonormal basis of the null space

    # bounding box of the search box, projected onto the free directions
    corners = np.array(list(product(*zip(box_lo, box_hi))))
    tt = (corners - u_p) @ N.T
    t_lo, t_hi = tt.min(axis=0), tt.max(axis=0)

    # ---- 2 linear equations: 1D search along a line
    if k == 2:
        nvec = N[0]
        which, target = pos[0]
        ts = np.linspace(t_lo[0], t_hi[0], N_SCAN)
        at = lambda t: u_p + t * nvec
        f = lambda t: coord(at(t), which) - target

        vals = _scan(st, u_p + ts[:, None] * nvec[None, :], ref, box_lo, box_hi,
                     max_turn_rad)[0 if which == "x" else 1] - target
        # Which intervals bracket a root, found without walking the scan in
        # Python: at N_SCAN samples that loop costs more than every curve
        # evaluation in the scan put together, and this runs on every solve of
        # every segment constrained by a position.
        pair = np.isfinite(vals[:-1]) & np.isfinite(vals[1:])
        exact = np.flatnonzero(pair & (vals[:-1] == 0.0))
        cross = np.flatnonzero(pair & (vals[:-1] * vals[1:] < 0.0))
        roots = [float(ts[i]) for i in exact]
        roots += [brentq(f, ts[i], ts[i + 1], xtol=1e-14, rtol=1e-14)
                  for i in cross]
        # A crossing bracketed by two valid samples can still land outside
        # the box. When the target is zero -- an arc that ends directly
        # above where it started measures x = 0 -- a curve of no length
        # meets it, so there is a root at L = 0 with the curvature running
        # off to infinity, and brentq finds it. The 2D search has always
        # put its roots through valid(); this one did not, and returned
        # lengths like -2.7e-10 in its place.
        roots = [t for t in roots if valid(at(t))]
        if not roots:
            # A target the curve only touches has no sign change to find: the
            # straight configuration of a segment told its own x is exactly
            # such a point, so "measure it off the shape it has now" would
            # otherwise be refused by the thing that measured it. Fall back to
            # the closest sample and polish it; accept only a true touch.
            good = np.flatnonzero(np.isfinite(vals))
            if len(good):
                j = good[np.argmin(np.abs(vals[good]))]
                lo = ts[max(j - 1, 0)]
                hi = ts[min(j + 1, len(ts) - 1)]
                if hi > lo:
                    best = minimize_scalar(lambda t: abs(f(t)),
                                           bounds=(lo, hi), method="bounded",
                                           options={"xatol": 1e-14})
                    t = float(best.x)
                else:
                    t = float(ts[j])
                if abs(f(t)) <= TOUCH_TOL * max(1.0, abs(target)) \
                        and valid(at(t)):
                    roots = [t]
        if not roots:
            raise SegmentError(_unreachable(which, target, vals, lin))
        return finish(at(min(roots, key=lambda t: bending(at(t)))), "1D root")

    # ---- 1 linear equation: 2D search on a plane
    (w1, t1), (w2, t2) = pos
    xt, yt = (t1, t2) if w1 == "x" else (t2, t1)
    d = np.hypot(xt - st.x, yt - st.y)
    if d < 1e-12:
        raise SegmentError("end point coincides with start point")

    at = lambda t: u_p + t[0] * N[0] + t[1] * N[1]

    def res(t):
        u = at(t)
        if u[0] <= 0:
            return [1e3, 1e3]
        L, k0, k1 = _unpack(u, ref)
        x, y, _ = end_point(st, k0, k1, L)
        return [(x - xt) / d, (y - yt) / d]

    A, B = np.meshgrid(np.linspace(t_lo[0], t_hi[0], N_GRID),
                       np.linspace(t_lo[1], t_hi[1], N_GRID), indexing="ij")
    tv = np.stack([A.ravel(), B.ravel()], axis=1)
    gx, gy = _scan(st, u_p + tv @ N, ref, box_lo, box_hi, max_turn_rad)
    norms = np.hypot((gx - xt) / d, (gy - yt) / d)          # NaN where invalid
    keep = np.isfinite(norms)
    order = np.lexsort((tv[keep, 1], tv[keep, 0], norms[keep]))
    grid = [(norms[keep][j], tv[keep][j, 0], tv[keep][j, 1]) for j in order]

    sols, best = [], None
    for _, a, bb in grid[:25]:
        r = least_squares(res, [a, bb], bounds=(t_lo, t_hi),
                          xtol=1e-15, ftol=1e-15, gtol=1e-15)
        nrm = np.linalg.norm(r.fun)
        if best is None or nrm < best[0]:
            best = (nrm, r.x)
        if nrm < 1e-10 and valid(at(r.x)):
            sols.append(r.x)
    if not sols:
        if best is None:        # the grid found nothing valid to start from
            raise SegmentError(f"end point ({xt:.4g}, {yt:.4g}) not reachable with "
                               f"{[r[4] for r in lin]}; no valid curve at all "
                               f"within the {np.degrees(max_turn_rad):.0f} deg "
                               "turn limit")
        u = at(best[1])
        L, k0, k1 = _unpack(u, ref) if u[0] > 0 else (0.0, 0.0, 0.0)
        if L > 0 and best[0] < 1e-10:
            # a curve does reach the point -- it was rejected for looping, so say
            # that rather than claiming the point itself is out of reach
            raise SegmentError(f"end point ({xt:.4g}, {yt:.4g}) is only reachable "
                               f"by turning {np.degrees(max_turn(k0, k1, L)):.0f} deg "
                               f"within the segment, more than the "
                               f"{np.degrees(max_turn_rad):.0f} deg limit")
        txt = ""
        if L > 0:
            x, y, _ = end_point(st, k0, k1, L)
            txt = f"; closest reachable point ({x:.4g}, {y:.4g})"
        raise SegmentError(f"end point ({xt:.4g}, {yt:.4g}) not reachable with "
                           f"{[r[4] for r in lin]}{txt}")
    return finish(at(min(sols, key=lambda t: bending(at(t)))), "2D root")


# How a branch is chosen when the constraints leave more than one curve.
# It has to be a property of the CURVE and nothing else: a rule that looked
# at the shape the segment happened to have a moment ago would make a saved
# profile reopen as a different one.
def score_energy(L, k0, k1):
    """Bending energy, the integral of curvature squared along the curve."""
    return L * (k0 * k0 + k0 * k1 + k1 * k1) / 3.0


def score_mean_square(L, k0, k1):
    """The same, per unit length -- so it cannot be won by being long."""
    return (k0 * k0 + k0 * k1 + k1 * k1) / 3.0


def score_sharpest(L, k0, k1):
    """The tightest bend anywhere on it."""
    return max(abs(k0), abs(k1))


def score_uniform(L, k0, k1):
    """How far it is from bending the same throughout -- zero for an arc."""
    return abs(k1 - k0)


def score_rate(L, k0, k1):
    """The integral of the RATE of change of curvature, squared."""
    return (k1 - k0) * (k1 - k0) / L


def score_length(L, k0, k1):
    """What the solver used to do: the shortest curve wins."""
    return L


def branch_key(L, k0, k1):
    """How a branch is chosen when the constraints leave more than one.

    How much the curvature CHANGES, first. An arc scores zero, so a segment
    that could be an arc is one -- which is what makes adding a dimension to
    an arc leave the arc where it was, even though the richer type it
    becomes could satisfy the same numbers with a quite different curve.

    Then the shortest curve, which is what this rule used to be on its own.
    Keeping it as the tiebreak makes this a refinement rather than a
    replacement: wherever two branches bend equally unevenly -- which is
    every case the old rule got right -- the answer is the one it already
    gave.

    Measured, not assumed. Over 2160 arc promotions, where the curve should
    never move because the new value was measured off it:

        this rule                      moved 9
        shortest curve (what it was)   moved 64
        bending energy                 moved 153
        sharpest bend                  moved 205
        mean square curvature          moved 287

    Bending energy is the one that reads best and places fourth: it is won
    by being long and gentle, so it walks away from arcs that were fine.
    Dividing by length -- the integral of the rate of change, squared --
    scores identically on promotions but inherits that same bias, and it
    breaks a split in the demo profile by sending a segment somewhere the
    rest of the chain cannot follow.

    The rest of the tuple makes this a TOTAL order. Two curves can score
    the same, and with nothing left to separate them the winner would be
    whichever the scan happened to list first -- which is exactly the bug
    this replaces, and would make a saved profile reopen as a different one.
    """
    return (BRANCH_SCORE(L, k0, k1), L, k0, k1)


BRANCH_SCORE = score_uniform


def _unreachable(which, target, vals, lin):
    ok = np.isfinite(vals)
    if not ok.any():
        return (f"{which} = {target:.4g} not reachable with "
                f"{[r[4] for r in lin]}; no valid curve at all")
    reach = vals + target
    return (f"{which} = {target:.4g} not reachable with {[r[4] for r in lin]}; "
            f"reachable {which}_end range here: "
            f"[{np.nanmin(reach):.4g}, {np.nanmax(reach):.4g}]")


# =============================================================================
# Chain
# =============================================================================

def solve_chain(start, segments, max_turn_deg=MAX_TURN_DEG):
    """Solve segments in order. Returns (solved, error); error is None or (i, msg)."""
    solved, st = [], start
    for i, seg in enumerate(segments):
        try:
            s = solve_segment(seg, st, solved, np.radians(max_turn_deg))
        except SegmentError as e:
            return solved, (i, str(e))
        solved.append(s)
        st = s.end
    return solved, None
