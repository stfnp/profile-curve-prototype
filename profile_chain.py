#!/usr/bin/env python3
"""
profile_chain.py -- prototype of a sequential profile curve built from constraints.

The profile is built outwards, one segment at a time. Each segment starts at the
end of its predecessor and carries constraints that may only reference segments
already solved.

Segment types
    line        straight
    arc         constant curvature
    transition  up to MAX_ARCS clothoid arcs internally; curvature is piecewise
                linear and continuous *inside* the segment

Continuity is inferred, not declared
    Curvature is inherited from the previous segment whenever the constraints can
    be met that way. A curvature jump is used only if they cannot, and it is then
    reported in the output. Segment.start can still force the issue:
        None (default)   infer -- prefer a continuous curvature
        "G2"             forbid a jump
        "G1"             leave the start curvature free
    Giving kappa_start / radius_start sets the start curvature explicitly.

Degrees of freedom
    line            1          (L)
    arc             1          (L)              curvature inherited
    arc             2          (L, kappa)       when two constraints are given
    transition      2m + j     m internal arcs; j = 1 if the start curvature is free
                               (m and j are chosen by the solver, see below)

Constraint keys (all refer to the END of the segment unless noted)
    length              arc length L (total, over all internal arcs)
    angle               absolute tangent angle [deg]
    turn                change of tangent angle over the segment [deg]
    kappa / radius      curvature / radius at the end of the segment
    kappa_start / radius_start   curvature right after the node (forces a jump)
    x, y                end coordinates
A transition accepts any subset of {length, angle|turn, kappa|radius, x, y}.

How a transition is solved -- the escalation ladder
    With n end constraints, the solver walks the rungs (m, j) in order of
    increasing m, with j = 0 (continuous curvature) before j = 1 (free start
    curvature), taking the first rung with 2m + j >= n:
        2m + j == n   square system  -> root find, deterministic branch rule
        2m + j >  n   surplus DOF    -> minimise the shape objective on the
                                        constraint manifold
    If a rung fails (no solution, or the turn limit is exceeded) the next one is
    tried. The diagnostic from the *first* rung is the one reported, because it
    is the most specific.

    m = 1 with a square system is handled by the closed (L, dtheta) formulation
    below, which keeps the detailed reachability diagnostics. Everything else
    goes to the general m-arc solver.

Shape objective (used when a rung has surplus DOF)
    bending energy  int kappa'^2 ds = sum_i (dkappa_i)^2 / L_i, which for
    piecewise-linear curvature is exactly a sum of squares and therefore folds
    straight into the least-squares residual vector, plus a mild preference for
    short segments (bending energy alone is unbounded in the length).
    The constraints are driven to zero by penalty continuation.

The closed (L, dtheta) formulation (line, arc, and square m = 1 transitions)
    The segment is written in the two unknowns (L, dtheta), with dtheta the
    turning angle. Type and continuity add implicit equations (a line has
    dtheta = 0, an arc with inherited curvature has dtheta = kappa_in * L).
    Constraints on length, angle/turn and curvature are LINEAR in (L, dtheta);
    only x and y are nonlinear. That gives:
        2 linear equations        -> explicit solution
        1 linear + 1 position     -> 1D root search along a line in (L, dtheta)
        2 positions               -> 2D root search
    A free start curvature with x + y + angle/turn is G1 Hermite interpolation
    (Bertolazzi & Frego), solved as a 1D root problem.

Branch selection (deterministic)
    Segments must not turn more than MAX_TURN_DEG away from their start tangent
    (no loops). Among the remaining solutions the one with the smallest total
    length is taken; if the length is fixed, the smallest |dtheta|.

If a segment has no solution, a SegmentError explains why and, where possible,
which range of values would be reachable.

Requires numpy, scipy, matplotlib.
"""

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import brentq, least_squares
import matplotlib.pyplot as plt

MAX_TURN_DEG = 180.0      # max |theta(s) - theta_start| within one segment
N_GAUSS = 32              # quadrature points per arc
MAX_ARCS = 3              # internal clothoid arcs available to one transition

# --- general m-arc solver, all in units scaled by the segment's reference length
K_MAX = 50.0              # |kappa| * ref
L_MIN, L_MAX = 1e-3, 50.0  # L / ref
W_LEN = 0.2               # weight of the "keep it short" term in the objective
SHAPE_STEPS = (10.0, 3.0, 1.0)     # constraint weights while the shape is improved
CONS_TOL = 1e-8           # scaled constraint residual accepted as solved
JUMP_TOL = 1e-9           # |dkappa| below this is not called a jump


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
    kind: str                      # "line", "arc", "transition"
    constraints: dict = field(default_factory=dict)
    start: str = None              # None = infer, or "G1" / "G2"
    name: str = ""


@dataclass
class Solved:
    """One internal arc. A line, an arc and a 1-arc transition have exactly one."""
    segment: Segment
    start: State
    end: State
    L: float
    k0: float                      # curvature at s = 0 (after a possible jump)
    k1: float                      # curvature at s = L
    method: str
    jump: float = 0.0              # k0 minus the curvature coming in (first arc only)
    label: str = ""                # display name, "<name>.i" for multi-arc segments


@dataclass
class SegmentResult:
    """All pieces of one input segment. This is what constraint lambdas see."""
    segment: Segment
    pieces: list

    @property
    def start(self):
        return self.pieces[0].start

    @property
    def end(self):
        return self.pieces[-1].end

    @property
    def L(self):
        return sum(p.L for p in self.pieces)


class SegmentError(Exception):
    pass


def pieces(results):
    """Flatten a list of SegmentResult into the individual arcs."""
    return [p for r in results for p in r.pieces]


# =============================================================================
# Geometry
# =============================================================================

_T, _W = np.polynomial.legendre.leggauss(N_GAUSS)
_U, _W = 0.5 * (_T + 1.0), 0.5 * _W


def evaluate(x0, y0, th0, k0, k1, L, s):
    """Curve with curvature linear from k0 to k1 over length L, evaluated at s (array)."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    dk = (k1 - k0) / L
    ss = s[:, None] * _U[None, :]
    th = th0 + k0 * ss + 0.5 * dk * ss**2
    x = x0 + s * (np.cos(th) @ _W)
    y = y0 + s * (np.sin(th) @ _W)
    return x, y, th0 + k0 * s + 0.5 * dk * s**2, k0 + dk * s


def advance(x, y, th, k0, k1, L):
    """End of one clothoid arc, as a plain tuple."""
    xs, ys, ths, _ = evaluate(x, y, th, k0, k1, L, L)
    return xs[0], ys[0], ths[0]


def end_point(st, k0, k1, L):
    return advance(st.x, st.y, st.theta, k0, k1, L)


def max_turn(k0, k1, L):
    """max over s in [0, L] of |theta(s) - theta(0)| for theta quadratic in s."""
    f = lambda s: k0 * s + 0.5 * (k1 - k0) / L * s**2
    cand = [abs(f(L))]
    if k1 != k0:
        s_star = -k0 * L / (k1 - k0)
        if 0.0 < s_star < L:
            cand.append(abs(f(s_star)))
    return max(cand)


def max_turn_chain(ks, Ls):
    """Same, over a whole chain of arcs: max |theta(s) - theta(0)| across the segment."""
    best, th = 0.0, 0.0
    for i, L in enumerate(Ls):
        k0, k1 = ks[i], ks[i + 1]
        dth = 0.5 * (k0 + k1) * L
        cand = [abs(th), abs(th + dth)]
        if k1 != k0:
            s = -k0 * L / (k1 - k0)
            if 0.0 < s < L:
                cand.append(abs(th + k0 * s + 0.5 * (k1 - k0) / L * s**2))
        best = max(best, max(cand))
        th += dth
    return best


# =============================================================================
# Constraint bookkeeping
# =============================================================================

KIND_ALIAS = {"clothoid": "transition", "spiral": "transition"}

ALLOWED = {
    "line":       {"length", "x", "y"},
    "arc":        {"length", "angle", "turn", "x", "y", "kappa", "radius"},
    "transition": {"length", "angle", "turn", "x", "y", "kappa", "radius",
                   "kappa_start", "radius_start"},
}

DOF_TEXT = {
    "line": "a line has 1 DOF (its length)",
    "arc":  "an arc has 1 DOF (its length) with the curvature inherited, "
            "or 2 if it sets its own curvature",
}


def _curvature(c, key_k, key_r):
    if key_k in c and key_r in c:
        raise SegmentError(f"give either '{key_k}' or '{key_r}', not both")
    if key_k in c:
        return c[key_k]
    if key_r in c:
        r = c[key_r]
        return 0.0 if np.isinf(r) else 1.0 / r
    return None


def _n_end(c, kc):
    """Number of constraints acting on the end of the segment."""
    return (("length" in c) + ("angle" in c or "turn" in c)
            + (kc is not None) + ("x" in c) + ("y" in c))


def _ref_length(st, c, history):
    """Characteristic length used to scale the general solver."""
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
    return max(cand) if cand else 1.0


# =============================================================================
# Segment solver -- entry point
# =============================================================================

def solve_segment(seg, st, history, max_turn_rad):
    """Solve one input segment. Returns a SegmentResult holding one or more arcs."""
    kind = KIND_ALIAS.get(seg.kind, seg.kind)
    if kind not in ALLOWED:
        raise SegmentError(f"unknown segment type '{seg.kind}'")
    cont = seg.start.upper() if seg.start else None
    if cont not in (None, "G1", "G2"):
        raise SegmentError(f"start must be None, 'G1' or 'G2', got {seg.start!r}")

    # ---- resolve constraint values (numbers or functions of previous segments)
    c = {k: (v(history) if callable(v) else float(v)) for k, v in seg.constraints.items()}
    bad = set(c) - ALLOWED[kind]
    if bad:
        raise SegmentError(f"constraint(s) {sorted(bad)} not allowed for a {kind}")
    if "angle" in c and "turn" in c:
        raise SegmentError("give either 'angle' or 'turn', not both")

    ks_given = _curvature(c, "kappa_start", "radius_start")
    kc = _curvature(c, "kappa", "radius")
    n = _n_end(c, kc)
    if cont == "G2" and ks_given is not None:
        raise SegmentError("start='G2' forbids a curvature jump, but kappa_start/"
                           "radius_start was given (drop it, or use start=None)")

    turn_target = None
    if "angle" in c:
        turn_target = np.radians(c["angle"]) - st.theta
    elif "turn" in c:
        turn_target = np.radians(c["turn"])

    if kind == "line":
        return _solve_line(seg, st, c, n, cont, history, max_turn_rad)
    if kind == "arc":
        return _solve_arc(seg, st, c, kc, n, cont, turn_target, history, max_turn_rad)
    return _solve_transition(seg, st, c, kc, ks_given, n, cont, turn_target,
                             history, max_turn_rad)


# --- line ---------------------------------------------------------------------

def _solve_line(seg, st, c, n, cont, history, max_turn_rad):
    if n != 1:
        raise SegmentError(f"{DOF_TEXT['line']}, but {n} constraint(s) were given: {sorted(c)}")
    if cont == "G2" and abs(st.kappa) > JUMP_TOL:
        raise SegmentError(f"start='G2' forbids a curvature jump, but the incoming "
                           f"curvature is {st.kappa:.4g} and a line has curvature 0 "
                           "(use start=None, or a transition to run it down first)")
    return SegmentResult(seg, _closed(seg, st, "line", True, 0.0, None, c, None,
                                      history, max_turn_rad))


# --- arc ----------------------------------------------------------------------

def _solve_arc(seg, st, c, kc, n, cont, turn_target, history, max_turn_rad):
    if cont == "G2" and (n != 1 or kc is not None):
        raise SegmentError("start='G2' means the arc inherits its curvature, so it has "
                           f"1 DOF (its length); {n} constraint(s) were given: {sorted(c)}")
    if cont == "G1" and n != 2:
        raise SegmentError("start='G1' means the arc sets its own curvature, so it has "
                           f"2 DOF; {n} constraint(s) were given: {sorted(c)}")
    if n not in (1, 2):
        raise SegmentError(f"{DOF_TEXT['arc']}, but {n} constraint(s) were given: {sorted(c)}")
    if kc is not None and n != 2:
        raise SegmentError("an arc with a given curvature needs one more constraint "
                           "(length, angle/turn, x or y)")
    inherit = (n == 1)
    k0 = st.kappa if inherit else (kc if kc is not None else 0.0)
    return SegmentResult(seg, _closed(seg, st, "arc", inherit, k0, kc, c, turn_target,
                                      history, max_turn_rad))


# --- transition ---------------------------------------------------------------

def _solve_transition(seg, st, c, kc, ks_given, n, cont, turn_target,
                      history, max_turn_rad):
    if n < 1:
        raise SegmentError("a transition needs at least one constraint "
                           "(otherwise its length is arbitrary)")
    if n > 2 * MAX_ARCS + 1:
        raise SegmentError(f"{n} constraints exceed what {MAX_ARCS} clothoid arcs can carry")

    if ks_given is not None or cont == "G2":
        js = [0]                       # start curvature pinned
    elif cont == "G1":
        js = [1]                       # start curvature explicitly free
    else:
        js = [0, 1]                    # infer: prefer continuity, allow a jump if needed
    k0_fixed = st.kappa if ks_given is None else ks_given
    ref = _ref_length(st, c, history)

    first_err = None
    for j in js:
        for m in range(1, MAX_ARCS + 1):
            free = 2 * m + j
            if free < n:
                continue
            try:
                if m == 1 and j == 0 and free == n:
                    arcs = _closed(seg, st, "transition", False, k0_fixed, kc, c,
                                   turn_target, history, max_turn_rad)
                elif (m == 1 and j == 1 and free == n
                        and set(c) >= {"x", "y"} and turn_target is not None):
                    arcs = _hermite(seg, st, c["x"], c["y"], turn_target, max_turn_rad)
                else:
                    arcs = _arcs(seg, st, c, turn_target, kc, k0_fixed, j, m,
                                 free == n, ref, max_turn_rad)
                return SegmentResult(seg, arcs)
            except SegmentError as e:
                if first_err is None:
                    first_err = e
    raise first_err


# =============================================================================
# Closed (L, dtheta) formulation -- line, arc, square 1-arc transition
# =============================================================================

def _closed(seg, st, kind, inherit, k0, kc, c, turn_target, history, max_turn_rad):
    if kind == "line":
        kappas = lambda L, dth: (0.0, 0.0)
    elif kind == "arc":
        kappas = lambda L, dth: (dth / L, dth / L)
    else:
        kappas = lambda L, dth: (k0, 2.0 * dth / L - k0)

    lin, pos = [], []
    if kind == "line":
        lin.append((0.0, 1.0, 0.0, "line: turn = 0"))
    if kind == "arc" and inherit:
        lin.append((-k0, 1.0, 0.0, "arc: curvature inherited"))
    if "length" in c:
        lin.append((1.0, 0.0, c["length"], "length"))
    if turn_target is not None:
        lin.append((0.0, 1.0, turn_target, "angle/turn"))
    if kc is not None and kind != "line":
        slope = kc if kind == "arc" else 0.5 * (k0 + kc)     # dtheta = slope * L
        lin.append((-slope, 1.0, 0.0, "curvature"))
    if "x" in c:
        pos.append(("x", c["x"]))
    if "y" in c:
        pos.append(("y", c["y"]))
    assert len(lin) + len(pos) == 2, (kind, inherit, sorted(c))

    def valid(L, dth):
        if not (L > 0 and np.isfinite(L)):
            return False
        k0_, k1_ = kappas(L, dth)
        return max_turn(k0_, k1_, L) <= max_turn_rad * (1 + 1e-9)

    def finish(L, dth, method):
        k0_, k1_ = kappas(L, dth)
        x, y, th = end_point(st, k0_, k1_, L)
        return [Solved(seg, st, State(x, y, th, k1_), L, k0_, k1_, method,
                       k0_ - st.kappa, seg.name)]

    # ---- 2 linear equations: explicit
    if len(lin) == 2:
        A = np.array([[lin[0][0], lin[0][1]], [lin[1][0], lin[1][1]]])
        b = np.array([lin[0][2], lin[1][2]])
        if abs(np.linalg.det(A)) < 1e-14:
            raise SegmentError(f"constraints {lin[0][3]!r} and {lin[1][3]!r} are dependent "
                               "(e.g. zero curvature sum with a nonzero turn)")
        L, dth = np.linalg.solve(A, b)
        if L <= 0:
            raise SegmentError(f"explicit solution has non-positive length L = {L:.4g}")
        if not valid(L, dth):
            raise SegmentError(f"solution turns more than {np.degrees(max_turn_rad):.0f} deg "
                               "within the segment")
        return finish(L, dth, "explicit")

    coord = lambda L, dth, which: end_point(st, *kappas(L, dth), L)[0 if which == "x" else 1]

    # ---- 1 linear + 1 position: 1D search along the line in (L, dtheta)
    if len(lin) == 1:
        aL, aT, b, _ = lin[0]
        which, target = pos[0]
        start_coord = st.x if which == "x" else st.y
        if abs(aT) > 1e-14:            # dtheta as a function of L, search over L
            ref = max(abs(target - start_coord),
                      np.mean([h.L for h in history]) if history else 0.0, 1.0)
            ts = np.geomspace(1e-6 * ref, 100.0 * ref, 4000)
            to_Ldth = lambda t: (t, (b - aL * t) / aT)
            open_end = True            # the upper end of the L range is only a search limit
        else:                          # L fixed, search over dtheta (smallest |dtheta| wins)
            Lf = b / aL
            if Lf <= 0:
                raise SegmentError(f"length must be positive, got {Lf:.4g}")
            ts = np.linspace(-max_turn_rad, max_turn_rad, 4001)
            to_Ldth = lambda t: (Lf, t)
            open_end = False           # the dtheta range is bounded by the turning limit

        f = lambda t: coord(*to_Ldth(t), which) - target
        vals = np.array([f(t) if valid(*to_Ldth(t)) else np.nan for t in ts])
        roots = []
        for i in range(len(ts) - 1):
            if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]):
                if vals[i] == 0.0:
                    roots.append(ts[i])
                elif vals[i] * vals[i + 1] < 0:
                    roots.append(brentq(f, ts[i], ts[i + 1], xtol=1e-14, rtol=1e-14))
        if not roots:
            ok = np.isfinite(vals)
            if ok.any():
                reach = vals + target
                lo_i, hi_i = np.nanargmin(reach), np.nanargmax(reach)
                mark = lambda i: " (search limit, may be larger)" if open_end and i == len(ts) - 1 else ""
                rng_txt = (f"reachable {which}_end range here: "
                           f"[{reach[lo_i]:.4g}{mark(lo_i)}, {reach[hi_i]:.4g}{mark(hi_i)}]")
            else:
                rng_txt = "no valid curve at all for this constraint"
            raise SegmentError(f"{which} = {target:.4g} not reachable with {lin[0][3]!r}; {rng_txt}")
        t = min(roots, key=abs)       # smallest L, or smallest |dtheta|
        return finish(*to_Ldth(t), "1D root")

    # ---- 2 positions: 2D search over (L, dtheta)
    (w1, t1), (w2, t2) = pos
    xt, yt = (t1, t2) if w1 == "x" else (t2, t1)
    d = np.hypot(xt - st.x, yt - st.y)
    if d < 1e-12:
        raise SegmentError("end point coincides with start point")

    def res(v):
        k0_, k1_ = kappas(v[0], v[1])
        x, y, _ = end_point(st, k0_, k1_, v[0])
        return [(x - xt) / d, (y - yt) / d]

    Ls = np.geomspace(d * (1 + 1e-9), 20 * d, 60)
    dths = np.linspace(-max_turn_rad, max_turn_rad, 121)
    grid = []
    for L in Ls:
        for dth in dths:
            if valid(L, dth):
                grid.append((np.linalg.norm(res((L, dth))), L, dth))
    grid.sort()
    sols, best = [], None
    for _, L, dth in grid[:25]:
        r = least_squares(res, [L, dth], bounds=([d, -max_turn_rad], [np.inf, max_turn_rad]),
                          xtol=1e-15, ftol=1e-15, gtol=1e-15)
        nrm = np.linalg.norm(r.fun)
        if best is None or nrm < best[0]:
            best = (nrm, r.x)
        if nrm < 1e-11 and valid(*r.x):
            sols.append(r.x)
    if not sols:
        k0_, k1_ = kappas(*best[1])
        x, y, _ = end_point(st, k0_, k1_, best[1][0])
        raise SegmentError(f"end point ({xt:.4g}, {yt:.4g}) not reachable from the inherited "
                           f"angle/curvature; closest reachable point ({x:.4g}, {y:.4g})")
    L, dth = min(sols, key=lambda v: v[0])
    return finish(L, dth, "2D root")


def _hermite(seg, st, xt, yt, dtheta, max_turn_rad):
    """G1 Hermite: one clothoid from st to (xt, yt) with total turning dtheta."""
    dx, dy = xt - st.x, yt - st.y
    r = np.hypot(dx, dy)
    if r < 1e-12:
        raise SegmentError("end point coincides with start point")
    phi = np.arctan2(dy, dx)
    phi0 = (st.theta - phi + np.pi) % (2 * np.pi) - np.pi      # start angle relative to chord
    phi1 = phi0 + dtheta
    # theta(t) = phi0 + (d - A) t + A t^2, t in [0, 1]; end on chord <=> int sin theta dt = 0
    Y = lambda A: np.sin(phi0 + (dtheta - A) * _U + A * _U**2) @ _W
    X = lambda A: np.cos(phi0 + (dtheta - A) * _U + A * _U**2) @ _W

    As = np.linspace(-8 * np.pi, 8 * np.pi, 8001)
    vals = np.array([Y(a) for a in As])
    cands = []
    for i in range(len(As) - 1):
        if vals[i] * vals[i + 1] < 0:
            A = brentq(Y, As[i], As[i + 1], xtol=1e-15)
            if X(A) > 0:
                L = r / X(A)
                k0, k1 = (dtheta - A) / L, (dtheta + A) / L
                if max_turn(k0, k1, L) <= max_turn_rad * (1 + 1e-9):
                    cands.append((abs(A - 3 * (phi0 + phi1)), L, k0, k1))
    if not cands:
        raise SegmentError(f"G1 Hermite: no clothoid to ({xt:.4g}, {yt:.4g}) with turn "
                           f"{np.degrees(dtheta):.4g} deg within the "
                           f"{np.degrees(max_turn_rad):.0f} deg limit")
    _, L, k0, k1 = min(cands)
    x, y, th = end_point(st, k0, k1, L)
    return [Solved(seg, st, State(x, y, th, k1), L, k0, k1, "G1 Hermite",
                   k0 - st.kappa, seg.name)]


# =============================================================================
# General m-arc transition solver
# =============================================================================

def _seeds(m, j, k0_fixed, kc, turn_target, c, ref):
    """Scaled starting points: equal lengths, curvature linear across the arcs.

    Both ends of the curvature profile are seeded from whatever is known (the
    inherited/free start curvature, the required end curvature), and the interior
    knots are bowed by w * sin(pi t), which leaves both ends untouched. One bow
    value is computed so that the mean curvature produces the required turn --
    without it, a segment with `length` and `kappa` both pinned would get a
    single seed and land wherever that one basin happens to be.
    """
    t = np.arange(m + 1) / m
    bow_basis = np.sin(np.pi * t)
    mean_bow = np.mean(0.5 * (bow_basis[:-1] + bow_basis[1:]))

    Ltots = [c["length"] / ref] if "length" in c else [0.6, 1.0, 1.8, 3.2]
    heads = ([k0_fixed * ref] if not j else
             [k0_fixed * ref, k0_fixed * ref + 3.0, k0_fixed * ref - 3.0])
    tails = [kc * ref] if kc is not None else [-6.0, -2.0, 0.0, 2.0, 6.0]
    base_bows = [0.0] if m == 1 else [0.0, 3.0, -3.0, 8.0, -8.0]

    out = []
    for Ltot in Ltots:
        Ltot = float(np.clip(Ltot, m * L_MIN * 2, m * L_MAX * 0.5))
        for a in heads:
            for b in tails:
                base = a + (b - a) * t
                bows = list(base_bows)
                if turn_target is not None:
                    need = turn_target / Ltot - np.mean(0.5 * (base[:-1] + base[1:]))
                    if abs(mean_bow) > 1e-12:
                        bows.append(need / mean_bow)     # hits the turn exactly
                    elif kc is None:
                        base = base + need               # m = 1: shift the whole profile
                for w in bows:
                    ks = base + w * bow_basis
                    out.append(np.concatenate([ks[:1] if j else np.empty(0), ks[1:],
                                               np.full(m, Ltot / m)]))
    return out


def _arcs(seg, st, c, turn_target, kc, k0_fixed, j, m, exact, ref, max_turn_rad):
    """m clothoid arcs, curvature continuous inside the segment.

    Unknowns (scaled): [kappa_0 if j] + [kappa_1 .. kappa_m] + [L_1 .. L_m],
    length 2m + j. Curvatures are carried as kappa * ref, lengths as L / ref, so
    every residual below is dimensionless and O(1).
    """
    n_k = m + j

    def unpack(v):
        i = 1 if j else 0
        head = v[0] / ref if j else k0_fixed
        ks = np.concatenate(([head], np.asarray(v[i:i + m], float) / ref))
        Ls = np.asarray(v[i + m:i + 2 * m], float) * ref
        return ks, Ls

    def walk(ks, Ls):
        x, y, th = st.x, st.y, st.theta
        for i in range(m):
            x, y, th = advance(x, y, th, ks[i], ks[i + 1], Ls[i])
        return x, y, th

    names = []
    if "x" in c:
        names.append("x")
    if "y" in c:
        names.append("y")
    if turn_target is not None:
        names.append("angle/turn")
    if kc is not None:
        names.append("curvature")
    if "length" in c:
        names.append("length")

    def cons(v):
        ks, Ls = unpack(v)
        x, y, th = walk(ks, Ls)
        r = []
        if "x" in c:
            r.append((x - c["x"]) / ref)
        if "y" in c:
            r.append((y - c["y"]) / ref)
        if turn_target is not None:
            r.append((th - st.theta - turn_target) / np.pi)
        if kc is not None:
            r.append((ks[-1] - kc) * ref)
        if "length" in c:
            r.append((Ls.sum() - c["length"]) / ref)
        return np.array(r)

    def shape(v):
        ks, Ls = unpack(v)
        dk = np.diff(ks) * ref                      # scaled curvature steps
        Lg = np.maximum(Ls / ref, L_MIN)
        # sum(dk^2 / L) is int kappa'^2 ds, exactly a sum of squares
        return np.concatenate([dk / np.sqrt(Lg), [W_LEN * Lg.sum()]])

    def energy(v):
        return float(np.sum(shape(v) ** 2))

    def ok(v):
        ks, Ls = unpack(v)
        if not np.all(np.isfinite(ks)) or not np.all(Ls > 0):
            return False
        return max_turn_chain(ks, Ls) <= max_turn_rad * (1 + 1e-9)

    lo = np.concatenate([np.full(n_k, -K_MAX), np.full(m, L_MIN)])
    hi = np.concatenate([np.full(n_k, K_MAX), np.full(m, L_MAX)])
    kw = dict(bounds=(lo, hi), xtol=1e-14, ftol=1e-14, gtol=1e-14)

    def project(v):
        """Nearest point that satisfies the constraints, or None."""
        try:
            w = least_squares(cons, v, **kw).x
        except (ValueError, np.linalg.LinAlgError):
            return None
        return w if np.linalg.norm(cons(w)) < CONS_TOL and ok(w) else None

    sols, best = [], None
    for v0 in _seeds(m, j, k0_fixed, kc, turn_target, c, ref):
        v = np.clip(v0, lo, hi)
        try:
            v = least_squares(cons, v, **kw).x       # feasibility first
        except (ValueError, np.linalg.LinAlgError):
            continue
        res = float(np.linalg.norm(cons(v)))
        if best is None or res < best[0]:
            best = (res, v)
        if res >= CONS_TOL or not ok(v):
            continue
        if not exact:
            # move towards a better shape, then project back onto the constraints;
            # only accept steps that stay feasible and actually lower the energy
            for W in SHAPE_STEPS:
                try:
                    step = least_squares(
                        lambda u: np.concatenate([W * cons(u), shape(u)]), v, **kw).x
                except (ValueError, np.linalg.LinAlgError):
                    continue
                w = project(step)
                if w is not None and energy(w) < energy(v):
                    v = w
        sols.append(v)

    if not sols:
        _arcs_failure(best, cons, names, unpack, m, exact, max_turn_rad)

    if exact:
        # same policy as the closed formulation: shortest first, then least turning
        def rank(v):
            ks, Ls = unpack(v)
            return (round(Ls.sum(), 9), abs(0.5 * np.sum((ks[:-1] + ks[1:]) * Ls)))
        v = min(sols, key=rank)
    else:
        v = min(sols, key=energy)

    ks, Ls = unpack(v)
    method = f"{m}-arc {'exact' if exact else 'optimised'}" + (" G1" if j else "")
    return _build(seg, st, ks, Ls, method)


def _arcs_failure(best, cons, names, unpack, m, exact, max_turn_rad):
    if best is None:
        raise SegmentError(f"{m}-arc transition: the solver did not produce any candidate")
    res, v = best
    r = cons(v)
    worst = names[int(np.argmax(np.abs(r)))] if len(r) else "?"
    ks, Ls = unpack(v)
    turn = max_turn_chain(ks, Ls)
    if res < CONS_TOL:
        raise SegmentError(f"{m}-arc transition: the solution turns "
                           f"{np.degrees(turn):.1f} deg within the segment, more than the "
                           f"{np.degrees(max_turn_rad):.0f} deg limit")
    raise SegmentError(f"{m}-arc transition ({'exact' if exact else 'optimised'}): "
                       f"could not satisfy {worst!r} (scaled residual {np.max(np.abs(r)):.3g}); "
                       "the constraints are out of reach for this segment")


def _build(seg, st, ks, Ls, method):
    arcs, cur = [], st
    for i, L in enumerate(Ls):
        x, y, th = end_point(cur, ks[i], ks[i + 1], L)
        end = State(x, y, th, ks[i + 1])
        label = seg.name if len(Ls) == 1 else f"{seg.name}.{i + 1}"
        arcs.append(Solved(seg, cur, end, L, ks[i], ks[i + 1], method,
                           ks[0] - st.kappa if i == 0 else 0.0, label))
        cur = end
    return arcs


# =============================================================================
# Chain
# =============================================================================

def solve_chain(start, segments, max_turn_deg=MAX_TURN_DEG):
    """Solve segments in order. Returns (results, error); error is None or (index, message)."""
    results, st = [], start
    for i, seg in enumerate(segments):
        try:
            r = solve_segment(seg, st, results, np.radians(max_turn_deg))
        except SegmentError as e:
            return results, (i, str(e))
        results.append(r)
        st = r.end
    return results, None


# =============================================================================
# Output
# =============================================================================

def report(results, error):
    print(f"{'#':>2} {'name':<12} {'type':<12} {'method':<18} {'L':>9} {'k_start':>10} "
          f"{'k_end':>10} {'x_end':>9} {'y_end':>9} {'theta_end':>10}  note")
    for i, s in enumerate(pieces(results)):
        note = f"jump dk = {s.jump:+.4g}" if abs(s.jump) > JUMP_TOL else ""
        print(f"{i:2d} {(s.label or s.segment.kind):<12} {s.segment.kind:<12} "
              f"{s.method:<18} {s.L:9.4f} {s.k0:10.4g} {s.k1:10.4g} {s.end.x:9.4f} "
              f"{s.end.y:9.4f} {np.degrees(s.end.theta):10.3f}  {note}")
    if results:
        print(f"   total length {sum(p.L for p in pieces(results)):.4f}")
    if error:
        print(f"!! segment {error[0]} failed: {error[1]}")


def plot(results, error, title, filename=None):
    fig, (ax, axk) = plt.subplots(2, 1, figsize=(10, 8),
                                  gridspec_kw=dict(height_ratios=[2.2, 1]))
    ps = pieces(results)
    s_off = 0.0
    for i, s in enumerate(ps):
        ss = np.linspace(0, s.L, 300)
        x, y, _, k = evaluate(s.start.x, s.start.y, s.start.theta, s.k0, s.k1, s.L, ss)
        lbl = f"{i}: {s.label or s.segment.kind} ({s.segment.kind}, {s.method})"
        line, = ax.plot(x, y, lw=2.5, label=lbl)
        axk.plot(ss + s_off, k, lw=2, color=line.get_color())
        if abs(s.jump) > JUMP_TOL:      # show the curvature discontinuity
            axk.plot([s_off, s_off], [s.start.kappa, s.k0], "r:", lw=1.5)
            axk.plot([s_off], [s.k0], "r.", ms=7)
        s_off += s.L
    nodes = [ps[0].start] + [s.end for s in ps] if ps else []
    ax.plot([n.x for n in nodes], [n.y for n in nodes], "ko", ms=4, zorder=5)
    if error:
        ax.set_title(f"{title}\n(segment {error[0]} failed -- see console)", color="C3")
    else:
        ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8, loc="best")
    axk.axhline(0, color="k", lw=0.6); axk.grid(True, alpha=0.3)
    axk.set_xlabel("arc length s"); axk.set_ylabel("curvature k")
    fig.tight_layout()
    if filename:
        fig.savefig(filename, dpi=130)


# =============================================================================
# Example
# =============================================================================

if __name__ == "__main__":
    # A recurve-like limb, built outwards from the handle. Units are arbitrary (cm).
    # No segment declares its continuity -- it is inferred from the constraints.
    START = State(x=0.0, y=0.0, theta=np.radians(0.0), kappa=0.0)

    LIMB = [
        Segment("line", {"length": 8.0}, name="fade"),
        # reach x = 30 while the tangent turns to -8 deg  (2 constraints -> 1 arc, exact)
        Segment("transition", {"x": 30.0, "angle": -8.0}, name="working"),
        # constant curvature continues for 12 units       (1 constraint  -> inherited)
        Segment("arc", {"length": 12.0}, name="arc"),
        # curvature back to zero, 4 units below the end of the working section
        Segment("transition", {"kappa": 0.0, "y": lambda h: h[1].end.y - 4.0}, name="reflex"),
        # recurve: point, tip angle and a flat tip curvature (4 -> 2 arcs, exact, still G2)
        Segment("transition", {"x": 62.0, "y": -2.0, "angle": 55.0, "kappa": 0.0},
                name="recurve"),
        # short straight tip -- G2 now, because the recurve ran the curvature out
        Segment("line", {"length": 3.0}, name="tip"),
    ]

    results, error = solve_chain(START, LIMB)
    print("Example limb:")
    report(results, error)
    plot(results, error, "Sequential profile (continuity inferred, transitions up to "
         f"{MAX_ARCS} clothoid arcs)", "profile_chain.png")

    # Under-determined transitions: the shape objective picks the rest
    print("\nUnder-determined transitions (surplus DOF -> minimum bending energy):")
    under = {
        "only a length (should stay near the inherited curvature)":
            [Segment("arc", {"radius": 25.0, "length": 6.0}, name="arc"),
             Segment("transition", {"length": 10.0}, name="free")],
        "point + angle, curvature free at the end":
            [Segment("transition", {"x": 20.0, "y": 6.0, "angle": 40.0}, name="free")],
        "point, angle, end curvature and length (5 constraints -> 3 arcs)":
            [Segment("transition", {"x": 20.0, "y": 6.0, "angle": 40.0,
                                    "kappa": 0.05, "length": 24.0}, name="free")],
    }
    for label, segs in under.items():
        print(f"  {label}:")
        res, err = solve_chain(START, segs)
        report(res, err)

    # A few deliberately bad inputs, to show the error messages
    print("\nError handling:")
    bad_cases = {
        "point outside the reachable wedge":
            [Segment("transition", {"x": 1.0, "y": 3.0}, start="G2")],
        "x out of reach for the given end angle":
            [Segment("transition", {"x": -5.0, "angle": 30.0}, start="G2")],
        "wrong number of constraints for an arc":
            [Segment("arc", {"length": 5.0, "angle": 10.0}, start="G2")],
        "G2 line after a curved segment":
            [Segment("arc", {"radius": 20.0, "length": 5.0}),
             Segment("line", {"length": 5.0}, start="G2")],
        "a transition with no constraint at all":
            [Segment("transition", {})],
    }
    for label, segs in bad_cases.items():
        res, err = solve_chain(START, segs)
        if err:
            print(f"  {label}:\n      segment {err[0]}: {err[1]}")
        else:
            print(f"  {label}:\n      no error -- the ladder found a solution "
                  f"({len(pieces(res))} arc(s), total length "
                  f"{sum(p.L for p in pieces(res)):.4f})")

    plt.show()
