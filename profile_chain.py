#!/usr/bin/env python3
"""
profile_chain.py -- prototype of a sequential, fully determined profile curve.

The profile is built outwards, one segment at a time. Each segment starts at the
end of its predecessor (position and tangent angle always inherited; curvature
inherited for G2, free for G1) and gets exactly as many constraints as it has
degrees of freedom. Constraint values are numbers or functions of the segments
solved so far, so they can only reference previous segments.

Degrees of freedom
    line      G1/G2 : 1   (L)          -- G2 additionally requires incoming κ = 0
    arc       G2    : 1   (L)          -- curvature inherited
    arc       G1    : 2   (L, κ)
    clothoid  G2    : 2   (L, κ_end)
    clothoid  G1    : 3   (L, κ_start, κ_end)

Constraint keys (all refer to the END of the segment unless noted)
    length              arc length L
    angle               absolute tangent angle [deg]
    turn                change of tangent angle over the segment [deg]
    kappa / radius      curvature / radius (arc: its curvature, clothoid: end curvature)
    kappa_start / radius_start   clothoid G1 only: curvature right after the node
    x, y                end coordinates

How it is solved
    Every 1- and 2-DOF segment is written in the two unknowns (L, Δθ), with Δθ the
    turning angle. Type and continuity add implicit equations (e.g. a line has
    Δθ = 0, a G2 arc has Δθ = κ_in·L). Constraints on length, angle/turn and
    curvature are LINEAR in (L, Δθ); only x and y are nonlinear. That gives:
        2 linear equations        -> explicit solution
        1 linear + 1 position     -> 1D root search along a line in (L, Δθ)
        2 positions               -> 2D root search
    A G1 clothoid with end point + end angle is G1 Hermite interpolation
    (Bertolazzi & Frego), solved as a 1D root problem. A G1 clothoid with a
    given start curvature is treated like a G2 clothoid starting with that curvature.

Branch selection (deterministic)
    Segments must not turn more than MAX_TURN_DEG away from their start tangent
    (no loops). Among the remaining solutions, the one with the smallest L is
    taken ("first solution along the arc"); if L is fixed, the smallest |Δθ|.

If a segment has no solution, a SegmentError explains why and, where possible,
which range of values would be reachable.

Requires numpy, scipy, matplotlib.
"""

from dataclasses import dataclass, field
from typing import Callable, Union
import numpy as np
from scipy.optimize import brentq, least_squares
import matplotlib.pyplot as plt

MAX_TURN_DEG = 180.0      # max |θ(s) - θ_start| within one segment
N_GAUSS = 32              # quadrature points per segment


# =============================================================================
# Data types
# =============================================================================

Value = Union[float, Callable[[list], float]]   # number or f(solved_segments)


@dataclass
class State:
    x: float
    y: float
    theta: float   # rad
    kappa: float


@dataclass
class Segment:
    kind: str                      # "line", "arc", "clothoid"
    start: str = "G2"              # continuity at the start node: "G1" or "G2"
    constraints: dict = field(default_factory=dict)
    name: str = ""


@dataclass
class Solved:
    segment: Segment
    start: State
    end: State
    L: float
    k0: float                      # curvature at s = 0 (after a possible jump)
    k1: float                      # curvature at s = L
    method: str


class SegmentError(Exception):
    pass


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


def end_point(st, k0, k1, L):
    x, y, th, _ = evaluate(st.x, st.y, st.theta, k0, k1, L, L)
    return x[0], y[0], th[0]


def max_turn(k0, k1, L):
    """max over s in [0, L] of |θ(s) - θ(0)| for θ quadratic in s."""
    f = lambda s: k0 * s + 0.5 * (k1 - k0) / L * s**2
    cand = [abs(f(L))]
    if k1 != k0:
        s_star = -k0 * L / (k1 - k0)
        if 0.0 < s_star < L:
            cand.append(abs(f(s_star)))
    return max(cand)


# =============================================================================
# Segment solver
# =============================================================================

DOF = {("line", "G1"): 1, ("line", "G2"): 1, ("arc", "G2"): 1, ("arc", "G1"): 2,
       ("clothoid", "G2"): 2, ("clothoid", "G1"): 3}

ALLOWED = {
    "line":     {"length", "x", "y"},
    "arc":      {"length", "angle", "turn", "x", "y", "kappa", "radius"},
    "clothoid": {"length", "angle", "turn", "x", "y", "kappa", "radius",
                 "kappa_start", "radius_start"},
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


def solve_segment(seg, st, history, max_turn_rad):
    kind, cont = seg.kind, seg.start.upper()
    if (kind, cont) not in DOF:
        raise SegmentError(f"unknown segment type/continuity '{kind}'/'{cont}'")

    # ---- resolve constraint values (numbers or functions of previous segments)
    c = {k: (v(history) if callable(v) else float(v)) for k, v in seg.constraints.items()}
    bad = set(c) - ALLOWED[kind]
    if cont == "G2":
        bad |= set(c) & {"kappa_start", "radius_start"}
        if kind == "arc":
            bad |= set(c) & {"kappa", "radius"}
    if bad:
        hint = " (curvature is inherited with G2 -- use G1 for a new value)" if cont == "G2" else ""
        raise SegmentError(f"constraint(s) {sorted(bad)} not allowed for {kind} {cont}{hint}")
    if "angle" in c and "turn" in c:
        raise SegmentError("give either 'angle' or 'turn', not both")
    n_constraints = len(c) - ("radius" in c and "kappa" in c) - ("radius_start" in c and "kappa_start" in c)
    if n_constraints != DOF[(kind, cont)]:
        raise SegmentError(f"{kind} {cont} has {DOF[(kind, cont)]} DOF but {n_constraints} "
                           f"constraint(s) were given: {sorted(c)}")

    k_in = st.kappa
    turn_target = None
    if "angle" in c:
        turn_target = np.radians(c["angle"]) - st.theta
    elif "turn" in c:
        turn_target = np.radians(c["turn"])

    # ---- clothoid G1: either given start curvature (-> like G2) or G1 Hermite
    if kind == "clothoid" and cont == "G1":
        ks = _curvature(c, "kappa_start", "radius_start")
        if ks is not None:
            k_in = ks
            c = {k: v for k, v in c.items() if k not in ("kappa_start", "radius_start")}
        elif set(c) >= {"x", "y"} and turn_target is not None:
            return _hermite(seg, st, c["x"], c["y"], turn_target, max_turn_rad)
        else:
            raise SegmentError("clothoid G1 supports: kappa_start/radius_start + 2 others, "
                               "or x + y + angle/turn (G1 Hermite)")
    elif kind == "line" and cont == "G2" and abs(k_in) > 1e-12:
        raise SegmentError(f"line with G2 start needs incoming curvature 0, got {k_in:.4g} "
                           "(use G1 to allow a curvature jump)")

    # ---- map (L, Δθ) -> curvatures for this segment type
    if kind == "line":
        kappas = lambda L, dth: (0.0, 0.0)
    elif kind == "arc":
        kappas = lambda L, dth: (dth / L, dth / L)
    else:
        kappas = lambda L, dth: (k_in, 2.0 * dth / L - k_in)

    # ---- collect equations: linear a_L*L + a_T*Δθ = b, or positional
    lin, pos = [], []
    if kind == "line":
        lin.append((0.0, 1.0, 0.0, "line: Δθ = 0"))
    if kind == "arc" and cont == "G2":
        lin.append((-k_in, 1.0, 0.0, "arc G2: Δθ = κ_in·L"))
    if "length" in c:
        lin.append((1.0, 0.0, c["length"], "length"))
    if turn_target is not None:
        lin.append((0.0, 1.0, turn_target, "angle/turn"))
    kc = _curvature(c, "kappa", "radius")
    if kc is not None:
        slope = kc if kind == "arc" else 0.5 * (k_in + kc)     # Δθ = slope·L
        lin.append((-slope, 1.0, 0.0, "curvature"))
    if "x" in c:
        pos.append(("x", c["x"]))
    if "y" in c:
        pos.append(("y", c["y"]))
    assert len(lin) + len(pos) == 2

    def valid(L, dth):
        if not (L > 0 and np.isfinite(L)):
            return False
        k0, k1 = kappas(L, dth)
        return max_turn(k0, k1, L) <= max_turn_rad * (1 + 1e-9)

    def finish(L, dth, method):
        k0, k1 = kappas(L, dth)
        x, y, th = end_point(st, k0, k1, L)
        return Solved(seg, st, State(x, y, th, k1), L, k0, k1, method)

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
            raise SegmentError(f"solution turns more than {np.degrees(max_turn_rad):.0f}° "
                               "within the segment")
        return finish(L, dth, "explicit")

    coord = lambda L, dth, which: end_point(st, *kappas(L, dth), L)[0 if which == "x" else 1]

    # ---- 1 linear + 1 position: 1D search along the line in (L, Δθ)
    if len(lin) == 1:
        aL, aT, b, _ = lin[0]
        which, target = pos[0]
        start_coord = st.x if which == "x" else st.y
        if abs(aT) > 1e-14:            # Δθ as function of L, search over L (smallest L wins)
            ref = max(abs(target - start_coord),
                      np.mean([h.L for h in history]) if history else 0.0, 1.0)
            ts = np.geomspace(1e-6 * ref, 100.0 * ref, 4000)
            to_Ldth = lambda t: (t, (b - aL * t) / aT)
            open_end = True            # the upper end of the L range is only a search limit
        else:                          # L fixed, search over Δθ (smallest |Δθ| wins)
            Lf = b / aL
            if Lf <= 0:
                raise SegmentError(f"length must be positive, got {Lf:.4g}")
            ts = np.linspace(-max_turn_rad, max_turn_rad, 4001)
            to_Ldth = lambda t: (Lf, t)
            open_end = False           # the Δθ range is bounded by the turning limit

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
        t = min(roots, key=abs)       # smallest L, or smallest |Δθ|
        return finish(*to_Ldth(t), "1D root")

    # ---- 2 positions: 2D search over (L, Δθ)
    (w1, t1), (w2, t2) = pos
    xt, yt = (t1, t2) if w1 == "x" else (t2, t1)
    d = np.hypot(xt - st.x, yt - st.y)
    if d < 1e-12:
        raise SegmentError("end point coincides with start point")

    def res(v):
        k0, k1 = kappas(v[0], v[1])
        x, y, _ = end_point(st, k0, k1, v[0])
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
        k0, k1 = kappas(*best[1])
        x, y, _ = end_point(st, k0, k1, best[1][0])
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
    # θ(t) = φ0 + (δ - A) t + A t², t in [0, 1]; end on chord <=> ∫ sin θ dt = 0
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
                           f"{np.degrees(dtheta):.4g}° within the {np.degrees(max_turn_rad):.0f}° limit")
    _, L, k0, k1 = min(cands)
    x, y, th = end_point(st, k0, k1, L)
    return Solved(seg, st, State(x, y, th, k1), L, k0, k1, "G1 Hermite")


def solve_chain(start, segments, max_turn_deg=MAX_TURN_DEG):
    """Solve segments in order. Returns (solved, error) -- error is None or (index, message)."""
    solved, st = [], start
    for i, seg in enumerate(segments):
        try:
            s = solve_segment(seg, st, solved, np.radians(max_turn_deg))
        except SegmentError as e:
            return solved, (i, str(e))
        solved.append(s)
        st = s.end
    return solved, None


# =============================================================================
# Output
# =============================================================================

def report(solved, error):
    print(f"{'#':>2} {'name':<10} {'type':<12} {'method':<11} {'L':>9} {'κ_start':>10} "
          f"{'κ_end':>10} {'x_end':>9} {'y_end':>9} {'θ_end°':>9}")
    for i, s in enumerate(solved):
        print(f"{i:2d} {s.segment.name:<10} {s.segment.kind + ' ' + s.segment.start:<12} "
              f"{s.method:<11} {s.L:9.4f} {s.k0:10.4g} {s.k1:10.4g} {s.end.x:9.4f} "
              f"{s.end.y:9.4f} {np.degrees(s.end.theta):9.3f}")
    if error:
        print(f"!! segment {error[0]} failed: {error[1]}")


def plot(solved, error, title, filename=None):
    fig, (ax, axk) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw=dict(height_ratios=[2.2, 1]))
    s_off = 0.0
    for i, s in enumerate(solved):
        ss = np.linspace(0, s.L, 300)
        x, y, _, k = evaluate(s.start.x, s.start.y, s.start.theta, s.k0, s.k1, s.L, ss)
        lbl = f"{i}: {s.segment.name or s.segment.kind} ({s.segment.kind} {s.segment.start}, {s.method})"
        line, = ax.plot(x, y, lw=2.5, label=lbl)
        axk.plot(ss + s_off, k, lw=2, color=line.get_color())
        s_off += s.L
    nodes = [solved[0].start] + [s.end for s in solved] if solved else []
    ax.plot([n.x for n in nodes], [n.y for n in nodes], "ko", ms=4, zorder=5)
    if error:
        ax.set_title(f"{title}\n(segment {error[0]} failed -- see console)", color="C3")
    else:
        ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8, loc="best")
    axk.axhline(0, color="k", lw=0.6); axk.grid(True, alpha=0.3)
    axk.set_xlabel("arc length s"); axk.set_ylabel("curvature κ")
    fig.tight_layout()
    if filename:
        fig.savefig(filename, dpi=130)


# =============================================================================
# Example
# =============================================================================

if __name__ == "__main__":
    # A recurve-like limb, built outwards from the handle. Units are arbitrary (cm).
    START = State(x=0.0, y=0.0, theta=np.radians(0.0), kappa=0.0)

    LIMB = [
        Segment("line", "G1", {"length": 8.0}, name="fade"),
        # reach x = 30 while the tangent turns to -8° (1D search over L)
        Segment("clothoid", "G2", {"x": 30.0, "angle": -8.0}, name="working"),
        # constant curvature continues for 12 units (explicit)
        Segment("arc", "G2", {"length": 12.0}, name="arc"),
        # curvature back to zero, ending 4 units below the end of segment 1 (1D search)
        Segment("clothoid", "G2", {"kappa": 0.0, "y": lambda h: h[1].end.y - 4.0}, name="reflex"),
        # recurve: reach a point with a given tip angle, curvature jump allowed (G1 Hermite)
        Segment("clothoid", "G1", {"x": 62.0, "y": -2.0, "angle": 55.0}, name="recurve"),
        # short straight tip
        Segment("line", "G1", {"length": 3.0}, name="tip"),
    ]

    solved, error = solve_chain(START, LIMB)
    print("Example limb:")
    report(solved, error)
    plot(solved, error, "Sequential profile (constraints only reference previous segments)",
         "profile_chain.png")

    # A few deliberately bad inputs, to show the error messages
    print("\nError handling:")
    bad_cases = {
        "point outside the reachable wedge (κ_in = 0)":
            [Segment("clothoid", "G2", {"x": 1.0, "y": 3.0})],
        "x out of reach for the given end angle":
            [Segment("clothoid", "G2", {"x": -5.0, "angle": 30.0})],
        "wrong number of constraints":
            [Segment("arc", "G2", {"length": 5.0, "angle": 10.0})],
        "G2 line after a curved segment":
            [Segment("arc", "G1", {"radius": 20.0, "length": 5.0}),
             Segment("line", "G2", {"length": 5.0})],
    }
    for label, segs in bad_cases.items():
        _, err = solve_chain(START, segs)
        print(f"  {label}:\n      segment {err[0]}: {err[1]}")

    plt.show()
