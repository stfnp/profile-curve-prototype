#!/usr/bin/env python3
"""
rails.py -- reachability rails for one segment's constraints.

A segment is a square system: fix all of its constraints but one and a single
degree of freedom is left, so the segment's end node can only move along a curve.
That curve is the rail. Drawn while a constraint is being dragged, it shows
exactly what that constraint can do -- and where it runs out -- before the drag
happens, instead of reporting "not reachable" afterwards.

The rail is traced by sweeping the dragged constraint's VALUE and re-solving with
the real solver, rather than by walking the null space of the linear system. That
costs more, but it means the rail shows where the solver will actually put the
node: same branch rule, same turn limit, same validity checks. A rail drawn from
the null space alone would include points the solver would never choose, which is
worse than no rail at all.

Consequences of tracing it this way, both of them honest rather than incidental:
  * a gap in a rail is a real gap -- the constraint has no solution there;
  * a kink or jump is the solver changing branch, which is worth seeing.
"""

from dataclasses import dataclass, replace

import matplotlib.patheffects as pe
import numpy as np

import profile as _profile
from constraints import ProfileError, compile_segments, plan, solve_profile

N_SAMPLES = 61
N_BISECT = 14        # refinement steps for each end of the reachable run


@dataclass
class Rail:
    quantity: str
    ref_label: str
    slot: int
    values: np.ndarray        # the swept constraint values
    xy: np.ndarray            # (n, 2) end-node positions; NaN where unsolvable
    v0: float                 # the value in force now
    p0: tuple                 # where the end node is now
    lo: float                 # reachable range around v0, refined
    hi: float
    open_lo: bool             # the range ran into the sweep limit, not a wall
    open_hi: bool


def _scale(solved):
    return max(sum(s.L for s in solved), 1e-9)


def _span(quantity, v0, L0, scale):
    """A generous sweep window; the reachable part is found inside it."""
    if quantity == "length":
        return max(1e-3 * scale, 0.05 * L0), v0 + 3.0 * max(L0, 0.5 * scale)
    if quantity == "angle":
        return v0 - 150.0, v0 + 150.0
    if quantity in ("radius", "radius_start", "radius_end"):
        # radii are swept linearly, which is crude near 0 where the curvature
        # changes fastest, but adequate for seeing the reachable range
        r = max(3.0 * abs(v0), 2.0 * scale)
        return v0 - r, v0 + r
    return v0 - 1.2 * scale, v0 + 1.2 * scale          # x, y


class _Probe:
    """Re-solve one segment for varying constraint values.

    The segments before it do not depend on the value being swept, so they are
    solved once and reused; each probe is then a single segment solve rather
    than a whole chain.
    """

    def __init__(self, start, segments, i, slot, max_turn_deg=_profile.MAX_TURN_DEG):
        self.start, self.segments, self.i, self.slot = start, segments, i, slot
        self.max_turn_rad = np.radians(max_turn_deg)
        self.prefix, error = solve_profile(start, segments[:i])
        if error is not None:
            raise ValueError(f"segment {error[0]} does not solve: {error[1]}")
        self.state = start if i == 0 else self.prefix[-1].end

    def __call__(self, value):
        """End node of segment i for this value, or None if it does not solve."""
        seg = self.segments[self.i]
        cons = list(seg.constraints)
        cons[self.slot] = replace(cons[self.slot], value=float(value))
        probe = list(self.segments[:self.i]) + [replace(seg, constraints=cons)]
        try:
            compiled = compile_segments(self.start, probe)
            solved = _profile.solve_segment(compiled[self.i], self.state,
                                            self.prefix, self.max_turn_rad)
        except (ProfileError, _profile.SegmentError):
            return None
        return (solved.end.x, solved.end.y)


def _refine(probe, good, bad):
    """Bisect between a value that solves and one that does not."""
    for _ in range(N_BISECT):
        mid = 0.5 * (good + bad)
        if probe(mid) is None:
            bad = mid
        else:
            good = mid
    return good


def rail(start, segments, i, slot, n=N_SAMPLES, scale=None):
    """Trace the rail of constraint `slot` of segment `i`.

    `scale` sets how far the value is swept. Pass the size of the visible view:
    a rail is only useful where it can be seen and dragged, and sweeping far
    outside it just spends samples on curve the user will never reach.
    """
    solved, error = solve_profile(start, segments[:i + 1])
    if error is not None:
        raise ValueError(f"segment {error[0]} does not solve: {error[1]}")

    low = plan(start, segments[:i + 1])[i][slot]
    v0 = low.realized(solved[:i])
    probe = _Probe(start, segments, i, slot)
    p0 = probe(v0)

    lo, hi = _span(low.quantity, v0, solved[i].L,
                   _scale(solved) if scale is None else scale)
    lo, hi = min(lo, v0), max(hi, v0)
    values = np.unique(np.concatenate([np.linspace(lo, hi, n), [v0]]))

    xy = np.full((len(values), 2), np.nan)
    for j, v in enumerate(values):
        p = probe(v)
        if p is not None:
            xy[j] = p

    # the contiguous run of solvable samples that contains v0
    j0 = int(np.argmin(np.abs(values - v0)))
    ok = np.isfinite(xy[:, 0])
    a = j0
    while a > 0 and ok[a - 1]:
        a -= 1
    b = j0
    while b < len(values) - 1 and ok[b + 1]:
        b += 1
    # everything outside that run is a different branch or no solution at all
    xy[:a] = np.nan
    xy[b + 1:] = np.nan

    open_lo, open_hi = a == 0, b == len(values) - 1
    v_lo = values[a] if open_lo else _refine(probe, values[a], values[a - 1])
    v_hi = values[b] if open_hi else _refine(probe, values[b], values[b + 1])
    return Rail(low.quantity, low.ref_label, slot, values, xy, v0, p0,
                v_lo, v_hi, open_lo, open_hi)


# =============================================================================
# Drawing
# =============================================================================

# Deliberately away from the segment colours (matplotlib's tab10), and drawn
# dashed: solid is the profile, dashed is where the profile could go.
RAIL_COLORS = {"x": "#0b7285", "y": "#087f5b", "angle": "#c92a2a",
               "length": "#e8590c", "radius": "#5f3dc4",
               "radius_start": "#a61e4d", "radius_end": "#5f3dc4"}
UNIT = {"angle": "°"}


def describe(r):
    u = UNIT.get(r.quantity, "")
    ref = "" if r.ref_label == "START" else f" [{r.ref_label}]"
    lo = f"{r.lo:.4g}{'-' if r.open_lo else ''}"
    hi = f"{r.hi:.4g}{'+' if r.open_hi else ''}"
    return (f"{r.quantity}{ref} = {r.v0:.4g}{u}   reachable "
            f"[{lo}{u}, {hi}{u}]")


def draw_rails(ax, start, segments, i, n=N_SAMPLES, verbose=True):
    """Draw every rail of segment i onto the geometry panel. Returns the rails.

    The sweep is sized from the visible view and the view is restored afterwards,
    so a rail that runs off the plot is clipped rather than zooming the profile
    down to nothing -- which is also what dragging in a real viewport does.
    """
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    scale = 0.5 * np.hypot(xlim[1] - xlim[0], ylim[1] - ylim[0])
    auto = ax.get_autoscale_on()
    ax.set_autoscale_on(False)          # rails are clipped, not zoomed to

    def visible(xy):
        return ((xy[:, 0] >= xlim[0]) & (xy[:, 0] <= xlim[1])
                & (xy[:, 1] >= ylim[0]) & (xy[:, 1] <= ylim[1]))

    out = []
    for slot in range(len(segments[i].constraints)):
        r = rail(start, segments, i, slot, n, scale=scale)
        out.append(r)
        color = RAIL_COLORS.get(r.quantity, "0.5")
        # clip to the view explicitly: with aspect "equal" and adjustable data
        # limits, an artist reaching outside still drags the whole view with it
        vis = visible(r.xy)
        ax.plot(np.where(vis, r.xy[:, 0], np.nan),
                np.where(vis, r.xy[:, 1], np.nan),
                color=color, lw=2.0, alpha=0.95, zorder=7,
                ls=(0, (5, 2.5)),
                path_effects=[pe.Stroke(linewidth=4.2, foreground="white"),
                              pe.Normal()],
                label=f"rail: {r.quantity}"
                      f"{'' if r.ref_label == 'START' else ' [' + r.ref_label + ']'}")
        # ends of the reachable run -- only where the end is actually in view
        ends = r.xy[np.isfinite(r.xy[:, 0])]
        if len(ends):
            ends = ends[[0, -1]]
            ends = ends[visible(ends)]
            if len(ends):
                ax.plot(ends[:, 0], ends[:, 1], ls="none", marker="|", ms=9,
                        mew=1.8, color=color, zorder=8)
        if r.p0 is not None:
            ax.plot([r.p0[0]], [r.p0[1]], marker="o", ms=5.5, mfc="white",
                    mec=color, mew=1.8, zorder=9)
        if verbose:
            print("   " + describe(r))
    ax.set_autoscale_on(auto)
    return out
