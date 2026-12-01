#!/usr/bin/env python3
"""
annotate.py -- draw the constraints onto the profile plot.

The two panels of profile.plot() are the extrinsic view (x, y) and the intrinsic
view (s, kappa), so each quantity is drawn wherever it becomes a simple shape:

    x, y              geometry panel   dimension line: witness lines + arrow,
                                       stacked outside the curve like a drawing
    radius            curvature panel  marker at (s, kappa) and a tie back to
    radius_start                       the reference node's level; the vertical
    radius_end
                                       gap is the constrained value, so a zero
                                       value against PREV (G2) draws as a flat
                                       tie with no gap
    length            curvature panel  a horizontal span between the two arc
                                       lengths -- exact, because that panel's
                                       abscissa IS arc length

`angle` is not drawn yet; it needs a reference ray and an arc at the node.

Every annotation also reaches back to the node it is measured against, because a
constraint is three things -- quantity, reference, value -- and the reference is
the part a naive annotation drops.

Dimension lines and length spans are packed onto as few levels as possible: a new
one reuses a level whose previous span has already ended. Labels in the curvature
panel are nudged apart when they would land on top of each other.
"""

import numpy as np
from matplotlib.patches import Arc

from constraints import plan
from profile import evaluate

DRAWN = {"x", "y", "angle", "radius", "radius_start", "radius_end", "length"}

COLOR = "0.35"
LW = 0.8
FS = 7
ARROW = dict(arrowstyle="<->", color=COLOR, lw=LW, shrinkA=0, shrinkB=0)


# =============================================================================
# Node lookup
# =============================================================================

def _state(solved, q, start):
    return start if q == 0 else solved[q - 1].end


def _s(solved, q):
    return float(sum(solved[j].L for j in range(q)))


def _kappa_in(solved, q, start):
    """Curvature arriving at node q -- what a reference to that node means."""
    return start.kappa if q == 0 else solved[q - 1].k1


def _kappa_at(solved, low):
    """Curvature the constrained quantity actually refers to."""
    if low.quantity == "radius_start":
        return solved[low.at_node].k0
    return solved[low.at_node - 1].k1


def _bbox(solved, start):
    xs, ys = [start.x], [start.y]
    for s in solved:
        ss = np.linspace(0, s.L, 60)
        x, y, _, _ = evaluate(s.start.x, s.start.y, s.start.theta, s.k0, s.k1, s.L, ss)
        xs.extend(x); ys.extend(y)
    return min(xs), max(xs), min(ys), max(ys)


# =============================================================================
# Layout helpers
# =============================================================================

class _Levels:
    """Pack spans onto as few parallel levels as possible.

    `gap` is the clearance a span needs beyond the end of the previous one on
    the same level. With gap = 0, spans that merely touch share a level, which
    is what chained dimensions do -- segment lengths taken against PREV run
    end to end, and stacking each one would build a staircase.
    """

    def __init__(self, gap):
        self.gap = gap
        self.ends = []

    def index(self, lo, hi):
        lo, hi = min(lo, hi), max(lo, hi)
        for i, end in enumerate(self.ends):
            if lo + 1e-9 >= end + self.gap:
                self.ends[i] = hi
                return i
        self.ends.append(hi)
        return len(self.ends) - 1


class _Labels:
    """Nudge labels apart when they would overlap."""

    def __init__(self, min_dx):
        self.min_dx = min_dx
        self.placed = []

    def offset(self, x):
        dy = 2.0
        while any(abs(px - x) < self.min_dx and abs(pdy - dy) < 8.0
                  for px, pdy in self.placed):
            dy += 9.0
        self.placed.append((x, dy))
        return dy


# =============================================================================
# Drawing
# =============================================================================

def _label(low, value):
    unit = ""
    if low.quantity in ("radius", "radius_start", "radius_end"):
        if low.ref_label == "PREV" and abs(value) < 1e-12:
            return "G2"
        sym = {"radius_start": "R0", "radius_end": "R1", "radius": "R"}[low.quantity]
    elif low.quantity == "angle":
        # measured against the previous node, an angle IS the turn
        sym, unit = ("turn" if low.ref_label == "PREV" else "angle"), "°"
    else:
        sym = {"x": "x", "y": "y", "length": "L"}[low.quantity]
    head = f"{sym} = {value:.4g}{unit}"
    if low.ref_label == "START" or (low.quantity == "angle" and low.ref_label == "PREV"):
        return head
    return f"{head} [{low.ref_label}]"


def _dimension(ax, low, value, p_ref, p_end, level, keep):
    """A drafting-style dimension line for x or y."""
    if low.quantity == "x":
        a, b = (p_ref[0], level), (p_end[0], level)
        txt, va, ha, off = ((a[0] + b[0]) / 2, level), "top", "center", (0, -3)
    else:
        a, b = (level, p_ref[1]), (level, p_end[1])
        txt, va, ha, off = (level, (a[1] + b[1]) / 2), "center", "left", (4, 0)

    for p, q in ((p_ref, a), (p_end, b)):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=COLOR, lw=LW * 0.7, ls=":", zorder=1)
        keep.append(q)
    ax.annotate("", xy=b, xytext=a, arrowprops=ARROW, zorder=2)
    ax.plot(*zip(p_ref, p_end), ls="none", marker="o", ms=3, mfc="none", mec=COLOR,
            zorder=3)
    ax.annotate(_label(low, value), xy=txt, xytext=off, textcoords="offset points",
                color=COLOR, fontsize=FS, va=va, ha=ha, zorder=4)


def _angle_arc(ax, low, value, p, th_ref, th_at, R, keep):
    """Reference direction carried to the node, then an arc across to the tangent.

    An angle relates tangent directions at two different nodes, and you cannot
    read an angle between two things that are not at the same point -- so the
    reference node's direction is drawn again at the constrained node (dashed)
    and the arc sweeps from it to the actual tangent (solid).
    """
    x, y = p
    for th, ls in ((th_ref, "--"), (th_at, "-")):
        ax.plot([x, x + R * np.cos(th)], [y, y + R * np.sin(th)], color=COLOR,
                lw=LW, ls=ls, zorder=2)
        keep.append((x + R * np.cos(th), y + R * np.sin(th)))

    r = 0.62 * R
    if abs(value) > 0.4:                       # below that the arc is invisible
        a_ref, a_at = np.degrees(th_ref), np.degrees(th_at)
        t1, t2 = (a_ref, a_at) if value >= 0 else (a_at, a_ref)
        ax.add_patch(Arc((x, y), 2 * r, 2 * r, theta1=t1, theta2=t2, color=COLOR,
                         lw=LW, zorder=2))
    # on the bisector, past the arc; a narrow wedge needs more room to clear the
    # two nearly collinear rays
    mid = 0.5 * (th_ref + th_at)
    out = R * (1.35 if abs(value) < 15.0 else 1.05)
    ax.annotate(_label(low, value),
                xy=(x + out * np.cos(mid), y + out * np.sin(mid)),
                color=COLOR, fontsize=FS, ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                          alpha=0.75))
    keep.append((x + out * np.cos(mid), y + out * np.sin(mid)))


def _curvature_tie(axk, low, value, s_ref, k_ref, s_at, k_at, labels, keep):
    """A tie in the curvature panel: datum level, then the gap to the value."""
    axk.plot([s_ref, s_at], [k_ref, k_ref], color=COLOR, lw=LW, ls="--", zorder=2)
    axk.plot([s_ref], [k_ref], marker="o", ms=3, mfc="none", mec=COLOR, zorder=3)
    axk.plot([s_at], [k_at], marker="o", ms=4, color=COLOR, zorder=3)
    keep.extend([(s_ref, k_ref), (s_at, k_at)])
    if abs(k_at - k_ref) > 1e-12:
        axk.annotate("", xy=(s_at, k_at), xytext=(s_at, k_ref), arrowprops=ARROW,
                     zorder=2)
        anchor = 0.5 * (k_at + k_ref)
    else:
        anchor = k_at
    axk.annotate(_label(low, value), xy=(s_at, anchor),
                 xytext=(4, labels.offset(s_at)), textcoords="offset points",
                 color=COLOR, fontsize=FS, va="bottom", ha="left", zorder=4)


def _length_span(axk, low, value, s_ref, s_end, level, keep):
    axk.annotate("", xy=(s_end, level), xytext=(s_ref, level), arrowprops=ARROW,
                 zorder=2)
    for s in (s_ref, s_end):
        axk.plot([s], [level], marker="|", ms=5, color=COLOR, zorder=3)
        keep.append((s, level))
    axk.annotate(_label(low, value), xy=(0.5 * (s_ref + s_end), level),
                 xytext=(0, 2), textcoords="offset points", color=COLOR,
                 fontsize=FS, va="bottom", ha="center", zorder=4)


# =============================================================================
# Entry point
# =============================================================================

def annotate(ax, axk, start, segments, solved, show=None):
    """Draw the constraints of `segments` onto the two panels of profile.plot().

    `solved` may be shorter than `segments` if the chain failed partway; only the
    segments that were solved are annotated.
    """
    if not solved:
        return
    show = DRAWN if show is None else (set(show) & DRAWN)
    plans = plan(start, segments)

    x0, x1, y0, y1 = _bbox(solved, start)
    diag = max(np.hypot(x1 - x0, y1 - y0), 1e-9)
    pad = 0.045 * diag
    arc_r = 0.075 * diag
    total = max(_s(solved, len(solved)), 1e-9)
    ks = [s.k0 for s in solved] + [s.k1 for s in solved] + [0.0]
    k_lo, k_hi = min(ks), max(ks)
    k_pad = 0.22 * max(k_hi - k_lo, 1e-12)

    x_levels, y_levels = _Levels(pad), _Levels(pad)
    len_levels = _Levels(0.0)          # chained dimensions may touch
    labels = _Labels(0.06 * total)
    keep_xy, keep_k = [], []

    for i, low_list in enumerate(plans[:len(solved)]):
        for low in low_list:
            if low.quantity not in show:
                continue
            value = low.realized(solved[:i])

            if low.quantity in ("x", "y"):
                a = _state(solved, low.ref_node, start)
                b = _state(solved, low.at_node, start)
                if low.quantity == "x":
                    level = y0 - pad * (1 + x_levels.index(a.x, b.x))
                else:
                    level = x1 + pad * (1 + y_levels.index(a.y, b.y))
                _dimension(ax, low, value, (a.x, a.y), (b.x, b.y), level, keep_xy)

            elif low.quantity == "angle":
                a = _state(solved, low.ref_node, start)
                b = _state(solved, low.at_node, start)
                _angle_arc(ax, low, value, (b.x, b.y), a.theta, b.theta,
                           arc_r, keep_xy)

            elif low.quantity == "length":
                s_ref, s_end = _s(solved, low.ref_node), _s(solved, low.at_node)
                level = k_lo - k_pad * (1 + len_levels.index(s_ref, s_end))
                _length_span(axk, low, value, s_ref, s_end, level, keep_k)

            else:   # radius, radius_start, radius_end
                _curvature_tie(axk, low, value,
                               _s(solved, low.ref_node),
                               _kappa_in(solved, low.ref_node, start),
                               _s(solved, low.at_node), _kappa_at(solved, low),
                               labels, keep_k)

    # node labels: node q is the end of segment q - 1
    for q in range(len(solved) + 1):
        p = _state(solved, q, start)
        name = "start" if q == 0 else (solved[q - 1].segment.name or f"#{q - 1}")
        ax.annotate(name, xy=(p.x, p.y), xytext=(5, 4), textcoords="offset points",
                    color="0.2", fontsize=FS, zorder=6)

    # keep everything that was drawn inside the view
    for axis, pts in ((ax, keep_xy), (axk, keep_k)):
        if pts:
            axis.plot([p[0] for p in pts], [p[1] for p in pts], ls="none",
                      marker=".", alpha=0.0)
            axis.relim(); axis.autoscale_view()
