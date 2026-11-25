#!/usr/bin/env python3
"""
example.py -- worked profiles built with profile.py.

Shows the three things the solver does with a constraint set: solve it exactly,
fill in the surplus degrees of freedom when it is under-determined, and explain
itself when it cannot be met at all.
"""

import numpy as np
import matplotlib.pyplot as plt

from profile import MAX_ARCS, Segment, State, pieces, plot, report, solve_chain


def limb():
    """A recurve-like limb, built outwards from the handle. Units are arbitrary (cm).

    No segment declares its continuity -- it is inferred from the constraints.
    """
    start = State(x=0.0, y=0.0, theta=np.radians(0.0), kappa=0.0)
    segments = [
        Segment("line", {"length": 8.0}, name="fade"),
        # reach x = 30 while the tangent turns to -8 deg  (2 constraints -> 1 arc, exact)
        Segment("transition", {"x": 30.0, "angle": -8.0}, name="working"),
        # constant curvature continues for 12 units       (1 constraint  -> inherited)
        Segment("arc", {"length": 12.0}, name="arc"),
        # curvature back to zero, 4 units below the end of the working section
        Segment("transition", {"kappa": 0.0, "y": lambda h: h[1].end.y - 4.0},
                name="reflex"),
        # recurve: point, tip angle and a flat tip curvature (4 -> 2 arcs, exact, still G2)
        Segment("transition", {"x": 62.0, "y": -2.0, "angle": 55.0, "kappa": 0.0},
                name="recurve"),
        # short straight tip -- G2 now, because the recurve ran the curvature out
        Segment("line", {"length": 3.0}, name="tip"),
    ]
    return start, segments


# Transitions with fewer constraints than degrees of freedom: the shape objective
# (minimum bending energy) picks the rest.
UNDER_DETERMINED = {
    "only a length (should stay near the inherited curvature)":
        [Segment("arc", {"radius": 25.0, "length": 6.0}, name="arc"),
         Segment("transition", {"length": 10.0}, name="free")],
    "point + angle, curvature free at the end":
        [Segment("transition", {"x": 20.0, "y": 6.0, "angle": 40.0}, name="free")],
    # The length asked for here is out of reach with the start curvature inherited
    # (three arcs top out near 21.7), so the ladder escalates to a rung that allows
    # a curvature jump. The jump is reported rather than hidden.
    "point, angle, end curvature and a length that forces a jump":
        [Segment("transition", {"x": 20.0, "y": 6.0, "angle": 40.0,
                                "kappa": 0.05, "length": 24.0}, name="free")],
}

# Deliberately bad inputs, to show the error messages. Some of these are reachable
# after the ladder escalates past a single clothoid -- that is reported too.
BAD_CASES = {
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


def main():
    start, segments = limb()
    results, error = solve_chain(start, segments)
    print("Example limb:")
    report(results, error)
    plot(results, error, "Sequential profile (continuity inferred, transitions up to "
         f"{MAX_ARCS} clothoid arcs)", "profile.png")

    print("\nUnder-determined transitions (surplus DOF -> minimum bending energy):")
    origin = State(0.0, 0.0, 0.0, 0.0)
    for label, segs in UNDER_DETERMINED.items():
        print(f"  {label}:")
        report(*solve_chain(origin, segs))

    print("\nError handling:")
    for label, segs in BAD_CASES.items():
        res, err = solve_chain(origin, segs)
        if err:
            print(f"  {label}:\n      segment {err[0]}: {err[1]}")
        else:
            print(f"  {label}:\n      no error -- the ladder found a solution "
                  f"({len(pieces(res))} arc(s), total length "
                  f"{sum(p.L for p in pieces(res)):.4f})")

    plt.show()


if __name__ == "__main__":
    main()
