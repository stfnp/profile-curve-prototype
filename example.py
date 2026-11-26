#!/usr/bin/env python3
"""
example_g1.py -- the limb profile written in the G1 scheme (profile_g1.py).

Every segment takes exactly as many constraints as it has degrees of freedom:
line 1, arc 2, spiral 3. Curvature is free at every node, so where the profile
should stay G2 it says so explicitly with a lambda that reads the previous
segment's end curvature.
"""

import numpy as np
import matplotlib.pyplot as plt

from profile_g1 import Segment, State, plot, report, solve_chain

# curvature continuity, written as an ordinary constraint
CONTINUE_K = lambda h: h[-1].k1


def limb():
    """The same recurve-like limb as example.py, in the G1 scheme."""
    start = State(x=0.0, y=0.0, theta=np.radians(0.0), kappa=0.0)
    segments = [
        Segment("line", {"length": 8.0}, name="fade"),
        Segment("spiral", {"kappa_start": 0.0, "x": 30.0, "angle": -8.0}, name="working"),
        Segment("arc", {"kappa": CONTINUE_K, "length": 12.0}, name="arc"),
        Segment("spiral", {"kappa_start": CONTINUE_K, "kappa": 0.0, "y": lambda h: h[1].end.y - 4.0}, name="reflex"),
        Segment("spiral", {"x": 62.0, "y": -2.0, "angle": 55.0}, name="recurve"),
        Segment("line", {"length": 3.0}, name="tip"),
    ]
    return start, segments


# One of each solver path, to show the three cases of the (L, dtheta, A) system.
SOLVER_PATHS = {
    "3 linear -> explicit":
        [Segment("spiral", {"length": 10.0, "turn": 25.0, "kappa": 0.05}, name="s")],
    "2 linear -> 1D root":
        [Segment("arc", {"kappa": 0.03, "x": 20.0}, name="a")],
    "1 linear -> 2D root (G1 Hermite)":
        [Segment("spiral", {"x": 18.0, "y": 7.0, "angle": 35.0}, name="s")],
}

BAD_CASES = {
    "too few constraints for a spiral":
        [Segment("spiral", {"length": 10.0, "turn": 25.0})],
    "too many constraints for an arc":
        [Segment("arc", {"length": 5.0, "turn": 10.0, "kappa": 0.1})],
    "kappa_start on an arc":
        [Segment("arc", {"kappa_start": 0.1, "length": 5.0})],
    "x behind the start, with the length already fixed":
        [Segment("spiral", {"length": 5.0, "turn": 10.0, "x": -20.0})],
}


def main():
    start, segments = limb()
    solved, error = solve_chain(start, segments)
    print("Example limb, G1 scheme (line 1 / arc 2 / spiral 3 constraints):")
    report(solved, error)
    plot(solved, error, "G1 profile -- curvature free at every node")

    origin = State(0.0, 0.0, 0.0, 0.0)
    print("\nOne of each solver path:")
    for label, segs in SOLVER_PATHS.items():
        print(f"  {label}:")
        report(*solve_chain(origin, segs))

    print("\nError handling:")
    for label, segs in BAD_CASES.items():
        _, err = solve_chain(origin, segs)
        print(f"  {label}:\n      " +
              (f"segment {err[0]}: {err[1]}" if err else "no error"))

    plt.show()


if __name__ == "__main__":
    main()
