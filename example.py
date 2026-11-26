#!/usr/bin/env python3
"""
example.py -- the limb profile, written with declarative constraints.

Every segment takes exactly as many constraints as it has degrees of freedom:
line 1, arc 2, spiral 3. Each constraint names a quantity, the node it is
measured against (START, PREV or an earlier segment's name) and a value.
"""

import numpy as np
import matplotlib.pyplot as plt

from annotate import annotate
from constraints import Constraint, PREV, START, Segment, State, solve_profile
from profile import plot, report


def limb():
    """A recurve-like limb, built outwards from the handle. Units are cm."""
    start = State(x=0.0, y=0.0, theta=np.radians(0.0), kappa=0.0)
    segments = [
        Segment("line", [Constraint("length", 8.0)], name="fade"),
        Segment("spiral", [Constraint("curvature_start", 0.0), Constraint("x", 30.0), Constraint("angle", -8.0)], name="working"),
        Segment("arc", [Constraint("curvature", 0.0, PREV), Constraint("length", 12.0)], name="arc"),
        Segment("spiral", [Constraint("curvature_start", 0.0, PREV), Constraint("curvature", 0.0), Constraint("y", -4.0, "working")], name="reflex"),
        Segment("spiral", [Constraint("x", 62.0), Constraint("y", -2.0), Constraint("angle", 55.0)], name="recurve"),
        Segment("line", [Constraint("length", 3.0)], name="tip"),
    ]
    return start, segments

def main():
    start, segments = limb()
    solved, error = solve_profile(start, segments)
    report(solved, error)
    fig, ax, axk = plot(solved, error,
                        "Declarative constraints: quantity, reference node, value")
    annotate(ax, axk, start, segments, solved)
    fig.savefig("profile.png", dpi=130)
    plt.show()

if __name__ == "__main__":
    main()
