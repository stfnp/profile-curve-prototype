#!/usr/bin/env python3
"""
example_rails.py -- reachability rails on the limb profile.

Pick a segment; for each of its constraints, hold the others fixed and trace
where that segment's end node can go. The rail is what a UI would draw while the
constraint is being dragged: the drag snaps to it, and the ticks at its ends are
where the constraint runs out of solutions.

    python example_rails.py [segment-name] [samples]
"""

import sys

import matplotlib.pyplot as plt

import example
from annotate import annotate
from constraints import solve_profile
from profile import plot
from rails import draw_rails


def main(name="reflex", n=61):
    start, segments = example.limb()
    solved, error = solve_profile(start, segments)
    if error:
        print(f"segment {error[0]}: {error[1]}")
        return
    names = [s.name for s in segments]
    if name not in names:
        print(f"no segment {name!r}; have {names}")
        return
    i = names.index(name)

    fig, ax, axk = plot(solved, error, f"Reachability rails for segment {name!r}")
    annotate(ax, axk, start, segments, solved)
    print(f"rails for segment {i} ({segments[i].kind} {name!r}):")
    draw_rails(ax, start, segments, i, n=n)
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    fig.savefig(f"rails_{name}.png", dpi=130)
    plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reflex",
         int(sys.argv[2]) if len(sys.argv) > 2 else 61)
