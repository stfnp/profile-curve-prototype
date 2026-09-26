#!/usr/bin/env python3
"""
clothoid_spline.py

G2 clothoid spline through a list of points: one clothoid segment between each
pair of consecutive points, with continuous tangent angle and continuous
curvature at the nodes. Curvature is linear in arc length within each segment.

Degree-of-freedom count (n+1 points, n segments, start point fixed at P0):

    unknowns :  theta0 (1) + segment lengths L_i (n) + node curvatures k_i (n+1)
             =  2n + 2
    equations:  segment i must end exactly at P_{i+1}   ->  2n

    => exactly 2 boundary conditions are needed, just like a cubic spline.

Typical choices (leave the other two as None):
    THETA0 + KAPPA_END    fixed start angle, "natural" end
    KAPPA0 + KAPPA_END    natural spline, start angle comes out of the solution
    THETA0 + THETA_END    clamped spline
    THETA0 + KAPPA0       pure initial value problem (tends to be ill-conditioned)

Other counts are accepted too: with fewer BCs the system is under-determined and
the result depends on the initial guess, with more it becomes a least-squares
compromise. The printed Jacobian rank / condition number shows what happened.

Requires numpy, scipy, matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

# =============================================================================
# Input
# =============================================================================

POINTS = [(0.0, 0.0), (2.0, 0.25), (4.0, 0.8), (5.5, 1.6), (6.3, 2.6), (6.2, 3.5)]

THETA0_DEG    = -120.0   # tangent angle at the first point [deg], None = free
THETA_END_DEG = None   # tangent angle at the last point [deg],  None = free
KAPPA0        = None    # curvature at the first point [1/length], None = free
KAPPA_END     = 0.0    # curvature at the last point [1/length],  None = free

N_GAUSS = 32          # Gauss-Legendre points per segment for the Fresnel-type integrals
SAMPLES_PER_SEG = 200 # points per segment for plotting
SAVE_PLOT = None      # None = don't save

# =============================================================================
# Clothoid evaluation
# =============================================================================

_T, _W = np.polynomial.legendre.leggauss(N_GAUSS)
_U = 0.5 * (_T + 1.0)   # quadrature nodes on [0, 1]
_W = 0.5 * _W           # quadrature weights on [0, 1]


def clothoid(x0, y0, th0, k0, k1, L, s):
    """
    Clothoid starting at (x0, y0) with tangent angle th0, curvature varying
    linearly from k0 at s=0 to k1 at s=L. Evaluated at arc lengths s (array).
    Returns x, y, theta, kappa as arrays.

    theta(s) = th0 + k0 s + (k1-k0)/(2L) s^2,  x(s) = x0 + int_0^s cos(theta) ds, ...
    The integrals are done with Gauss-Legendre quadrature, which is essentially
    exact for moderate turning angles per segment and also covers lines and arcs.
    """
    s = np.atleast_1d(np.asarray(s, dtype=float))
    dk = (k1 - k0) / L
    ss = s[:, None] * _U[None, :]
    th = th0 + k0 * ss + 0.5 * dk * ss**2
    x = x0 + s * (np.cos(th) @ _W)
    y = y0 + s * (np.sin(th) @ _W)
    theta = th0 + k0 * s + 0.5 * dk * s**2
    kappa = k0 + dk * s
    return x, y, theta, kappa


# =============================================================================
# Spline problem
# =============================================================================

def make_bc(theta0_deg=None, theta_end_deg=None, kappa0=None, kappa_end=None, label=None):
    rad = lambda a: None if a is None else np.radians(a)
    return dict(theta0=rad(theta0_deg), theta_end=rad(theta_end_deg),
                kappa0=kappa0, kappa_end=kappa_end,
                label=label or describe_bc(theta0_deg, theta_end_deg, kappa0, kappa_end))


def describe_bc(theta0_deg, theta_end_deg, kappa0, kappa_end):
    parts = []
    if theta0_deg is not None:    parts.append(f"θ₀ = {theta0_deg:g}°")
    if theta_end_deg is not None: parts.append(f"θ_end = {theta_end_deg:g}°")
    if kappa0 is not None:        parts.append(f"κ₀ = {kappa0:g}")
    if kappa_end is not None:     parts.append(f"κ_end = {kappa_end:g}")
    return ", ".join(parts) if parts else "no BCs"


def unpack(z, n):
    """Unknown vector z = [theta0, L_1..L_n, k_0..k_n]."""
    return z[0], z[1:n + 1], z[n + 1:]


def residuals(z, P, bc, lscale):
    """
    Position residuals for each segment end, plus one residual per boundary
    condition. Each segment starts at its given point P_i (positions are known
    at the solution anyway), while the tangent angle is propagated along the
    chain. That keeps position errors from accumulating along the curve.
    Residuals are made dimensionless with a typical length scale.
    """
    n = len(P) - 1
    theta0, L, k = unpack(z, n)
    r = np.empty(2 * n)
    th = theta0
    for i in range(n):
        x, y, th_end, _ = clothoid(P[i, 0], P[i, 1], th, k[i], k[i + 1], L[i], L[i])
        r[2 * i] = (x[0] - P[i + 1, 0]) / lscale
        r[2 * i + 1] = (y[0] - P[i + 1, 1]) / lscale
        th = th_end[0]

    extra = []
    if bc["theta0"] is not None:    extra.append(theta0 - bc["theta0"])
    if bc["theta_end"] is not None: extra.append(th - bc["theta_end"])
    if bc["kappa0"] is not None:    extra.append((k[0] - bc["kappa0"]) * lscale)
    if bc["kappa_end"] is not None: extra.append((k[-1] - bc["kappa_end"]) * lscale)
    return np.concatenate([r, extra])


def initial_guess(P, bc):
    """Curvatures from circles through neighbouring points, lengths and start angle from arcs."""
    n = len(P) - 1
    d = np.diff(P, axis=0)
    c = np.hypot(d[:, 0], d[:, 1])
    phi = np.arctan2(d[:, 1], d[:, 0])

    k = np.zeros(n + 1)
    for i in range(1, n):   # Menger curvature: 2 * cross / (|a| |b| |a+b|)
        a, b = d[i - 1], d[i]
        cross = a[0] * b[1] - a[1] * b[0]
        k[i] = 2.0 * cross / (c[i - 1] * c[i] * np.linalg.norm(a + b))
    if n >= 2:
        k[0], k[n] = k[1], k[n - 1]
    if bc["kappa0"] is not None:    k[0] = bc["kappa0"]
    if bc["kappa_end"] is not None: k[n] = bc["kappa_end"]

    L = np.empty(n)
    half = np.empty(n)      # half of the arc's turning angle
    for i in range(n):
        km = 0.5 * (k[i] + k[i + 1])
        h = np.clip(km * c[i] / 2.0, -0.95, 0.95)
        half[i] = np.arcsin(h)
        L[i] = c[i] if abs(km) < 1e-12 else 2.0 * half[i] / km

    theta0 = bc["theta0"] if bc["theta0"] is not None else phi[0] - half[0]
    return np.concatenate([[theta0], L, k])


def solve(P, bc):
    P = np.asarray(P, dtype=float)
    n = len(P) - 1
    if n < 1:
        raise ValueError("Need at least two points.")
    chords = np.hypot(*np.diff(P, axis=0).T)
    lscale = chords.mean()

    z0 = initial_guess(P, bc)
    lower = np.full(z0.size, -np.inf)
    lower[1:n + 1] = 1e-6 * chords.min()        # segment lengths must stay positive

    res = least_squares(residuals, z0, args=(P, bc, lscale), bounds=(lower, np.inf),
                        jac="3-point", x_scale="jac",
                        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=5000)

    theta0, L, k = unpack(res.x, n)

    # Final tangent angle
    th = theta0
    thetas = [th]
    for i in range(n):
        th = clothoid(P[i, 0], P[i, 1], th, k[i], k[i + 1], L[i], L[i])[2][0]
        thetas.append(th)

    sv = np.linalg.svd(res.jac, compute_uv=False)
    rank = int(np.sum(sv > sv[0] * 1e-10))
    return dict(P=P, n=n, bc=bc, theta0=theta0, L=L, k=k, theta_nodes=np.array(thetas),
                residual=np.linalg.norm(res.fun), n_unknowns=z0.size, n_equations=res.fun.size,
                rank=rank, cond=sv[0] / sv[-1] if sv[-1] > 0 else np.inf,
                success=res.success, message=res.message)


def sample(sol, m=SAMPLES_PER_SEG):
    """Dense samples of the whole spline: returns s, x, y, theta, kappa."""
    P, L, k = sol["P"], sol["L"], sol["k"]
    S, X, Y, TH, K = [], [], [], [], []
    s_off = 0.0
    for i in range(sol["n"]):
        s = np.linspace(0.0, L[i], m)
        x, y, th, kap = clothoid(P[i, 0], P[i, 1], sol["theta_nodes"][i], k[i], k[i + 1], L[i], s)
        S.append(s + s_off); X.append(x); Y.append(y); TH.append(th); K.append(kap)
        s_off += L[i]
    return tuple(np.concatenate(a) for a in (S, X, Y, TH, K))


def energies(sol):
    L, k = sol["L"], sol["k"]
    ka, kb = k[:-1], k[1:]
    bending = np.sum(L * (ka**2 + ka * kb + kb**2) / 3.0)   # ∫ κ² ds
    variation = np.sum((kb - ka) ** 2 / L)                   # ∫ κ'² ds
    return bending, variation


def report(sol):
    bending, variation = energies(sol)
    print("=" * 72)
    print(f"Boundary conditions: {sol['bc']['label']}")
    print(f"  unknowns: {sol['n_unknowns']}, equations: {sol['n_equations']}, "
          f"Jacobian rank: {sol['rank']}, condition number: {sol['cond']:.3g}")
    print(f"  residual norm: {sol['residual']:.3e}   ({sol['message']})")
    if sol["residual"] > 1e-8:
        print("  !! No exact solution found (inconsistent BCs, bad initial guess, or no solution).")
    if sol["n_equations"] < sol["n_unknowns"]:
        print("  !! Under-determined: the result depends on the initial guess.")
    elif sol["n_equations"] > sol["n_unknowns"]:
        print("  !! Over-determined: least-squares compromise.")
    print(f"  total length: {sol['L'].sum():.6g}   ∫κ² ds: {bending:.6g}   ∫κ'² ds: {variation:.6g}")
    print(f"  {'node':>4} {'x':>9} {'y':>9} {'θ [deg]':>10} {'κ':>11} {'R':>11}   {'L (to next)':>11}")
    for i in range(sol["n"] + 1):
        x, y = sol["P"][i]
        kap = sol["k"][i]
        R = f"{1 / kap:11.4g}" if abs(kap) > 1e-12 else f"{'inf':>11}"
        Ls = f"{sol['L'][i]:11.5g}" if i < sol["n"] else ""
        print(f"  {i:4d} {x:9.4g} {y:9.4g} {np.degrees(sol['theta_nodes'][i]):10.4f} "
              f"{kap:11.4g} {R}   {Ls}")


# =============================================================================
# Main
# =============================================================================

def main():
    bcs = [make_bc(THETA0_DEG, THETA_END_DEG, KAPPA0, KAPPA_END)]

    solutions = []
    for bc in bcs:
        sol = solve(POINTS, bc)
        report(sol)
        solutions.append(sol)

    fig, (ax_geo, ax_k) = plt.subplots(2, 1, figsize=(9, 10), gridspec_kw=dict(height_ratios=[3, 1.4]))
    for j, sol in enumerate(solutions):
        s, x, y, th, kap = sample(sol)
        style = dict(lw=2.2) if j == 0 else dict(lw=1.3, ls="--")
        label = sol["bc"]["label"] + ("" if sol["residual"] < 1e-8 else "  (not converged)")
        line, = ax_geo.plot(x, y, label=label, **style)
        ax_k.plot(s, kap, color=line.get_color(), **style)
        s_nodes = np.concatenate([[0.0], np.cumsum(sol["L"])])
        ax_k.plot(s_nodes, sol["k"], "o", color=line.get_color(), ms=4)

    P = np.asarray(POINTS, dtype=float)
    ax_geo.plot(P[:, 0], P[:, 1], "ko", ms=6, zorder=5, label="points")
    ax_geo.set_aspect("equal", adjustable="datalim")
    ax_geo.set_title("Clothoid spline (one segment per point pair)")
    ax_geo.set_xlabel("x"); ax_geo.set_ylabel("y")
    ax_geo.grid(True, alpha=0.3)
    ax_geo.legend(fontsize=9)

    ax_k.axhline(0.0, color="k", lw=0.6)
    ax_k.set_xlabel("arc length s"); ax_k.set_ylabel("curvature κ")
    ax_k.set_title("Curvature along the curve (dots = nodes)")
    ax_k.grid(True, alpha=0.3)

    fig.tight_layout()
    if SAVE_PLOT:
        fig.savefig(SAVE_PLOT, dpi=130)
    plt.show()


if __name__ == "__main__":
    main()
