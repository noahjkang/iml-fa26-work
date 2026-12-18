"""
Part 3: The Asymptotic Trapping Region (S^2 x R^2 Empirical Analysis)

Scans the numerical flow up to r = R to evaluate the behavior of the
scale-invariant ratio variables (X, Y, W) defined in docs/trapping_region.tex:
    X = r * a' / a   -> 1
    Y = r * b' / b   -> 1
    W = f' / r       -> -1
"""

import os
import sys
import numpy as np
from scipy.integrate import solve_ivp

# Ensure project root is in sys.path
_cur = os.path.abspath(__file__)
while _cur != os.path.dirname(_cur):
    if os.path.exists(os.path.join(_cur, 'src', 'ricci_odes.py')):
        if _cur not in sys.path:
            sys.path.insert(0, _cur)
        break
    _cur = os.path.dirname(_cur)

from src.ricci_odes import ricci_soliton


def analyze_trapping_region(b0=1.0, f0=-6.0, R=100.0):
    print(f"--- S^2 x R^2 Trapping Region Empirical Scan (b0={b0}, f0={f0}, R={R}) ---")

    eps = 1e-4
    b_pp0 = (1.0 / b0 + b0) / 2.0
    a_ppp0 = 1.0 + f0 - 2.0 * b_pp0 / b0

    y0 = [
        eps + (a_ppp0 / 6.0) * eps**3,
        1.0 + (a_ppp0 / 2.0) * eps**2,
        b0 + (b_pp0 / 2.0) * eps**2,
        b_pp0 * eps,
        (f0 / 2.0) * eps**2,
        f0 * eps,
    ]

    sol = solve_ivp(ricci_soliton, (eps, R), y0, method='Radau', rtol=1e-10, atol=1e-12)

    r_end = sol.t[-1]
    a, a_prime, b, b_prime, f, f_prime = sol.y[:, -1]

    X = (r_end * a_prime) / a
    Y = (r_end * b_prime) / b
    W = f_prime / r_end

    print(f"\nFinal state at r = {r_end:.2f}:")
    print(f"  a  = {a:.5e}, a' = {a_prime:.5e}")
    print(f"  b  = {b:.5e}, b' = {b_prime:.5e}")
    print(f"  f' = {f_prime:.5e}")

    print("\n--- Scale-Invariant Ratio Variables ---")
    print(f"  X (r*a'/a) = {X:.6f}  (Expected limit: 1.0)")
    print(f"  Y (r*b'/b) = {Y:.6f}  (Expected limit: 1.0)")
    print(f"  W (f'/r)   = {W:.6f}  (Expected limit: -1.0)")
    print(f"  b'(R)      = {b_prime:.6f}  (Positive scalar curvature threshold: < {1/np.sqrt(3):.6f})")


if __name__ == "__main__":
    analyze_trapping_region(b0=1.0, f0=-6.0, R=100.0)
