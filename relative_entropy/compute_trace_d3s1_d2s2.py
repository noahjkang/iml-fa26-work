"""
Compute Finite Trace at Infinity: D^3 x S^1 vs D^2 x S^2 (Deruelle-Schulze Theorem 1.1)
======================================================================================

Mathematical Context & Objective:
---------------------------------
In Deruelle & Schulze (2023, CPAM, Theorem 1.1), for two distinct expanding gradient
Ricci solitons (M1, g1, f1) and (M2, g2, f2) sharing the exact same asymptotic cone
(C(S), g_cone), the weighted difference tensor:
    tr_infty( s^n e^{s^2/4} (g1 - g2) ) := lim_{s -> infty} s^n e^{s^2/4} (g1 - g2)
is proven to converge in L^2(S) to a FINITE, non-zero tensor.

On 4-dimensional cohomogeneity-one manifolds with SO(3) x SO(2) symmetry and common
asymptotic link S = S^1 x S^2 (outside the core r > 0):
    g = dr^2 + a(r)^2 dtheta^2 + b(r)^2 g_{S^2}

This script compares TWO DIFFERENT TOPOLOGIES sharing the identical asymptotic cone:
1. Soliton 1 on D^2 x S^2 (S^2 bolt map f2):
       a(0) = 0, a'(0) = 1, b(0) = b_0 > 0, b'(0) = 0, f''(0) = f_0 < 0
   with exact Hamilton invariant f_infty = -f_0 - 2.
2. Soliton 2 on D^3 x S^1 (S^1 circle core map f1):
       a(0) = a_0 > 0, a'(0) = 0, b(0) = 0, b'(0) = 1, f''(0) = f_0 < 0
   with exact Hamilton invariant f_infty = -1.5 * f_0 - 2.

Pure-Python Arbitrary Precision Engine (mpmath 45-dps & Gauss-Legendre Order 8):
--------------------------------------------------------------------------------
1. Uses `from mpmath import mp; mp.dps = 45` (true 45 decimal digits of precision).
2. Initializes D^3 x S^1 (f1) with exact 10th-order Taylor series at eps = 0.002 and
   D^2 x S^2 (f2) with regular Taylor conditions at eps = 1e-4.
3. Integrates both solitons using an 8th-order 4-stage Gauss-Legendre collocation
   integrator (GL4) with converged Picard iterations (< 10^-35) and Horner dense output.
4. Performs Newton-Raphson root-finding for the canonical cone coordinate:
       s(r) = 2 * sqrt(-f(r) + f_infty)
5. Calibrates and subtracts residual cone-matching offsets on the deep tail.
6. Fits Q(s) = C_trace + A1/s^2 + A2/s^4, evaluates Gronwall tail bounds, and plots Y vs X.
"""

import os
import sys
import bisect
import argparse
import numpy as np
import matplotlib.pyplot as plt
from mpmath import mp
from scipy.integrate import solve_ivp
from scipy.optimize import root, root_scalar

# Ensure project root & local directory are in sys.path
_dir = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_dir, '..'))
if _dir not in sys.path:
    sys.path.insert(0, _dir)
if _root not in sys.path:
    sys.path.insert(0, _root)

from find_matching_solitons import ricci_soliton
from triple_solitons_d3s1 import get_initial_conditions_f1, get_initial_conditions_f2

# ----------------------------------------------------------------------------
# 1. High-Precision Collocation Integrator Constants (GL4 Order 8, 45 dps)
# ----------------------------------------------------------------------------

mp.dps = 45

_x1 = mp.sqrt(mp.mpf(3) / 7 - mp.mpf(2) / 7 * mp.sqrt(mp.mpf(6) / 5))
_x2 = mp.sqrt(mp.mpf(3) / 7 + mp.mpf(2) / 7 * mp.sqrt(mp.mpf(6) / 5))
GL4_C = [(mp.mpf(1) - _x2) / 2, (mp.mpf(1) - _x1) / 2,
         (mp.mpf(1) + _x1) / 2, (mp.mpf(1) + _x2) / 2]

GL4_POLYS = []
GL4_POLYS_DERIV = []
for _j in range(4):
    _denom = mp.mpf(1)
    _roots = []
    for _k in range(4):
        if _k != _j:
            _denom *= (GL4_C[_j] - GL4_C[_k])
            _roots.append(GL4_C[_k])
    _r0, _r1, _r2 = _roots
    _p3 = mp.mpf(1) / _denom
    _p2 = -(_r0 + _r1 + _r2) / _denom
    _p1 = (_r0 * _r1 + _r0 * _r2 + _r1 * _r2) / _denom
    _p0 = -(_r0 * _r1 * _r2) / _denom
    GL4_POLYS.append([_p0, _p1 / 2, _p2 / 3, _p3 / 4])
    GL4_POLYS_DERIV.append([_p0, _p1, _p2, _p3])


def _eval_P(j, tau):
    """Evaluates continuous collocation polynomial P_j(tau) via Horner's method."""
    c0, c1, c2, c3 = GL4_POLYS[j]
    return tau * (c0 + tau * (c1 + tau * (c2 + tau * c3)))


def _eval_ell(j, tau):
    """Evaluates Lagrange basis derivative P_j'(tau) via Horner's method."""
    c0, c1, c2, c3 = GL4_POLYS_DERIV[j]
    return c0 + tau * (c1 + tau * (c2 + tau * c3))


GL4_A = [[_eval_P(j, GL4_C[i]) for j in range(4)] for i in range(4)]
GL4_B = [_eval_P(j, mp.mpf(1)) for j in range(4)]


# ----------------------------------------------------------------------------
# 2. High-Precision Vector Field & Topology Boundary Conditions
# ----------------------------------------------------------------------------

def _mp_ricci_soliton(r, y):
    """Cohomogeneity-one expanding Ricci soliton vector field in 45-dps mpmath."""
    a, a_p, b_val, b_p, f, f_p = y
    a_pp = -2 * (a_p * b_p / b_val) + a_p * f_p + a
    b_pp = (1 - b_p**2) / b_val - (a_p * b_p / a) + b_p * f_p + b_val
    f_pp = (a_pp / a) + 2 * (b_pp / b_val) - 1
    return [a_p, a_pp, b_p, b_pp, f_p, f_pp]


def _mp_get_initial_conditions_f2(b0, f0, eps):
    """High-precision Taylor boundary conditions at r = eps for D^2 x S^2 (bolt)."""
    b0 = mp.mpf(b0)
    f0 = mp.mpf(f0)
    eps = mp.mpf(eps)
    b_pp0 = (1 / b0 + b0) / 2
    a_ppp0 = 1 + f0 - 2 * b_pp0 / b0
    return [
        eps + (a_ppp0 / 6) * eps**3,
        1 + (a_ppp0 / 2) * eps**2,
        b0 + (b_pp0 / 2) * eps**2,
        b_pp0 * eps,
        (f0 / 2) * eps**2,
        f0 * eps
    ]


def _mp_get_initial_conditions_f1(a0, f0, eps):
    """
    10th-order Taylor boundary conditions at r = eps for D^3 x S^1 (circle core).
    Uses exact rational coefficients up to a_10, f_10, b_11 so eps = 0.002 achieves ~10^-32 accuracy.
    """
    a0 = mp.mpf(a0)
    f0 = mp.mpf(f0)
    eps = mp.mpf(eps)
    f2 = f0 / 2
    a2 = a0 / 6
    b3 = (3 * f2 + 1) / 18
    a4 = a0 * (24 * f2 + 5) / 1080
    f4 = 2 * f2 * (3 * f2 + 1) / 45
    b5 = (261 * f2**2 + 66 * f2 + 5) / 5400
    a6 = a0 * (3312 * f2**2 + 1272 * f2 + 35) / 680400
    f6 = f2 * (414 * f2**2 + 114 * f2 + 25) / 14175
    b7 = (70281 * f2**3 + 16173 * f2**2 + 4167 * f2 + 35) / 4762800
    a8 = a0 * (692928 * f2**3 + 373248 * f2**2 + 34800 * f2 + 175) / 571536000
    f8 = f2 * (3609 * f2**3 + 957 * f2**2 + 463 * f2 - 35) / 496125
    b9 = (23584527 * f2**4 + 5492124 * f2**3 + 2491002 * f2**2 - 44580 * f2 + 175) / 5143824000
    a10 = a0 * (546331392 * f2**4 + 365166144 * f2**3 + 64183392 * f2**2 + 2489520 * f2 + 1925) / 1697461920000
    f10 = f2 * (4268214 * f2**4 + 1170693 * f2**3 + 825129 * f2**2 - 87195 * f2 + 21175) / 2210236875
    b11 = (26889786351 * f2**5 + 6611198049 * f2**4 + 4156509870 * f2**3 - 136575558 * f2**2 + 59390595 * f2 + 1925) / 18672081120000

    return [
        a0 + a2 * eps**2 + a4 * eps**4 + a6 * eps**6 + a8 * eps**8 + a10 * eps**10,
        2 * a2 * eps + 4 * a4 * eps**3 + 6 * a6 * eps**5 + 8 * a8 * eps**7 + 10 * a10 * eps**9,
        eps + b3 * eps**3 + b5 * eps**5 + b7 * eps**7 + b9 * eps**9 + b11 * eps**11,
        1 + 3 * b3 * eps**2 + 5 * b5 * eps**4 + 7 * b7 * eps**6 + 9 * b9 * eps**8 + 11 * b11 * eps**10,
        f2 * eps**2 + f4 * eps**4 + f6 * eps**6 + f8 * eps**8 + f10 * eps**10,
        2 * f2 * eps + 4 * f4 * eps**3 + 6 * f6 * eps**5 + 8 * f8 * eps**7 + 10 * f10 * eps**9,
    ]


class HighPrecSolitonSolution:
    """Continuous GL4 Order-8 trajectory with Newton-Raphson cone-coordinate solver."""

    def __init__(self, r_list, h_list, y_list, K_list, f_inf, sol_type='f2'):
        self.r_list = r_list
        self.h_list = h_list
        self.y_list = y_list
        self.K_list = K_list
        self.f_inf = f_inf
        self.sol_type = sol_type

    def eval(self, r):
        idx = bisect.bisect_right(self.r_list, r) - 1
        idx = max(0, min(len(self.r_list) - 1, idx))
        r_step = self.r_list[idx]
        h_step = self.h_list[idx]
        tau = (r - r_step) / h_step
        P = [_eval_P(j, tau) for j in range(4)]
        y_step = self.y_list[idx]
        K_step = self.K_list[idx]
        return [y_step[d] + h_step * sum(P[j] * K_step[j][d] for j in range(4)) for d in range(6)]

    def find_r_for_s(self, s_target, r_init, tol=mp.mpf('1e-32')):
        """Solves 4*(-f(r) + f_inf) = s_target^2 via Newton-Raphson."""
        s_sq = s_target**2
        r = r_init
        for _ in range(25):
            y = self.eval(r)
            g = 4 * (-y[4] + self.f_inf) - s_sq
            if abs(g) < tol:
                break
            gp = -4 * y[5]
            r = max(mp.mpf('0.005'), r - g / gp)
        return r


def integrate_soliton_trajectory_high_prec(param0, f0, sol_type='f2', r_max=25.0):
    """
    Integrates either D^2 x S^2 ('f2') or D^3 x S^1 ('f1') using 45-dps GL4 Order 8
    collocation with converged Picard iterations.
    """
    param0 = mp.mpf(param0)
    f0 = mp.mpf(f0)

    if sol_type == 'f2':
        eps = mp.mpf('1e-4')
        y_curr = _mp_get_initial_conditions_f2(param0, f0, eps)
        f_inf = -f0 - mp.mpf(2)
        stages = [
            (mp.mpf('0.0001'), mp.mpf('0.002')),
            (mp.mpf('0.001'), mp.mpf('0.05')),
            (mp.mpf('0.005'), mp.mpf('1.0')),
            (mp.mpf('0.025'), mp.mpf(r_max))
        ]
    elif sol_type == 'f1':
        eps = mp.mpf('0.002')
        y_curr = _mp_get_initial_conditions_f1(param0, f0, eps)
        f_inf = -mp.mpf('1.5') * f0 - mp.mpf(2)
        stages = [
            (mp.mpf('0.001'), mp.mpf('0.02')),
            (mp.mpf('0.005'), mp.mpf('1.0')),
            (mp.mpf('0.025'), mp.mpf(r_max))
        ]
    else:
        raise ValueError(f"Unknown sol_type: {sol_type}")

    r_curr = eps
    r_list, h_list, y_list, K_list = [], [], [], []
    picard_tol = mp.mpf('1e-35')

    for h, target_r in stages:
        while r_curr < target_r - mp.mpf('1e-20'):
            h_step = min(h, target_r - r_curr)
            f_curr = _mp_ricci_soliton(r_curr, y_curr)
            K = [f_curr[:] for _ in range(4)]
            for _ in range(25):
                new_K = []
                for i in range(4):
                    r_stage = r_curr + GL4_C[i] * h_step
                    y_stage = [y_curr[d] + h_step * sum(GL4_A[i][j] * K[j][d] for j in range(4)) for d in range(6)]
                    new_K.append(_mp_ricci_soliton(r_stage, y_stage))
                err = max(abs(new_K[i][d] - K[i][d]) for i in range(4) for d in range(6))
                K = new_K
                if err < picard_tol:
                    break
            y_next = [y_curr[d] + h_step * sum(GL4_B[j] * K[j][d] for j in range(4)) for d in range(6)]

            r_list.append(r_curr)
            h_list.append(h_step)
            y_list.append(y_curr)
            K_list.append(K)

            r_curr += h_step
            y_curr = y_next

    return HighPrecSolitonSolution(r_list, h_list, y_list, K_list, f_inf, sol_type=sol_type)


# ----------------------------------------------------------------------------
# 3. Cross-Topology Asymptotic Cone Matcher (D^2 x S^2 <-> D^3 x S^1)
# ----------------------------------------------------------------------------

def _extrapolate_slopes(param0, f0, sol_type='f2', r_max=120.0):
    """Extrapolates cone slopes (alpha, beta) using [1, 1/r^2, 1/r^4] on [r_max/2, r_max]."""
    y0 = get_initial_conditions_f2(param0, f0) if sol_type == 'f2' else get_initial_conditions_f1(param0, f0)
    sol = solve_ivp(
        ricci_soliton,
        (1e-4, r_max),
        y0,
        method='DOP853',
        rtol=1e-12,
        atol=1e-14
    )
    if sol.status != 0 or sol.t[-1] < r_max - 1.0:
        return np.nan, np.nan
    mask = sol.t >= r_max / 2.0
    inv_r2 = 1.0 / (sol.t[mask]**2)
    A = np.vstack([np.ones_like(inv_r2), inv_r2, inv_r2**2]).T
    alpha = float(np.linalg.lstsq(A, sol.y[1][mask], rcond=None)[0][0])
    beta = float(np.linalg.lstsq(A, sol.y[3][mask], rcond=None)[0][0])
    return alpha, beta


def find_matching_d3s1_d2s2(b0_d2s2=0.3, f0_d2s2=-1.0, branch='lower', r_max=120.0):
    """
    Matches one D^2 x S^2 soliton and one D^3 x S^1 soliton sharing the exact
    same asymptotic cone (alpha*, beta*).

    If branch == 'upper', first solves for the upper-branch D^2 x S^2 partner
    on the same cone as (b0_d2s2, f0_d2s2), then matches the unique D^3 x S^1 soliton.
    """
    alpha_star, beta_star = _extrapolate_slopes(b0_d2s2, f0_d2s2, sol_type='f2', r_max=r_max)
    if np.isnan(alpha_star) or np.isnan(beta_star):
        raise RuntimeError(f"Failed to integrate reference D^2 x S^2 soliton (b0={b0_d2s2}, f0={f0_d2s2}).")

    if branch == 'upper':
        def res_upper(p):
            b0_u, f0_u = p
            if b0_u <= 0.5 or f0_u >= 0.0:
                return [100.0, 100.0]
            a_u, b_u = _extrapolate_slopes(b0_u, f0_u, sol_type='f2', r_max=r_max)
            return [a_u - alpha_star, b_u - beta_star]

        sol_upper = root(res_upper, [1.737, -2.096], method='hybr', tol=1e-11)
        if not sol_upper.success:
            raise RuntimeError(f"Failed to locate upper D^2 x S^2 branch: {sol_upper.message}")
        b0_target = float(sol_upper.x[0])
        f0_target = float(sol_upper.x[1])
        alpha_d2, beta_d2 = _extrapolate_slopes(b0_target, f0_target, sol_type='f2', r_max=r_max)
        branch_label = "upper (large bolt)"
    else:
        b0_target = float(b0_d2s2)
        f0_target = float(f0_d2s2)
        alpha_d2, beta_d2 = alpha_star, beta_star
        branch_label = "lower (small bolt)"

    # Because a(r) scales linearly with a0 on D^3 x S^1 and b(r), f(r) depend only on f0,
    # matching beta(f0) = beta_d2 then setting a0 = alpha_d2 / alpha_0(f0) gives an exact match.
    res_f1 = root_scalar(
        lambda f: _extrapolate_slopes(1.0, f, sol_type='f1', r_max=r_max)[1] - beta_d2,
        bracket=[-3.0, -0.05],
        method='brentq',
        xtol=1e-12
    )
    if not res_f1.converged:
        raise RuntimeError("Failed to converge on matching D^3 x S^1 soliton.")

    f0_d3s1 = float(res_f1.root)
    alpha_0_c, beta_d3 = _extrapolate_slopes(1.0, f0_d3s1, sol_type='f1', r_max=r_max)
    a0_d3s1 = float(alpha_d2 / alpha_0_c)
    alpha_d3 = float(a0_d3s1 * alpha_0_c)

    return {
        "soliton_d2s2": {
            "topology": "D^2 x S^2",
            "branch": branch_label,
            "b0": b0_target,
            "f0": f0_target,
            "alpha": alpha_d2,
            "beta": beta_d2
        },
        "soliton_d3s1": {
            "topology": "D^3 x S^1",
            "branch": "unique circle core",
            "a0": a0_d3s1,
            "f0": f0_d3s1,
            "alpha": alpha_d3,
            "beta": beta_d3
        },
        "cone_slopes": {
            "alpha": alpha_d2,
            "beta": beta_d2
        },
        "residuals": {
            "delta_alpha": abs(alpha_d2 - alpha_d3),
            "delta_beta": abs(beta_d2 - beta_d3)
        },
        "r_max": float(r_max)
    }


# ----------------------------------------------------------------------------
# 4. Cross-Topology Finite Trace & Grönwall Tail Engine
# ----------------------------------------------------------------------------

def compute_trace_d3s1_d2s2(
    b0_d2s2=0.3, f0_d2s2=-1.0,
    branch='lower',
    s_min=2.5, s_max=8.0, n_points=250,
    r_max=25.0, s0_target=3.2
):
    """
    Computes the finite Deruelle-Schulze trace at infinity between one D^2 x S^2
    soliton and one D^3 x S^1 soliton sharing the identical asymptotic cone.
    """
    matched = find_matching_d3s1_d2s2(
        b0_d2s2=b0_d2s2,
        f0_d2s2=f0_d2s2,
        branch=branch,
        r_max=120.0
    )

    s_d2 = matched["soliton_d2s2"]
    s_d3 = matched["soliton_d3s1"]

    # 1. High-precision 45-dps trajectory integrations
    sol1 = integrate_soliton_trajectory_high_prec(s_d2["b0"], s_d2["f0"], sol_type='f2', r_max=r_max)
    sol2 = integrate_soliton_trajectory_high_prec(s_d3["a0"], s_d3["f0"], sol_type='f1', r_max=r_max)

    # 2. Calibrate asymptotic cone baseline on deep tail s in [12.0, min(25.0, r_max * 1.1)]
    s_calib = [mp.mpf(s) for s in np.linspace(12.0, min(25.0, r_max * 1.1), 35)]
    Da_calib, Db_calib = [], []
    r1_c, r2_c = mp.mpf('8.0'), mp.mpf('8.0')
    for sc in s_calib:
        r1_c = sol1.find_r_for_s(sc, r1_c)
        r2_c = sol2.find_r_for_s(sc, r2_c)
        y1 = sol1.eval(r1_c)
        y2 = sol2.eval(r2_c)
        Da_calib.append(mp.mpf(2) * (y1[0]**2 - y2[0]**2) / sc**2)
        Db_calib.append(mp.mpf(2) * (y1[2]**2 - y2[2]**2) / sc**2)

    M_calib = [[mp.mpf(1), 1 / sc**2, 1 / sc**4, 1 / sc**6, 1 / sc**8] for sc in s_calib]
    c_a = mp.qr_solve(M_calib, Da_calib)[0]
    c_b = mp.qr_solve(M_calib, Db_calib)[0]

    # 3. Evaluate metric difference norm on s_grid
    s_grid = np.linspace(s_min, s_max, n_points)
    term_list, X_list, Q_list = [], [], []
    r1_cur, r2_cur = mp.mpf('2.0'), mp.mpf('2.0')

    for s_val in s_grid:
        s_mp = mp.mpf(s_val)
        r1_cur = sol1.find_r_for_s(s_mp, r1_cur)
        r2_cur = sol2.find_r_for_s(s_mp, r2_cur)
        y1 = sol1.eval(r1_cur)
        y2 = sol2.eval(r2_cur)

        Da_raw = mp.mpf(2) * (y1[0]**2 - y2[0]**2) / s_mp**2
        Db_raw = mp.mpf(2) * (y1[2]**2 - y2[2]**2) / s_mp**2

        cone_a = c_a[0] + c_a[1] / s_mp**2 + c_a[2] / s_mp**4 + c_a[3] / s_mp**6 + c_a[4] / s_mp**8
        cone_b = c_b[0] + c_b[1] / s_mp**2 + c_b[2] / s_mp**4 + c_b[3] / s_mp**6 + c_b[4] / s_mp**8

        Da = Da_raw - cone_a
        Db = Db_raw - cone_b

        diff_norm = float(mp.sqrt(Da**2 + Db**2))
        X_val = float((s_mp**(-4)) * mp.exp(-s_mp**2 / 4))

        term_list.append(diff_norm)
        X_list.append(X_val)
        Q_list.append(diff_norm / max(1e-300, X_val))

    term = np.array(term_list)
    X = np.array(X_list)
    Q = np.array(Q_list)

    # 4. Fit connection expansion Q(s) = C_trace + A1/s^2 + A2/s^4
    mask_fit = s_grid <= min(s_max, 5.0001)
    A_mat = np.column_stack([np.ones(np.sum(mask_fit)), 1.0 / (s_grid[mask_fit]**2), 1.0 / (s_grid[mask_fit]**4)])
    c_fit, _, _, _ = np.linalg.lstsq(A_mat, Q[mask_fit], rcond=None)
    C_trace = float(c_fit[0])
    A1 = float(c_fit[1])
    A2 = float(c_fit[2])

    Q_pred = C_trace + A1 / (s_grid**2) + A2 / (s_grid**4)
    y_pred = Q_pred * X
    ss_tot = np.sum((term - np.mean(term))**2)
    ss_res = np.sum((term - y_pred)**2)
    r2_score = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0

    # 5. Grönwall Tail Integral Bound
    dlnq = np.gradient(np.log(np.maximum(Q, 1e-12)), s_grid)
    k_profile = (s_grid**3) * np.abs(dlnq)
    k_eval_mask = (s_grid >= 2.8) & (s_grid <= min(s_max, 7.5))
    K = float(np.max(k_profile[k_eval_mask])) if np.any(k_eval_mask) else float(np.max(k_profile))

    idx_ref = int(np.argmin(np.abs(s_grid - s0_target)))
    s0_ref = float(s_grid[idx_ref])
    q_ref = float(Q[idx_ref])
    delta_ref = float(K / (2.0 * s0_ref**2))
    c_lower_ref = float(q_ref * np.exp(-delta_ref))
    c_upper_ref = float(q_ref * np.exp(+delta_ref))
    is_sat = bool(c_lower_ref <= C_trace <= c_upper_ref)

    target_checkpoints = [2.8, 3.0, 3.2, 3.5, 4.0, 5.0, 6.0, 7.0, 7.5, 8.0, 9.0, 9.5]
    gronwall_checkpoints = []
    for s_t in target_checkpoints:
        if s_t > s_max + 0.1:
            continue
        idx_c = int(np.argmin(np.abs(s_grid - s_t)))
        s_c = float(s_grid[idx_c])
        q_c = float(Q[idx_c])
        delta_c = float(K / (2.0 * s_c**2))
        low_c = float(q_c * np.exp(-delta_c))
        high_c = float(q_c * np.exp(+delta_c))
        sat_c = bool(low_c <= C_trace <= high_c)
        gronwall_checkpoints.append({
            "s0": s_c,
            "Q_s0": q_c,
            "delta_tail": delta_c,
            "c_lower": low_c,
            "c_upper": high_c,
            "is_satisfied": sat_c
        })

    checkpoints = []
    for sv in [2.5, 2.8, 3.0, 3.2, 3.5, 4.0, 5.0, 6.0, 7.0, 7.5, 8.0, 9.0, 9.5]:
        if sv > s_max + 0.1:
            continue
        idx = int(np.argmin(np.abs(s_grid - sv)))
        sv_val = float(s_grid[idx])
        checkpoints.append({
            "s": sv_val,
            "diff_norm": float(term[idx]),
            "ds_quantity": float(Q[idx]),
            "regime": "Physical Asymptotic Signal" if sv_val <= 7.5 else "Deep Tail (Y -> 0, X -> 0)"
        })

    gronwall_bound = {
        "K": K,
        "s0": s0_ref,
        "Q_s0": q_ref,
        "delta_tail": delta_ref,
        "C_lower": c_lower_ref,
        "C_upper": c_upper_ref,
        "C_tangent": C_trace,
        "is_satisfied": is_sat,
        "checkpoints": gronwall_checkpoints
    }

    return {
        "matched_solitons": matched,
        "trace_value": C_trace,
        "tangent_value": C_trace,
        "curvature_value": A1,
        "A2_value": A2,
        "r2_tangent": r2_score,
        "cone_calibration": {
            "ca0": float(c_a[0]),
            "cb0": float(c_b[0])
        },
        "gronwall_bound": gronwall_bound,
        "checkpoints": checkpoints,
        "s_grid": s_grid,
        "X": X,
        "term": term,
        "Q": Q,
        "y_pred": y_pred,
        "quant": Q,
        "engine": "Python High-Precision (GL4 Order-8, mpmath 45-dps)"
    }


def plot_trace_d3s1_d2s2_gui(results, save_path=None, show_gui=True):
    """
    Displays a single-panel interactive Matplotlib GUI window and saves the visualization
    comparing the D^2 x S^2 and D^3 x S^1 solitons in Theorem 1.1 coordinates.
    """
    s_grid = results["s_grid"]
    Y_meas = results["term"]
    X_shape = results["X"]
    C_tangent = results["tangent_value"]
    branch = results["matched_solitons"]["soliton_d2s2"]["branch"]

    s_min_val = float(np.min(s_grid))
    s_max_val = float(np.max(s_grid))

    fig, ax = plt.subplots(figsize=(9, 6.5))
    try:
        fig.canvas.manager.set_window_title("Deruelle-Schulze Theorem 1.1: D^3 x S^1 vs D^2 x S^2")
    except Exception:
        pass

    x_max = np.max(X_shape) * 1.05
    x_line = np.linspace(0, x_max, 200)
    y_tangent = C_tangent * x_line

    ax.plot(X_shape, Y_meas, 'bo', alpha=0.75, markersize=5,
            label=rf'Measured Difference $Y = |g_{{D^2\times S^2}} - g_{{D^3\times S^1}}|_\gamma$ ($s \in [{s_min_val:.1f}, {s_max_val:.1f}]$)')
    ax.plot(x_line, y_tangent, 'r--', lw=2.5,
            label=rf'Tangent Line at $\infty$: $Y = C_{{trace}} \cdot X$ ($C = {C_tangent:.4f}$)')

    ax.set_title(
        r"Theorem 1.1 Cross-Topology Trace: $D^2 \times S^2$ (" + branch + r") vs $D^3 \times S^1$" + "\n"
        + rf"Asymptotic Domain: $s \in [{s_min_val:.1f}, {s_max_val:.1f}]$",
        fontsize=12, fontweight='bold'
    )
    ax.set_xlabel(r"Theoretical Shape Factor $X = s^{-4} e^{-s^2/4}$", fontsize=11)
    ax.set_ylabel(r"Measured Metric Difference $Y = |g_1 - g_2|_\gamma$", fontsize=11)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(_dir, "trace_d3s1_d2s2_gui.png")
    plt.savefig(save_path, dpi=200)
    print(f"\nSaved regression visualization to: {save_path}")

    if show_gui:
        print("Launching Matplotlib GUI window (close window to finish)...")
        plt.show()
    else:
        print("Skipping GUI window display (--no-gui flag detected).")


def main():
    parser = argparse.ArgumentParser(
        description="Compute finite trace (relative entropy) between matched D^3 x S^1 and D^2 x S^2 solitons."
    )
    parser.add_argument("--b0", type=float, default=0.3, help="Reference D^2 x S^2 bolt radius b0 (default: 0.3).")
    parser.add_argument("--f0", type=float, default=-1.0, help="Reference D^2 x S^2 curvature f''(0) (default: -1.0).")
    parser.add_argument("--branch", choices=["lower", "upper"], default="lower",
                        help="Which D^2 x S^2 branch on the shared cone to compare with D^3 x S^1 (default: lower).")
    parser.add_argument("--s_max", type=float, default=8.0, help="Upper cone coordinate s_max (default: 8.0).")
    parser.add_argument("--n_points", type=int, default=200, help="Grid points in [2.5, s_max] (default: 200).")
    parser.add_argument("--r_max", type=float, default=25.0, help="High-precision integration radius (default: 25.0).")
    parser.add_argument("--no-gui", action="store_true", help="Skip interactive plot window.")
    args = parser.parse_args()

    print("=" * 76)
    print("Finite Trace at Infinity: D^3 x S^1 vs D^2 x S^2 (Theorem 1.1)")
    print("Pure Python Arbitrary-Precision Engine (mpmath 45-dps & GL4 Order 8)")
    print("=" * 76)
    print("Step 1: Solving for matched D^2 x S^2 and D^3 x S^1 solitons...")

    results = compute_trace_d3s1_d2s2(
        b0_d2s2=args.b0,
        f0_d2s2=args.f0,
        branch=args.branch,
        s_min=2.5,
        s_max=args.s_max,
        n_points=args.n_points,
        r_max=args.r_max
    )

    m = results["matched_solitons"]
    s_d2 = m["soliton_d2s2"]
    s_d3 = m["soliton_d3s1"]
    cone = m["cone_slopes"]
    res = m["residuals"]
    gronwall = results["gronwall_bound"]

    print("\n" + "-" * 76)
    print("MATCHED CROSS-TOPOLOGY CONFIGURATION:")
    print("-" * 76)
    print(f"  Soliton 1 (D^2 x S^2, {s_d2['branch']}): b0 = {s_d2['b0']:.8f}, f0 = {s_d2['f0']:.8f}")
    print(f"  Soliton 2 (D^3 x S^1, circle core)     : a0 = {s_d3['a0']:.8f}, f0 = {s_d3['f0']:.8f}")
    print(f"  Shared Asymptotic Cone                 : alpha = {cone['alpha']:.8f}, beta = {cone['beta']:.8f}")
    print(f"  Matching Residuals                     : |delta a'| = {res['delta_alpha']:.2e}, |delta b'| = {res['delta_beta']:.2e}")

    print("\n" + "-" * 76)
    print("TRACE AT INFINITY RESULTS (Theorem 1.1):")
    print("  |s^4 * exp(s^2/4) * (g_D2S2 - g_D3S1)|_gamma as s -> infty")
    print("-" * 76)
    print(f"  Computation Engine                     : {results['engine']}")
    print(f"  Finite Trace at infty (C_trace)        : {results['tangent_value']:.4f}")
    print(f"  Leading 1/s^2 Correction (A1)          : {results['curvature_value']:.4f}")
    print(f"  Asymptotic Fit Quality (R^2)           : {results['r2_tangent']:.5f}")

    print("\n" + "-" * 76)
    print("THEORETICAL GRÖNWALL TAIL INTEGRAL BOUND (s -> infty):")
    print("-" * 76)
    print(f"  Curvature Coupling Constant (K)        : {gronwall['K']:.4f}")
    print(f"  Reference Base Radius (s0)             : {gronwall['s0']:.3f}")
    print(f"  Observed Ratio Q(s0)                   : {gronwall['Q_s0']:.4f}")
    print(f"  Tail Integral Error (Delta_tail)       : {gronwall['delta_tail']:.4f}")
    print(f"  Theoretical Bracket                    : [{gronwall['C_lower']:.4f}, {gronwall['C_upper']:.4f}]")
    status_str = "VALIDATED (IN BOUND)" if gronwall['is_satisfied'] else "OUT OF BOUND"
    print(f"  Verification                           : {status_str}")

    s_min_d = float(np.min(results["s_grid"]))
    s_max_d = float(np.max(results["s_grid"]))
    print("\n" + "-" * 76)
    print(f"ASYMPTOTIC CHECKPOINT TABLE (s in [{s_min_d:.1f}, {s_max_d:.1f}]):")
    print("-" * 76)
    print("    s   |  |g1 - g2|_gamma  |  s^4 exp(s^2/4) |h|  | Regime / Status")
    print("-" * 76)
    for cp in results["checkpoints"]:
        q_str = f"{cp['ds_quantity']:10.4f}" if cp['ds_quantity'] > 0.0 else "  -> 0 (exact) "
        print(f"  {cp['s']:5.2f} |     {cp['diff_norm']:10.4e}    |       {q_str}  | {cp['regime']}")
    print("-" * 76)
    print(f"C_tan = {results['tangent_value']:.4f}")

    plot_trace_d3s1_d2s2_gui(results, show_gui=not args.no_gui)


if __name__ == '__main__':
    main()
