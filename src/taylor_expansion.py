"""
Symbolic & Exact Rational Taylor Expansion Engine around r = 0 (S^2 x R^2)
=========================================================================

Computes the regular power series expansion at the bolt r = 0 for the
cohomogeneity-one expanding gradient Ricci soliton on S^2 x R^2:
    a(0) = 0, a'(0) = 1   (odd:  a(r) = r + a3*r^3 + a5*r^5 + ...)
    b(0) = b0 > 0, b'(0) = 0  (even: b(r) = b0 + b2*r^2 + b4*r^4 + ...)
    f(0) = 0, f'(0) = 0, f''(0) = f0 < 0  (even: f(r) = (f0/2)*r^2 + f4*r^4 + ...)
"""

from fractions import Fraction
import sympy as sp


def compute_taylor_series(order=10):
    """
    Symbolically solves the denominator-cleared soliton ODE recurrences
    in terms of (b0, f0) up to degree `order` (even) for b, f and `order + 1` (odd) for a.
    """
    r = sp.Symbol('r')
    b0 = sp.Symbol('b0')
    f0 = sp.Symbol('f0')

    a_coeffs = {1: sp.S(1)}
    b_coeffs = {0: b0}
    f_coeffs = {0: sp.S(0), 2: f0 / 2}

    for k in range(2, order + 1, 2):
        b_coeffs[k] = sp.Symbol(f'b{k}')
        a_coeffs[k + 1] = sp.Symbol(f'a{k + 1}')
        if k > 2:
            f_coeffs[k] = sp.Symbol(f'f{k}')

    a_series = sum(c * r**k for k, c in a_coeffs.items())
    b_series = sum(c * r**k for k, c in b_coeffs.items())
    f_series = sum(c * r**k for k, c in f_coeffs.items())

    a_prime = sp.diff(a_series, r)
    a_double_prime = sp.diff(a_prime, r)
    b_prime = sp.diff(b_series, r)
    b_double_prime = sp.diff(b_prime, r)
    f_prime = sp.diff(f_series, r)
    f_double_prime = sp.diff(f_prime, r)

    # Denominator-cleared ODE system:
    # eq1: a*b*f'' - b*a'' - 2*a*b'' + a*b = 0
    # eq2: b*a'' + 2*a'*b' - b*a'*f' - a*b = 0
    # eq3: a*b*b'' - a*(1 - (b')^2) + b*a'*b' - a*b*b'*f' - a*b^2 = 0
    eq1 = a_series * b_series * f_double_prime - b_series * a_double_prime - 2 * a_series * b_double_prime + a_series * b_series
    eq2 = b_series * a_double_prime + 2 * a_prime * b_prime - b_series * a_prime * f_prime - a_series * b_series
    eq3 = a_series * b_series * b_double_prime - a_series * (1 - b_prime**2) + b_series * a_prime * b_prime - a_series * b_series * b_prime * f_prime - a_series * b_series**2

    eq1_exp = sp.series(eq1, r, 0, order + 1).removeO()
    eq2_exp = sp.series(eq2, r, 0, order + 1).removeO()
    eq3_exp = sp.series(eq3, r, 0, order + 1).removeO()

    sol_dict = {}
    for k in range(2, order + 1, 2):
        step_vars = [b_coeffs[k], a_coeffs[k + 1]] + ([f_coeffs[k]] if k > 2 else [])
        step_eqs = [
            eq3_exp.coeff(r, k - 1).subs(sol_dict),
            eq2_exp.coeff(r, k - 1).subs(sol_dict),
        ] + ([eq1_exp.coeff(r, k - 1).subs(sol_dict)] if k > 2 else [])

        step_sol = sp.solve(step_eqs, step_vars)
        if isinstance(step_sol, dict):
            sol_dict.update(step_sol)
        elif isinstance(step_sol, list) and len(step_sol) > 0:
            sol_dict.update(dict(zip(step_vars, step_sol[0])))

    return sol_dict, a_coeffs, b_coeffs, f_coeffs


def compute_taylor_numeric(b0_val, f0_val, order=50):
    """
    Computes exact rational Taylor coefficients for (b0, f0) on S^2 x R^2
    up to degree `order` using Cauchy convolution recurrences.
    """
    b0 = Fraction(b0_val).limit_denominator(10**12)
    f0 = Fraction(f0_val).limit_denominator(10**12)

    a = {1: Fraction(1)}
    b = {0: b0}
    f = {0: Fraction(0), 2: f0 / 2}

    def conv(u, v, n):
        return sum(u.get(j, Fraction(0)) * v.get(n - j, Fraction(0)) for j in range(n + 1))

    def deriv(u):
        return {k - 1: k * v for k, v in u.items() if k >= 1}

    for k in range(2, order + 1, 2):
        ap, bp, fp = deriv(a), deriv(b), deriv(f)
        app, bpp, fpp = deriv(ap), deriv(bp), deriv(fp)

        # Solve eq3 at r^(k-1) for b[k]
        res3 = (
            sum(a.get(i, Fraction(0)) * conv(b, bpp, k - 1 - i) for i in range(k))
            - (a.get(k - 1, Fraction(0)) - sum(a.get(i, Fraction(0)) * conv(bp, bp, k - 1 - i) for i in range(k)))
            + sum(b.get(i, Fraction(0)) * conv(ap, bp, k - 1 - i) for i in range(k))
            - sum(a.get(i, Fraction(0)) * sum(b.get(j, Fraction(0)) * conv(bp, fp, k - 1 - i - j) for j in range(k - i)) for i in range(k))
            - sum(a.get(i, Fraction(0)) * conv(b, b, k - 1 - i) for i in range(k))
        )
        b[k] = -res3 / (a[1] * b[0] * k * (k - 1))
        bp, bpp = deriv(b), deriv(deriv(b))

        # Solve eq2 at r^(k-1) for a[k+1]
        res2 = (
            sum(b.get(i, Fraction(0)) * app.get(k - 1 - i, Fraction(0)) for i in range(k))
            + 2 * conv(ap, bp, k - 1)
            - sum(b.get(i, Fraction(0)) * conv(ap, fp, k - 1 - i) for i in range(k))
            - conv(a, b, k - 1)
        )
        a[k + 1] = -res2 / (b[0] * (k + 1) * k)
        ap, app = deriv(a), deriv(deriv(a))

        if k > 2:
            # Solve eq1 at r^(k-1) for f[k]
            res1 = (
                sum(a.get(i, Fraction(0)) * conv(b, fpp, k - 1 - i) for i in range(k))
                - conv(b, app, k - 1)
                - 2 * conv(a, bpp, k - 1)
                + conv(a, b, k - 1)
            )
            f[k] = -res1 / (a[1] * b[0] * k * (k - 1))

    return a, b, f


if __name__ == "__main__":
    solutions, _, _, _ = compute_taylor_series(order=6)
    print("S^2 x R^2 Symbolic Taylor Solutions (order <= 6):")
    for k, v in solutions.items():
        print(f"  {k} = {sp.simplify(v)}")
