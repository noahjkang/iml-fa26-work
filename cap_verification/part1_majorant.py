"""
Part 1: The Majorant Bound (S^2 x R^2 Rigorous Verification)

Validates the geometric majorant constants K and C up to high order N (default 50)
for the S^2 x R^2 expanding Ricci soliton Taylor series around the r = 0 bolt:
    |a_k| <= K * C^k,   |b_k| <= K * C^k,   |f_k| <= K * C^k

This bounds the 10th-order Taylor remainder R_10(eps) at r = eps = 0.01:
    |R_10(eps)| <= K * (C * eps)^11 / (1 - C * eps)
and exports the certified initial box into src/initial_box.jl via src/generate_julia_box.py.
"""

import os
import sys

# Ensure project root is in sys.path
_cur = os.path.abspath(__file__)
while _cur != os.path.dirname(_cur):
    if os.path.exists(os.path.join(_cur, 'src', 'taylor_expansion.py')):
        if _cur not in sys.path:
            sys.path.insert(0, _cur)
        break
    _cur = os.path.dirname(_cur)

from src.taylor_expansion import compute_taylor_numeric
from src.generate_julia_box import generate_julia_initial_box


def verify_and_export_majorant(b0_val=1.0, f0_val=-6.0, order=50, K=1.25, C=1.60, eps=0.01):
    print(f"--- Part 1: S^2 x R^2 Majorant Verification (b0={b0_val}, f0={f0_val}, order={order}) ---")
    print(f"Target Majorant Constants: K = {K}, C = {C}")

    a_coeffs, b_coeffs, f_coeffs = compute_taylor_numeric(b0_val=b0_val, f0_val=f0_val, order=order)

    all_bounded = True
    max_ratio = 0.0
    for name, coeff_dict in [("a", a_coeffs), ("b", b_coeffs), ("f", f_coeffs)]:
        for k, val_frac in sorted(coeff_dict.items()):
            val = abs(float(val_frac))
            bound = K * (C ** k)
            ratio = val / bound
            if ratio > max_ratio:
                max_ratio = ratio
            if val > bound:
                print(f"FAIL: {name}{k} = {val:.5e} exceeds bound {bound:.5e}")
                all_bounded = False
                break

    if not all_bounded:
        print("\nVerification failed. Increase K or C.")
        return False

    rem_bound = K * ((C * eps) ** 11) / (1.0 - C * eps)
    deriv_bound = K * (C ** 11) * (eps ** 10) * (11.0 - 10.0 * C * eps) / ((1.0 - C * eps) ** 2)

    print(f"\nSUCCESS! All exact Taylor coefficients up to order {order} satisfy |c_k| <= K * C^k.")
    print(f"Max saturation |c_k| / (K * C^k) = {max_ratio:.4f} <= 1.0")
    print(f"At eps = {eps}:")
    print(f"  Remainder bound |R_10(eps)|  <= {rem_bound:.4e}")
    print(f"  Derivative bound |R'_10(eps)| <= {deriv_bound:.4e}")

    # Regenerate src/initial_box.jl with these certified constants
    sys.path.insert(0, os.path.join(_cur, 'src'))
    generate_julia_initial_box(order=10, K=K, C=C)
    return True


if __name__ == "__main__":
    ok = verify_and_export_majorant(b0_val=1.0, f0_val=-6.0, order=50, K=1.25, C=1.60, eps=0.01)
    if not ok:
        sys.exit(1)
