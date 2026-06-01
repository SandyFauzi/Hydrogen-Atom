import math
from numba import njit

@njit(cache=True)
def assoc_laguerre(n, alpha, x):
    """Polinomial Laguerre tergeneralisasi L_n^(alpha)(x) via rekurensi 3-suku."""
    L_prev = 1.0
    if n == 0:
        return L_prev
    L_curr = 1.0 + alpha - x
    if n == 1:
        return L_curr
    for k in range(1, n):
        L_next = ((2*k + 1 + alpha - x) * L_curr - (k + alpha) * L_prev) / (k + 1)
        L_prev = L_curr
        L_curr = L_next
    return L_curr

@njit(cache=True)
def assoc_legendre(l, m, x):
    """Polinomial Legendre terasosiasi P_l^m(x), m >= 0, x = cos(theta)."""
    pmm = 1.0
    if m > 0:
        somx2 = math.sqrt((1.0 - x) * (1.0 + x))
        fact = 1.0
        for i in range(1, m + 1):
            pmm *= -fact * somx2
            fact += 2.0
    if l == m:
        return pmm
    pmm1 = x * (2 * m + 1) * pmm
    if l == m + 1:
        return pmm1
    pll = 0.0
    for ll in range(m + 2, l + 1):
        pll = ((2*ll - 1) * x * pmm1 - (ll + m - 1) * pmm) / (ll - m)
        pmm = pmm1
        pmm1 = pll
    return pll

@njit(cache=True)
def spherical_harmonic(l, m, theta, phi):
    """Harmonik bola Y_l^m(theta, phi) -> (Y_re, Y_im)."""
    abs_m = abs(m)
    norm = math.sqrt((2*l + 1) / (4.0 * math.pi))
    for i in range(l - abs_m + 1, l + abs_m + 1):
        norm /= math.sqrt(float(i))
    plm = assoc_legendre(l, abs_m, math.cos(theta))
    Y_re = norm * plm * math.cos(abs_m * phi)
    Y_im = norm * plm * math.sin(abs_m * phi)
    if m < 0:
        sign = 1 if abs_m % 2 == 0 else -1
        Y_re = sign * Y_re
        Y_im = sign * (-Y_im)
    return Y_re, Y_im
