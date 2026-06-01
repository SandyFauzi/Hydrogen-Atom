import math
from numba import njit
from .math_functions import assoc_laguerre, spherical_harmonic

A0 = 1.0  # Radius Bohr

@njit(cache=True)
def radial_wavefunction(n, l, r):
    """R_{nl}(r) atom hidrogen."""
    rho = 2.0 * r / (n * A0)
    norm_sq = (2.0 / (n * A0)) ** 3
    ratio = 1.0
    for k in range(n - l, n + l + 1):
        ratio /= k
    ratio /= 2 * n
    norm = math.sqrt(norm_sq * ratio)
    return norm * math.exp(-rho / 2.0) * rho**l * assoc_laguerre(n - l - 1, 2*l + 1, rho)

@njit(cache=True)
def psi_nlm(n, l, m, r, theta, phi):
    """ψ_{nlm} -> (psi_re, psi_im)"""
    R = radial_wavefunction(n, l, r)
    Y_re, Y_im = spherical_harmonic(l, m, theta, phi)
    return R * Y_re, R * Y_im

@njit(cache=True)
def probability_density(n, l, m, r, theta, phi):
    """|ψ_{nlm}|²"""
    re, im = psi_nlm(n, l, m, r, theta, phi)
    return re**2 + im**2

def energy_level(n):
    return -13.6 / n**2

def radial_nodes(n, l):
    return n - l - 1

def expected_r(n, l):
    return (n**2 * A0 / 2.0) * (3.0 - l * (l + 1) / n**2)
