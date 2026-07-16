# Validasi fisika fungsi gelombang - tabel verifikasi untuk paper.
#
# Cek numerik terhadap nilai analitik:
#   1. Normalisasi radial : integral R_nl^2 r^2 dr = 1
#   2. Normalisasi sudut  : integral |Y_lm|^2 dOmega = 1
#   3. Nilai harap <r>    : integral r R_nl^2 r^2 dr = (n^2/2)[3 - l(l+1)/n^2]
#   4. Simpul radial      : jumlah perubahan tanda R_nl = n - l - 1
#
# Jalankan: python test_physics.py

import math
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.wavefunction import radial_wavefunction, expected_r, radial_nodes
from src.math_functions import spherical_harmonic


def integrate_radial(n, l, moment=0):
    # Integral trapesium r^moment * R_nl^2 * r^2 dr pada [0, r_max]
    r_max = 4.0 * n**2 + 20.0
    r = np.linspace(1e-8, r_max, 20000)
    R = np.array([radial_wavefunction(n, l, ri) for ri in r])
    return np.trapezoid(r**moment * R**2 * r**2, r)


def integrate_angular(l, m):
    # Integral trapesium |Y_lm|^2 sin(theta) dtheta dphi
    theta = np.linspace(0, math.pi, 400)
    phi = np.linspace(0, 2 * math.pi, 400)
    total = np.zeros(len(theta))
    for i, th in enumerate(theta):
        vals = np.array([sum(c**2 for c in spherical_harmonic(l, m, th, ph)) for ph in phi])
        total[i] = np.trapezoid(vals, phi) * math.sin(th)
    return np.trapezoid(total, theta)


def count_radial_nodes(n, l):
    # Hitung perubahan tanda R_nl pada (0, r_max)
    r = np.linspace(1e-6, 4.0 * n**2 + 20.0, 20000)
    R = np.array([radial_wavefunction(n, l, ri) for ri in r])
    signs = np.sign(R)
    signs = signs[signs != 0]
    return int(np.sum(signs[1:] != signs[:-1]))


if __name__ == "__main__":
    print("--- VALIDASI FISIKA (Python) ---\n")
    states = [(1, 0, 0), (2, 0, 0), (2, 1, 0), (2, 1, 1), (3, 1, -1),
              (3, 2, 2), (4, 3, -3), (4, 2, 0), (5, 4, 4)]

    print(f"{'(n,l,m)':<10} {'int R^2':>12} {'int |Y|^2':>12} {'<r> num':>10} {'<r> teori':>10} {'node num':>9} {'node teori':>10}")
    all_ok = True
    for n, l, m in states:
        norm_r = integrate_radial(n, l)
        norm_y = integrate_angular(l, m)
        r_num = integrate_radial(n, l, moment=1)
        r_ana = expected_r(n, l)
        nd_num = count_radial_nodes(n, l)
        nd_ana = radial_nodes(n, l)

        ok = (abs(norm_r - 1) < 1e-4 and abs(norm_y - 1) < 1e-4
              and abs(r_num - r_ana) / r_ana < 1e-4 and nd_num == nd_ana)
        all_ok &= ok
        flag = "OK" if ok else "GAGAL"
        print(f"({n},{l},{m:+d})   {norm_r:>12.8f} {norm_y:>12.8f} {r_num:>10.4f} {r_ana:>10.4f} {nd_num:>9d} {nd_ana:>10d}  {flag}")

    print()
    assert all_ok, "Ada validasi yang gagal!"
    print("Semua validasi fisika LULUS.")
