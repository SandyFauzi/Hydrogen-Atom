# Validasi fisika fungsi gelombang - tabel verifikasi untuk paper.
#
# Cek numerik terhadap nilai analitik:
#   1. Normalisasi radial : integral R_nl^2 r^2 dr = 1
#   2. Normalisasi sudut  : integral |Y_lm|^2 dOmega = 1
#   3. Nilai harap <r>    : integral r R_nl^2 r^2 dr = (n^2/2)[3 - l(l+1)/n^2]
#   4. Simpul radial      : jumlah perubahan tanda R_nl = n - l - 1
#
# Jalankan: julia test_physics.jl

include("src/wavefunction.jl")

using Printf

function integrate_radial(n, l; moment=0)
    # Integral trapesium r^moment * R_nl^2 * r^2 dr pada [0, r_max]
    r_max = 4.0 * n^2 + 20.0
    r = range(1e-8, r_max, length=20_000)
    f = [ri^moment * radial_wavefunction(n, l, ri)^2 * ri^2 for ri in r]
    dr = step(r)
    return dr * (sum(f) - (f[1] + f[end]) / 2)
end

function integrate_angular(l, m)
    # Integral trapesium |Y_lm|^2 sin(theta) dtheta dphi
    thetas = range(0, pi, length=400)
    phis = range(0, 2 * pi, length=400)
    dphi = step(phis)
    dtheta = step(thetas)
    total = 0.0
    for (i, th) in enumerate(thetas)
        vals = [begin
                    Yre, Yim = spherical_harmonic(l, m, th, ph)
                    Yre^2 + Yim^2
                end for ph in phis]
        row = dphi * (sum(vals) - (vals[1] + vals[end]) / 2) * sin(th)
        w = (i == 1 || i == length(thetas)) ? 0.5 : 1.0
        total += w * row * dtheta
    end
    return total
end

function count_radial_nodes(n, l)
    # Hitung perubahan tanda R_nl pada (0, r_max)
    r = range(1e-6, 4.0 * n^2 + 20.0, length=20_000)
    R = [radial_wavefunction(n, l, ri) for ri in r]
    signs = filter(!=(0.0), sign.(R))
    return count(i -> signs[i] != signs[i-1], 2:length(signs))
end

println("--- VALIDASI FISIKA (Julia) ---\n")
states = [(1,0,0), (2,0,0), (2,1,0), (2,1,1), (3,1,-1),
          (3,2,2), (4,3,-3), (4,2,0), (5,4,4)]

@printf("%-10s %12s %12s %10s %10s %9s %10s\n",
        "(n,l,m)", "int R^2", "int |Y|^2", "<r> num", "<r> teori", "node num", "node teori")
all_ok = true
for (n, l, m) in states
    norm_r = integrate_radial(n, l)
    norm_y = integrate_angular(l, m)
    r_num  = integrate_radial(n, l, moment=1)
    r_ana  = expected_r(n, l)
    nd_num = count_radial_nodes(n, l)
    nd_ana = radial_nodes(n, l)

    ok = abs(norm_r - 1) < 1e-4 && abs(norm_y - 1) < 1e-4 &&
         abs(r_num - r_ana) / r_ana < 1e-4 && nd_num == nd_ana
    global all_ok &= ok
    @printf("(%d,%d,%+d)   %12.8f %12.8f %10.4f %10.4f %9d %10d  %s\n",
            n, l, m, norm_r, norm_y, r_num, r_ana, nd_num, nd_ana, ok ? "OK" : "GAGAL")
end

println()
@assert all_ok "Ada validasi yang gagal!"
println("Semua validasi fisika LULUS.")
