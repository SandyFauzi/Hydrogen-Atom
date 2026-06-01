# src/wavefunction.jl
# Fungsi gelombang atom hidrogen dari komponen matematika dasar

include("math_functions.jl")

# Konstanta fisika (satuan atomik: a₀ = 1)
const a₀ = 1.0   # Radius Bohr

"""
    radial_wavefunction(n, l, r)

Fungsi gelombang radial R_{nl}(r) atom hidrogen.
Rumus:
  ρ = 2r/(n·a₀)
  R_{nl} = √[(2/(na₀))³ · (n-l-1)!/(2n·(n+l)!)] · e^{-ρ/2} · ρ^l · L_{n-l-1}^{2l+1}(ρ)
"""
@inline function radial_wavefunction(n::Integer, l::Integer, r::Real)
    ρ = 2r / (n * a₀)

    # Normalisasi iteratif — hindari overflow faktorial
    norm_sq = (2 / (n * a₀))^3
    ratio = 1.0
    for k in (n - l):(n + l)
        ratio /= k
    end
    ratio /= 2n
    norm = sqrt(norm_sq * ratio)

    return norm * exp(-ρ / 2) * ρ^l * assoc_laguerre(n - l - 1, 2l + 1, ρ)
end

"""
    psi_nlm(n, l, m, r, theta, phi) -> (psi_re, psi_im)

Fungsi gelombang lengkap ψ_{nlm}(r,θ,φ) = R_{nl}(r) · Y_l^m(θ,φ)
"""
@inline function psi_nlm(n::Integer, l::Integer, m::Integer, r::Real, theta::Real, phi::Real)
    R = radial_wavefunction(n, l, r)
    Y_re, Y_im = spherical_harmonic(l, m, theta, phi)
    return (R * Y_re, R * Y_im)
end

"""
    probability_density(n, l, m, r, theta, phi)

Kerapatan probabilitas |ψ_{nlm}|²
"""
@inline function probability_density(n::Integer, l::Integer, m::Integer, r::Real, theta::Real, phi::Real)
    psi_re, psi_im = psi_nlm(n, l, m, r, theta, phi)
    return psi_re^2 + psi_im^2
end

"""
    energy_level(n)

Energi orbital ke-n dalam eV: E_n = -13.6/n²
"""
energy_level(n::Integer) = -13.6 / n^2

"""
    radial_nodes(n, l) -> jumlah simpul radial = n - l - 1
"""
radial_nodes(n::Integer, l::Integer) = n - l - 1

"""
    expected_r(n, l) -> ⟨r⟩ dalam satuan a₀

Nilai harap posisi radial: ⟨r⟩ = (n²a₀/2)[3 - l(l+1)/n²]
"""
expected_r(n::Integer, l::Integer) = (n^2 * a₀ / 2) * (3 - l * (l + 1) / n^2)
