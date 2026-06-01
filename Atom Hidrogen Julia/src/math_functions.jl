# src/math_functions.jl
# Fondasi matematika untuk simulasi atom hidrogen
# Semua fungsi diimplementasi dari relasi rekurensi (tanpa library)
# Ditandai @inline agar bisa dipanggil dari CUDA kernel

"""
    assoc_laguerre(n, α, x)

Polinomial Laguerre tergeneralisasi L_n^(α)(x) via rekurensi 3-suku.
- n: derajat polinomial (integer ≥ 0)  
- α: parameter generalisasi (biasanya 2l+1 untuk atom hidrogen)
- x: variabel evaluasi (biasanya ρ = 2r/na₀)
"""
@inline function assoc_laguerre(n::Integer, α::Real, x::Real)
    # Basis rekurensi
    L_prev = one(x)           # L₀ = 1
    n == 0 && return L_prev
    
    L_curr = 1 + α - x        # L₁ = 1 + α - x
    n == 1 && return L_curr

    # Rekurensi naik: k = 1, 2, ..., n-1
    for k in 1:(n - 1)
        L_next = ((2k + 1 + α - x) * L_curr - (k + α) * L_prev) / (k + 1)
        L_prev = L_curr
        L_curr = L_next
    end
    return L_curr
end


"""
    assoc_legendre(l, m, x)

Polinomial Legendre terasosiasi P_l^m(x) via rekurensi.
- l: derajat (bilangan kuantum azimuth)
- m: orde (|bilangan kuantum magnetik|), harus m ≥ 0
- x: cos(θ), dalam rentang [-1, 1]
"""
@inline function assoc_legendre(l::Integer, m::Integer, x::Real)
    # Langkah 1: Hitung P_m^m (seed diagonal)
    # Rumus: P_m^m(x) = (-1)^m · (2m-1)!! · (1-x²)^(m/2)
    pmm = one(x)
    if m > 0
        # (1 - x²)^(1/2) = sin(θ) jika x = cos(θ)
        somx2 = sqrt((1 - x) * (1 + x))   # lebih stabil dari sqrt(1-x²)
        fact = one(x)                       # akan menjadi (2m-1)!!
        for i in 1:m
            pmm *= -fact * somx2            # akumulasi (-1)^m · (2m-1)!! · sinθ^m
            fact += 2                       # 1, 3, 5, 7, ... = (2i-1)
        end
    end
    l == m && return pmm

    # Langkah 2: P_{m+1}^m = x · (2m+1) · P_m^m
    pmm1 = x * (2m + 1) * pmm
    l == m + 1 && return pmm1

    # Langkah 3: Rekurensi naik l = m+2, m+3, ..., l
    pll = zero(x)
    for ll in (m + 2):l
        pll = ((2ll - 1) * x * pmm1 - (ll + m - 1) * pmm) / (ll - m)
        pmm = pmm1
        pmm1 = pll
    end
    return pll
end

"""
    spherical_harmonic(l, m, theta, phi) -> (Y_re, Y_im)

Harmonik bola Y_l^m(θ,φ), mengembalikan bagian real dan imajiner secara terpisah.
Mendukung m negatif via relasi: Y_l^{-m} = (-1)^m · conj(Y_l^m)
"""
@inline function spherical_harmonic(l::Integer, m::Integer, theta::Real, phi::Real)
    # Handle m negatif: Y_l^{-|m|} = (-1)^|m| · conjugate(Y_l^{|m|})
    abs_m = abs(m)
    
    # Hitung faktor normalisasi: √[(2l+1)/(4π) · (l-|m|)!/(l+|m|)!]
    # Gunakan rasio faktorial untuk menghindari overflow pada l besar
    norm = sqrt((2l + 1) / (4 * convert(typeof(theta), π)))
    # Hitung (l-|m|)! / (l+|m|)! secara iteratif
    for i in (l - abs_m + 1):(l + abs_m)
        norm /= sqrt(convert(typeof(theta), i))
    end

    # P_l^|m|(cosθ)
    plm = assoc_legendre(l, abs_m, cos(theta))
    
    # e^{i·|m|·φ} = cos(|m|φ) + i·sin(|m|φ)
    Y_re = norm * plm * cos(abs_m * phi)
    Y_im = norm * plm * sin(abs_m * phi)

    # Jika m negatif: Y_l^{-|m|} = (-1)^|m| · (Y_re - i·Y_im)
    if m < 0
        sign = iseven(abs_m) ? 1 : -1
        Y_re = sign * Y_re
        Y_im = sign * (-Y_im)    # conjugate membalik tanda imajiner
    end

    return (Y_re, Y_im)
end
