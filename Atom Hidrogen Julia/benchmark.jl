using Dates

# CUDA opsional: mesin tanpa NVIDIA tetap bisa jalankan benchmark CPU
const CUDA_OK = try
    @eval using CUDA
    true
catch
    false
end

function assoc_laguerre(n::Int, alpha::Float64, x::Float64)
    L_prev = 1.0
    n == 0 && return L_prev
    L_curr = 1.0 + alpha - x
    n == 1 && return L_curr
    for k in 1:(n-1)
        L_next = ((2k + 1 + alpha - x) * L_curr - (k + alpha) * L_prev) / (k + 1)
        L_prev = L_curr
        L_curr = L_next
    end
    return L_curr
end

function assoc_legendre(l::Int, m::Int, x::Float64)
    pmm = 1.0
    if m > 0
        somx2 = sqrt((1.0 - x)*(1.0 + x))
        fact = 1.0
        for i in 1:m
            pmm *= -fact * somx2
            fact += 2.0
        end
    end
    l == m && return pmm
    pmm1 = x * (2m + 1) * pmm
    l == m + 1 && return pmm1
    pll = 0.0
    for ll in (m+2):l
        pll = ((2ll - 1) * x * pmm1 - (ll + m - 1) * pmm) / (ll - m)
        pmm = pmm1
        pmm1 = pll
    end
    return pll
end

function spherical_harmonic(l::Int, m::Int, theta::Float64, phi::Float64)
    abs_m = abs(m)
    norm = sqrt((2l + 1) / (4.0 * pi))
    for i in (l - abs_m + 1):(l + abs_m)
        norm /= sqrt(Float64(i))
    end
    plm = assoc_legendre(l, abs_m, cos(theta))
    Y_re = norm * plm * cos(abs_m * phi)
    Y_im = norm * plm * sin(abs_m * phi)
    if m < 0
        sign = (abs_m % 2 == 0) ? 1.0 : -1.0
        Y_re = sign * Y_re
        Y_im = sign * (-Y_im)
    end
    return Y_re, Y_im
end

function radial_wavefunction(n::Int, l::Int, r::Float64)
    A0 = 1.0
    rho = 2.0 * r / (n * A0)
    norm_sq = (2.0 / (n * A0))^3
    ratio = 1.0
    for k in (n - l):(n + l)
        ratio /= k
    end
    ratio /= (2 * n)
    norm = sqrt(norm_sq * ratio)
    return norm * exp(-rho / 2.0) * rho^l * assoc_laguerre(n - l - 1, Float64(2l + 1), rho)
end

function psi_nlm(n::Int, l::Int, m::Int, r::Float64, theta::Float64, phi::Float64)
    R = radial_wavefunction(n, l, r)
    Y_re, Y_im = spherical_harmonic(l, m, theta, phi)
    return R * Y_re, R * Y_im
end

if CUDA_OK
@eval begin

function kernel_density(density, phase, axis, n::Int32, l::Int32, m::Int32, N::Int32)
    ix = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    iy = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    iz = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if ix <= N && iy <= N && iz <= N
        x = axis[ix]
        y = axis[iy]
        z = axis[iz]
        
        r = sqrt(x*x + y*y + z*z)
        r = max(r, 1f-10)
        
        ct = max(min(z / r, 1.0f0), -1.0f0)
        theta = acos(ct)
        phi = atan(y, x)
        
        re, im = psi_nlm(Int(n), Int(l), Int(m), Float64(r), Float64(theta), Float64(phi))
        
        density[ix, iy, iz] = Float32(re*re + im*im)
        phase[ix, iy, iz] = Float32(atan(im, re))
    end
    return nothing
end

function compute_orbital_gpu(n::Int, l::Int, m::Int, N::Int=200, scale::Float64=4.0)
    r_max = Float32(n^2 * scale)
    axis_cpu = range(-r_max, r_max, length=N)
    axis_gpu = CuArray{Float32}(axis_cpu)
    
    density_gpu = CUDA.zeros(Float32, N, N, N)
    phase_gpu = CUDA.zeros(Float32, N, N, N)
    
    threads = (8, 8, 8)
    blocks = (cld(N, threads[1]), cld(N, threads[2]), cld(N, threads[3]))
    
    @cuda threads=threads blocks=blocks kernel_density(density_gpu, phase_gpu, axis_gpu, Int32(n), Int32(l), Int32(m), Int32(N))
    CUDA.synchronize()

    return density_gpu
end

end # @eval
end

function compute_orbital_cpu(n::Int, l::Int, m::Int, N::Int=100, scale::Float64=4.0)
    r_max = n^2 * scale
    axis = collect(range(-r_max, r_max, length=N))
    density = zeros(Float64, N, N, N)
    for i in 1:N, j in 1:N, k in 1:N
        x, y, z = axis[i], axis[j], axis[k]
        r = max(sqrt(x*x + y*y + z*z), 1e-10)
        ct = clamp(z / r, -1.0, 1.0)
        theta = acos(ct)
        phi = atan(y, x)
        re, im = psi_nlm(n, l, m, r, theta, phi)
        density[i, j, k] = re*re + im*im
    end
    return density
end

println("--- BENCHMARK JULIA ---")

# 1. CPU Benchmark (100^3, serial), warmup dulu agar waktu kompilasi JIT tidak ikut terukur
N_cpu = 100
println("Menjalankan CPU Benchmark ($(N_cpu)x$(N_cpu)x$(N_cpu) = $(N_cpu^3) voksel)...")
compute_orbital_cpu(2, 1, 0, 10)  # warmup
t0 = time()
compute_orbital_cpu(2, 1, 0, N_cpu)
t1 = time()
println("-> Waktu CPU: ", round(t1 - t0, digits=4), " detik\n")

# 2. GPU Benchmark (200^3)
if CUDA_OK && CUDA.functional()
    println("CUDA is functional! Menjalankan GPU Benchmark (200^3)...")
    # Warmup
    compute_orbital_gpu(2, 1, 0, 10)

    t0 = time()
    compute_orbital_gpu(2, 1, 0, 200)
    t1 = time()
    println("-> Waktu GPU: ", round(t1 - t0, digits=4), " detik")
else
    println("CUDA is NOT functional in Julia.")
end
