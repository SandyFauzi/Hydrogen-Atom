# src/gpu_kernels.jl
# CUDA kernels untuk komputasi grid 3D fungsi gelombang di GPU

include("wavefunction.jl")

# CUDA opsional: mesin tanpa NVIDIA tetap bisa jalan lewat compute_orbital_cpu
const CUDA_OK = try
    @eval using CUDA
    true
catch
    false
end

if CUDA_OK
@eval begin

"""
CUDA Kernel: Hitung |ψ|² dan fase pada setiap voxel grid 3D.
Setiap thread = 1 voxel. Total thread = N³.
"""
function density_kernel!(density, phase, axis, n, l, m, a0, N)
    # Tentukan posisi thread dalam grid 3D
    ix = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    iy = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    iz = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if ix <= N && iy <= N && iz <= N
        # Koordinat Kartesian dari axis
        x = axis[ix]
        y = axis[iy]
        z = axis[iz]

        # Kartesian → Bola
        r = sqrt(x*x + y*y + z*z)
        r = max(r, Float32(1e-10))              # hindari r=0 (singularitas)
        theta = acos(clamp(z/r, -1f0, 1f0))     # θ ∈ [0, π]
        phi = atan(y, x)                         # φ ∈ [-π, π]

        # Hitung ψ (real, imag) lalu |ψ|² dan fase
        psi_re, psi_im = psi_nlm(n, l, m, r, theta, phi)
        density[ix, iy, iz] = psi_re*psi_re + psi_im*psi_im
        phase[ix, iy, iz]   = atan(psi_im, psi_re)
    end
    return nothing
end

"""
    compute_orbital_gpu(n, l, m; N=200, scale=4.0) -> (density, phase, axis)

Hitung grid 3D |ψ|² dan fase di GPU, lalu transfer ke CPU.
- N: resolusi grid (N³ voxel)
- scale: r_max = n² × scale (dalam a₀)
"""
function compute_orbital_gpu(n::Int, l::Int, m::Int; N::Int=200, scale::Float32=4f0)
    r_max = Float32(n^2) * scale
    
    axis_cpu = range(-r_max, r_max, length=N) |> collect .|> Float32
    axis_gpu = CuArray(axis_cpu)

    density_gpu = CUDA.zeros(Float32, N, N, N)
    phase_gpu   = CUDA.zeros(Float32, N, N, N)

    # Konfigurasi launch: blok 8×8×8 = 512 thread/blok
    threads = (8, 8, 8)
    blocks  = (cld(N, 8), cld(N, 8), cld(N, 8))

    @cuda threads=threads blocks=blocks density_kernel!(
        density_gpu, phase_gpu, axis_gpu,
        Int32(n), Int32(l), Int32(m), Float32(a₀), Int32(N)
    )

    CUDA.synchronize()

    # Transfer GPU → CPU (GLMakie belum support CuArray)
    density_cpu = Array(density_gpu)
    phase_cpu   = Array(phase_gpu)

    return density_cpu, phase_cpu, axis_cpu
end

end # @eval
else
    compute_orbital_gpu(args...; kwargs...) =
        error("CUDA tidak tersedia di mesin ini; pakai compute_orbital_cpu")
end

"""
    compute_orbital_cpu(n, l, m; N=100, scale=4.0) -> (density, phase, axis)

Fallback CPU — untuk testing tanpa GPU atau grid kecil.
"""
function compute_orbital_cpu(n::Int, l::Int, m::Int; N::Int=100, scale::Float64=4.0)
    r_max = n^2 * scale
    axis = range(-r_max, r_max, length=N) |> collect

    density = zeros(Float64, N, N, N)
    phase   = zeros(Float64, N, N, N)

    for iz in 1:N, iy in 1:N, ix in 1:N
        x, y, z = axis[ix], axis[iy], axis[iz]
        r = sqrt(x^2 + y^2 + z^2)
        r = max(r, 1e-10)
        theta = acos(clamp(z/r, -1.0, 1.0))
        phi = atan(y, x)

        psi_re, psi_im = psi_nlm(n, l, m, r, theta, phi)
        density[ix, iy, iz] = psi_re^2 + psi_im^2
        phase[ix, iy, iz]   = atan(psi_im, psi_re)
    end

    return density, phase, axis
end
