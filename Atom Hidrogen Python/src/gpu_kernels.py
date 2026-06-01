import math
import numpy as np
from numba import njit, prange

try:
    from numba import cuda
    GPU_AVAILABLE = cuda.is_available()
except Exception:
    GPU_AVAILABLE = False

A0 = 1.0

# ==============================================================
# CUDA DEVICE FUNCTIONS (duplikasi math, wajib untuk Numba CUDA)
# ==============================================================
if GPU_AVAILABLE:

    @cuda.jit(device=True)
    def _d_laguerre(n, alpha, x):
        L_prev = 1.0
        if n == 0:
            return L_prev
        L_curr = 1.0 + alpha - x
        if n == 1:
            return L_curr
        for k in range(1, n):
            L_next = ((2*k+1+alpha-x)*L_curr - (k+alpha)*L_prev) / (k+1)
            L_prev = L_curr
            L_curr = L_next
        return L_curr

    @cuda.jit(device=True)
    def _d_legendre(l, m, x):
        pmm = 1.0
        if m > 0:
            somx2 = math.sqrt((1.0-x)*(1.0+x))
            fact = 1.0
            for i in range(1, m+1):
                pmm *= -fact * somx2
                fact += 2.0
        if l == m:
            return pmm
        pmm1 = x * (2*m+1) * pmm
        if l == m+1:
            return pmm1
        pll = 0.0
        for ll in range(m+2, l+1):
            pll = ((2*ll-1)*x*pmm1 - (ll+m-1)*pmm) / (ll-m)
            pmm = pmm1
            pmm1 = pll
        return pll

    @cuda.jit(device=True)
    def _d_ylm(l, m, theta, phi):
        abs_m = abs(m)
        norm = math.sqrt((2*l+1) / (4.0*math.pi))
        for i in range(l-abs_m+1, l+abs_m+1):
            norm /= math.sqrt(float(i))
        plm = _d_legendre(l, abs_m, math.cos(theta))
        Y_re = norm * plm * math.cos(abs_m * phi)
        Y_im = norm * plm * math.sin(abs_m * phi)
        if m < 0:
            sign = 1 if abs_m % 2 == 0 else -1
            Y_re = sign * Y_re
            Y_im = sign * (-Y_im)
        return Y_re, Y_im

    @cuda.jit(device=True)
    def _d_radial(n, l, r):
        rho = 2.0 * r / (n * A0)
        norm_sq = (2.0 / (n * A0)) ** 3
        ratio = 1.0
        for k in range(n-l, n+l+1):
            ratio /= k
        ratio /= 2 * n
        norm = math.sqrt(norm_sq * ratio)
        return norm * math.exp(-rho/2.0) * rho**l * _d_laguerre(n-l-1, 2*l+1, rho)

    @cuda.jit(device=True)
    def _d_psi(n, l, m, r, theta, phi):
        R = _d_radial(n, l, r)
        Y_re, Y_im = _d_ylm(l, m, theta, phi)
        return R * Y_re, R * Y_im

    # ==============================================================
    # CUDA KERNEL
    # ==============================================================
    @cuda.jit
    def density_kernel(density, phase, axis, n, l, m, a0, N):
        ix = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
        iy = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
        iz = cuda.blockIdx.z * cuda.blockDim.z + cuda.threadIdx.z
        if ix < N and iy < N and iz < N:
            x = axis[ix]
            y = axis[iy]
            z = axis[iz]
            r = math.sqrt(x*x + y*y + z*z)
            r = max(r, 1e-10)
            ct = z / r
            ct = max(min(ct, 1.0), -1.0)
            theta = math.acos(ct)
            phi = math.atan2(y, x)
            psi_re, psi_im = _d_psi(n, l, m, r, theta, phi)
            density[ix, iy, iz] = psi_re*psi_re + psi_im*psi_im
            phase[ix, iy, iz] = math.atan2(psi_im, psi_re)


def compute_orbital_gpu(n, l, m, N=200, scale=4.0):
    """Hitung grid 3D |ψ|² dan fase di GPU."""
    r_max = np.float32(n**2 * scale)
    axis_cpu = np.linspace(-r_max, r_max, N).astype(np.float32)
    axis_gpu = cuda.to_device(axis_cpu)
    density_gpu = cuda.to_device(np.zeros((N, N, N), dtype=np.float32))
    phase_gpu = cuda.to_device(np.zeros((N, N, N), dtype=np.float32))

    threads = (8, 8, 8)
    blocks = (math.ceil(N/8), math.ceil(N/8), math.ceil(N/8))
    density_kernel[blocks, threads](
        density_gpu, phase_gpu, axis_gpu,
        np.int32(n), np.int32(l), np.int32(m), np.float32(1.0), np.int32(N)
    )
    cuda.synchronize()
    return density_gpu.copy_to_host(), phase_gpu.copy_to_host(), axis_cpu


# ==============================================================
# CPU FALLBACK (pakai @njit)
# ==============================================================
from .wavefunction import psi_nlm as _cpu_psi

@njit(cache=True, parallel=True)
def _cpu_grid(density, phase, axis, n, l, m, N):
    for iz in prange(N):
        for iy in range(N):
            for ix in range(N):
                x, y, z = axis[ix], axis[iy], axis[iz]
                r = math.sqrt(x*x + y*y + z*z)
                r = max(r, 1e-10)
                ct = max(min(z/r, 1.0), -1.0)
                theta = math.acos(ct)
                phi = math.atan2(y, x)
                re, im = _cpu_psi(n, l, m, r, theta, phi)
                density[ix, iy, iz] = re*re + im*im
                phase[ix, iy, iz] = math.atan2(im, re)

def compute_orbital_cpu(n, l, m, N=100, scale=4.0):
    """Fallback CPU — untuk testing tanpa GPU."""
    r_max = n**2 * scale
    axis = np.linspace(-r_max, r_max, N).astype(np.float64)
    density = np.zeros((N, N, N), dtype=np.float64)
    phase = np.zeros((N, N, N), dtype=np.float64)
    _cpu_grid(density, phase, axis, n, l, m, N)
    return density, phase, axis
