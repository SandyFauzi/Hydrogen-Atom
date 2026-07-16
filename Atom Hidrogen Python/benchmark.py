import time
import numpy as np
import math
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.wavefunction import psi_nlm
from src.gpu_kernels import compute_orbital_gpu, GPU_AVAILABLE

def compute_orbital_cpu(n, l, m, N=100, scale=4.0):
    r_max = n**2 * scale
    axis = np.linspace(-r_max, r_max, N)
    density = np.zeros((N, N, N))
    
    for i in range(N):
        x = axis[i]
        for j in range(N):
            y = axis[j]
            for k in range(N):
                z = axis[k]
                r = math.sqrt(x*x + y*y + z*z)
                r = max(r, 1e-10)
                ct = max(min(z / r, 1.0), -1.0)
                theta = math.acos(ct)
                phi = math.atan2(y, x)
                
                re, im = psi_nlm(n, l, m, r, theta, phi)
                density[i, j, k] = re*re + im*im
    return density

if __name__ == "__main__":
    print("--- BENCHMARK PYTHON ---")
    
    # 1. CPU Benchmark (100^3)
    N_cpu = 100
    print(f"Menjalankan CPU Benchmark ({N_cpu}x{N_cpu}x{N_cpu} = {N_cpu**3} voksel)...")
    compute_orbital_cpu(2, 1, 0, N=10)  # warmup: kompilasi numba psi_nlm tidak ikut terukur
    start = time.time()
    compute_orbital_cpu(2, 1, 0, N=N_cpu)
    cpu_time = time.time() - start
    print(f"-> Waktu CPU: {cpu_time:.4f} detik\n")
    
    # 2. GPU Benchmark (200^3)
    if GPU_AVAILABLE:
        N_gpu = 200
        print(f"Menjalankan GPU Benchmark ({N_gpu}x{N_gpu}x{N_gpu} = {N_gpu**3} voksel)...")
        # Warmup kernel
        compute_orbital_gpu(2, 1, 0, N=10)

        start = time.time()
        compute_orbital_gpu(2, 1, 0, N=N_gpu)
        gpu_time = time.time() - start
        print(f"-> Waktu GPU: {gpu_time:.4f} detik")
    else:
        print("GPU tidak tersedia - benchmark GPU dilewati.")
    
