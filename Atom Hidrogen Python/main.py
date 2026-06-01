import sys
import time
from src.gpu_kernels import GPU_AVAILABLE, compute_orbital_gpu, compute_orbital_cpu
from src.visualization import render_orbital_dynamic, render_orbital
from src.wavefunction import energy_level, radial_nodes

def main():
    print("\n" + "=" * 55)
    print(" ⚛  SIMULASI ORBITAL ATOM HIDROGEN — Python + GPU  ⚛")
    print("=" * 55)

    if len(sys.argv) >= 4:
        n, l, m = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
        mode = sys.argv[4] if len(sys.argv) >= 5 else "particles"
    else:
        n = int(input("Bilangan kuantum n [>0]     : "))
        l = int(input(f"Bilangan kuantum l [0..{n-1}]  : "))
        m = int(input(f"Bilangan kuantum m [-{l}..{l}] : "))
        mode = input("Mode (particles/volume/iso/scatter) : ") or "particles"

    assert n >= 1, "n harus >= 1"
    assert 0 <= l < n, "l harus 0 <= l < n"
    assert -l <= m <= l, "m harus -l <= m <= l"
    assert mode in ("particles", "volume", "iso", "scatter")

    print(f"\n→ Orbital ψ({n}, {l}, {m}) | Mode: {mode}")
    print(f"→ Energi: {energy_level(n):.4f} eV")
    print(f"→ Simpul radial: {radial_nodes(n, l)}")

    if mode == "particles":
        print("\n🔵 Mode partikel dinamis — sampling langsung dari |ψ|²")
        render_orbital_dynamic(n, l, m, N_particles=50000)
    else:
        if GPU_AVAILABLE:
            from numba import cuda
            print(f"\n🟢 GPU terdeteksi: {cuda.get_current_device().name}")
            print("→ Menghitung grid 200³ di GPU...")
            t = time.time()
            density, phase, axis = compute_orbital_gpu(n, l, m)
            print(f"   Selesai dalam {time.time()-t:.2f}s")
        else:
            print("\n🟡 GPU tidak tersedia — fallback ke CPU")
            print("→ Menghitung grid 100³ di CPU...")
            t = time.time()
            density, phase, axis = compute_orbital_cpu(n, l, m, N=100)
            print(f"   Selesai dalam {time.time()-t:.2f}s")

        print(f"→ Densitas max: {density.max()}")
        print("\n🎨 Merender orbital...")
        render_orbital(density, phase, axis, n, l, m, mode=mode)

if __name__ == "__main__":
    main()
