import sys
import os
import math
import numpy as np
import pyvista as pv

from src.visualization import sample_particles, orbital_colormap
from src.wavefunction import energy_level
from src.gpu_kernels import compute_orbital_gpu

def render_to_png(n, l, m, mode="particles", resolution=(1920, 1080)):
    # Output path
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "Image Plot")
    os.makedirs(output_dir, exist_ok=True)
    
    filename = f"python_{n}{l}{m}_{mode}.png"
    filepath = os.path.join(output_dir, filename)

    print("\n" + "=" * 55)
    print(f" ⚛  RENDER PNG (PYTHON) — Orbital ψ({n}, {l}, {m}) | Mode: {mode}")
    print("=" * 55)
    print(f"→ Resolusi: {resolution[0]}x{resolution[1]}")
    print(f"→ Output: {filepath}")

    plotter = pv.Plotter(off_screen=True, window_size=resolution)
    plotter.set_background("black")
    plotter.add_mesh(pv.Sphere(radius=0.15), color="white")

    if mode == "particles":
        N_particles = 100000
        print(f"\n  Sampling {N_particles} partikel ...")
        pool_xs, pool_ys, pool_zs, pool_probs = sample_particles(n, l, m, N_particles * 2)
        xs = pool_xs[:N_particles]
        ys = pool_ys[:N_particles]
        zs = pool_zs[:N_particles]
        probs = pool_probs[:N_particles]
        
        cloud = pv.PolyData(np.column_stack([xs, ys, zs]))
        cloud["prob"] = probs.astype(np.float32)
        plotter.add_mesh(cloud, scalars="prob", cmap=orbital_colormap(),
                         clim=[0, 0.5], point_size=4,
                         render_points_as_spheres=True, lighting=False)
    else:
        print("\n  Computing GPU grid ...")
        density, phase, axis = compute_orbital_gpu(n, l, m)
        if mode == "volume":
            grid = pv.ImageData()
            grid.dimensions = density.shape
            grid.origin = (axis[0], axis[0], axis[0])
            grid.spacing = (axis[1]-axis[0], axis[1]-axis[0], axis[1]-axis[0])
            grid.point_data["density"] = density.flatten(order="F")
            plotter.add_volume(grid, scalars="density", cmap=orbital_colormap(), opacity="linear", resolution=resolution)
        elif mode == "iso":
            grid = pv.ImageData()
            grid.dimensions = density.shape
            grid.origin = (axis[0], axis[0], axis[0])
            grid.spacing = (axis[1]-axis[0], axis[1]-axis[0], axis[1]-axis[0])
            grid.point_data["density"] = density.flatten(order="F")
            max_d = np.max(density)
            if max_d > 1e-35:
                contours = grid.contour([0.05 * max_d, 0.15 * max_d, 0.4 * max_d])
                plotter.add_mesh(contours, scalars="density", cmap=orbital_colormap(), opacity=0.7, smooth_shading=True)
            else:
                print("Warning: Max density too low for isosurface.")

    # HUD
    plotter.add_text(f"⚛ Python ψ({n},{l},{m}) | {mode.upper()} | E={energy_level(n):.2f} eV",
                     position="upper_edge", font_size=16, color="white")
    
    # Render
    plotter.screenshot(filepath)
    print(f"✔ Selesai! Tersimpan di {filepath}\n")

if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Penggunaan: python render_png.py [n] [l] [m] [mode]")
        print("Mode      : particles, volume, iso")
        print("Contoh    : python render_png.py 3 2 1 particles")
        sys.exit(1)
    
    n = int(sys.argv[1])
    l = int(sys.argv[2])
    m = int(sys.argv[3])
    mode = sys.argv[4]
    
    render_to_png(n, l, m, mode=mode)
