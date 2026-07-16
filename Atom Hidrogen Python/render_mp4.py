import sys
import math
import time
import numpy as np
import pyvista as pv
from src.visualization import sample_particles, orbital_colormap
from src.wavefunction import energy_level, radial_nodes, expected_r

def render_to_mp4(n, l, m, duration=10.0, fps=60, filename=None,
                  N_particles=50000, resolution=(1920, 1080), zoom=0.1):
    if filename is None:
        filename = f"orbital_{n}{l}{m}.mp4"
    total_frames = round(duration * fps)

    print("\n" + "=" * 55)
    print(f" ⚛  RENDER MP4 — Orbital ψ({n}, {l}, {m})")
    print("=" * 55)
    print(f"→ Resolusi: {resolution[0]}×{resolution[1]}")
    print(f"→ Durasi: {duration}s @ {fps} FPS = {total_frames} frames")
    print(f"→ Output: {filename}")

    # === SAMPLING ===
    pool_size = N_particles * 3
    print(f"\n  Sampling pool {pool_size} partikel ...")
    pool_xs, pool_ys, pool_zs, pool_probs = sample_particles(n, l, m, pool_size)

    xs = pool_xs[:N_particles].copy()
    ys = pool_ys[:N_particles].copy()
    zs = pool_zs[:N_particles].copy()
    probs = pool_probs[:N_particles].copy()

    rs = np.sqrt(xs**2 + ys**2 + zs**2)
    rs = np.maximum(rs, 1e-10)
    cos_th = np.clip(zs / rs, -1.0, 1.0)
    sin_th = np.sqrt(1.0 - cos_th**2)
    phis = np.arctan2(ys, xs)

    # Kecepatan sudut Bohmian: omega = hbar*m / (mu * r^2 sin^2(theta)), skala dan clip proporsional m
    omega_scale = 0.02 * m
    omega_max = 0.08 * abs(m)
    omegas = np.clip(omega_scale / np.maximum(rs**2 * sin_th**2, 0.01), -omega_max, omega_max)
    r_sampling = float(n**2) * 4.0 + 5.0

    # === SETUP SCENE (offscreen) ===
    plotter = pv.Plotter(off_screen=True, window_size=resolution)
    plotter.set_background("black")

    # Proton
    plotter.add_mesh(pv.Sphere(radius=0.15), color="white")

    # Point cloud
    cloud = pv.PolyData(np.column_stack([xs, ys, zs]))
    cloud["prob"] = probs.astype(np.float32)
    plotter.add_mesh(cloud, scalars="prob", cmap=orbital_colormap(),
                     clim=[0, 0.5], point_size=3,
                     render_points_as_spheres=True, lighting=False)

    # HUD
    orb = "↺ CCW" if m > 0 else ("↻ CW" if m < 0 else "—")
    plotter.add_text(f"⚛ ψ({n},{l},{m}) | E={energy_level(n):.2f} eV | {orb}",
                     position="upper_edge", font_size=14, color="white")

    # Kamera
    cam_dist = r_sampling * zoom
    plotter.camera_position = [
        (cam_dist, cam_dist * 0.8, cam_dist * 0.5), (0, 0, 0), (0, 0, 1)]

    plotter.open_movie(filename, framerate=fps)
    swap_count = max(int(N_particles * 0.01), 10)
    pool_idx = N_particles
    t_start = time.time()

    print(f"\n  🎬 Recording {total_frames} frames ...")
    for frame in range(total_frames):
        # 1. Orbit (m != 0)
        if m != 0:
            phis[:] += omegas
            xs[:] = rs * sin_th * np.cos(phis)
            ys[:] = rs * sin_th * np.sin(phis)
            zs[:] = rs * cos_th

        # 2. Pool swap 1%
        for _ in range(swap_count):
            t = np.random.randint(0, N_particles)
            pool_idx = (pool_idx + 1) % pool_size
            px, py, pz = pool_xs[pool_idx], pool_ys[pool_idx], pool_zs[pool_idx]
            xs[t], ys[t], zs[t] = px, py, pz
            probs[t] = pool_probs[pool_idx]
            rn = max(math.sqrt(px**2 + py**2 + pz**2), 1e-10)
            rs[t] = rn
            cos_th[t] = max(min(pz / rn, 1.0), -1.0)
            sin_th[t] = math.sqrt(1.0 - cos_th[t]**2)
            phis[t] = math.atan2(py, px)
            omegas[t] = max(min(omega_scale / max(rn**2 * sin_th[t]**2, 0.01), omega_max), -omega_max)

        cloud.points = np.column_stack([xs, ys, zs])
        cloud["prob"] = probs.astype(np.float32)
        plotter.write_frame()

        if (frame + 1) % fps == 0:
            elapsed = time.time() - t_start
            pct = 100 * (frame + 1) / total_frames
            eta = (elapsed / (frame + 1)) * (total_frames - frame - 1)
            print(f"    Frame {frame+1}/{total_frames} ({pct:.1f}%) — ETA: {eta:.1f}s")

    plotter.close()
    print(f"\n  ✅ Selesai! {time.time()-t_start:.1f}s → {filename}")


# === CLI ===
if __name__ == "__main__":
    if len(sys.argv) >= 4:
        n, l, m = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
        dur = float(sys.argv[4]) if len(sys.argv) >= 5 else 10.0
        fps = int(sys.argv[5]) if len(sys.argv) >= 6 else 60
        fn = sys.argv[6] if len(sys.argv) >= 7 else None
    else:
        n = int(input("n: "))
        l = int(input("l: "))
        m = int(input("m: "))
        s = input("Durasi [10]: "); dur = float(s) if s else 10.0
        s = input("FPS [60]: "); fps = int(s) if s else 60
        fn = input("Output [auto]: ") or None

    assert n >= 1 and 0 <= l < n and -l <= m <= l
    render_to_mp4(n, l, m, duration=dur, fps=fps, filename=fn)
