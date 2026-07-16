import math
import time
import numpy as np
from numba import njit
import pyvista as pv
from .wavefunction import probability_density, energy_level, radial_nodes, expected_r

# ==============================================================
# SAMPLING (rejection sampling, Numba-accelerated)
# ==============================================================
@njit(cache=True)
def sample_particles(n, l, m, N_particles):
    r_max = float(n**2) * 4.0 + 5.0
    max_prob = 0.0
    for ir in range(1, 201):
        for ith in range(1, 101):
            r = ir * r_max / 200.0
            theta = ith * math.pi / 100.0
            p = probability_density(n, l, m, r, theta, 0.0) * r**2 * math.sin(theta)
            if p > max_prob:
                max_prob = p
    max_prob *= 1.05

    xs = np.empty(N_particles)
    ys = np.empty(N_particles)
    zs = np.empty(N_particles)
    probs = np.empty(N_particles)
    collected = 0

    while collected < N_particles:
        r = np.random.random() * r_max
        theta = np.random.random() * math.pi
        phi = np.random.random() * 2.0 * math.pi
        dice = np.random.random() * max_prob
        p = probability_density(n, l, m, r, theta, phi) * r**2 * math.sin(theta)
        if p > dice:
            xs[collected] = r * math.sin(theta) * math.cos(phi)
            ys[collected] = r * math.sin(theta) * math.sin(phi)
            zs[collected] = r * math.cos(theta)
            # Warna pakai |psi|^2 lokal; pdf gabungan (r^2 sin theta) bikin
            # partikel dekat sumbu z gelap -> celah palsu di visual
            probs[collected] = probability_density(n, l, m, r, theta, phi)
            collected += 1
    max_d = probs.max()
    if max_d > 0.0:
        for i in range(N_particles):
            probs[i] = (probs[i] / max_d) ** 0.4
    return xs, ys, zs, probs

# ==============================================================
# COLORMAP
# ==============================================================
def orbital_colormap():
    """Custom colormap mirip versi Julia."""
    from matplotlib.colors import LinearSegmentedColormap
    colors = [
        (0.0,  0.0,  0.0,  0.0),
        (0.05, 0.0,  0.15, 0.1),
        (0.15, 0.0,  0.4,  0.2),
        (0.3,  0.0,  0.6,  0.3),
        (0.5,  0.0,  0.7,  0.4),
        (0.7,  0.1,  0.5,  0.5),
        (0.85, 0.2,  0.3,  0.6),
        (0.95, 0.4,  0.1,  0.7),
        (1.0,  0.65, 0.0,  0.8),
        (1.0,  0.85, 0.3,  0.9),
        (1.0,  1.0,  0.8,  0.95),
        (1.0,  1.0,  1.0,  1.0),
    ]
    return LinearSegmentedColormap.from_list('orbital', colors, N=256)

# ==============================================================
# RENDER: Partikel Dinamis (PyVista)
# ==============================================================
def render_orbital_dynamic(n, l, m, N_particles=50000):
    pool_size = N_particles * 3
    print(f"  Sampling pool {pool_size} partikel ...")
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
    r_max_vis = float(n**2) * 4.0

    # === Setup PyVista ===
    pv.set_plot_theme("dark")
    plotter = pv.Plotter(window_size=(1280, 900))
    plotter.set_background("black")

    # Proton
    proton = pv.Sphere(radius=0.15, center=(0, 0, 0))
    plotter.add_mesh(proton, color="white")

    # Grid axes
    half = float(r_max_vis)
    for axis_name, direction in [("x", [1,0,0]), ("y", [0,1,0]), ("z", [0,0,1])]:
        d = np.array(direction, dtype=float)
        line = pv.Line(-half * d, half * d)
        plotter.add_mesh(line, color="steelblue", opacity=0.25, line_width=1)

    # Point cloud
    points = np.column_stack([xs, ys, zs])
    cloud = pv.PolyData(points)
    cloud["prob"] = probs.astype(np.float32)
    plotter.add_mesh(cloud, scalars="prob", cmap=orbital_colormap(),
                     clim=[0, 0.5], point_size=3,
                     render_points_as_spheres=True, lighting=False)

    # Title
    orbit_str = "↺ CCW" if m > 0 else ("↻ CW" if m < 0 else "—")
    title = (f"⚛ ψ({n},{l},{m})  |  E={energy_level(n):.2f} eV"
             f"  |  nodes: {radial_nodes(n,l)}r + {l}θ"
             f"  |  ⟨r⟩={expected_r(n,l):.1f} a₀"
             f"  |  orbit: {orbit_str}  |  N={N_particles}")
    plotter.add_text(title, position="lower_left", font_size=9, color="white")
    plotter.add_text(f"⚛  Orbital Atom Hidrogen  |  ψ({n}, {l}, {m})",
                     position="upper_edge", font_size=14, color="white")

    # === FPS state ===
    fps_state = {"actor": None}

    # === Animasi ===
    swap_count = max(int(N_particles * 0.01), 10)
    pool_idx = N_particles
    frame_count = 0
    t_last_fps = time.time()

    def update_callback():
        nonlocal frame_count, t_last_fps, pool_idx

        # 1. Orbit partikel (m != 0)
        if m != 0:
            phis[:] += omegas
            xs[:] = rs * sin_th * np.cos(phis)
            ys[:] = rs * sin_th * np.sin(phis)
            zs[:] = rs * cos_th

        # 2. Pool swap 1% — vectorized numpy
        targets = np.random.randint(0, N_particles, size=swap_count)
        pidx = np.arange(pool_idx, pool_idx + swap_count) % pool_size
        pool_idx = (pool_idx + swap_count) % pool_size

        px, py, pz = pool_xs[pidx], pool_ys[pidx], pool_zs[pidx]
        xs[targets] = px
        ys[targets] = py
        zs[targets] = pz
        probs[targets] = pool_probs[pidx]

        rn = np.maximum(np.sqrt(px**2 + py**2 + pz**2), 1e-10)
        rs[targets] = rn
        cos_th[targets] = np.clip(pz / rn, -1.0, 1.0)
        sin_th[targets] = np.sqrt(1.0 - cos_th[targets]**2)
        phis[targets] = np.arctan2(py, px)
        omegas[targets] = np.clip(omega_scale / np.maximum(rn**2 * sin_th[targets]**2, 0.01), -omega_max, omega_max)

        cloud.points = np.column_stack([xs, ys, zs])
        cloud["prob"] = probs.astype(np.float32)

        # 3. FPS counter
        frame_count += 1
        t_now = time.time()
        dt = t_now - t_last_fps
        if dt >= 0.5:
            fps_val = frame_count / dt
            if fps_state["actor"] is not None:
                plotter.remove_actor(fps_state["actor"])
            fps_state["actor"] = plotter.add_text(
                f"FPS: {fps_val:.1f}", position="upper_left",
                font_size=10, color="lime")
            frame_count = 0
            t_last_fps = t_now

    print("  Animasi dimulai!")
    plotter.show(interactive_update=True, auto_close=False)

    try:
        while plotter.render_window.GetMapped():
            update_callback()
            plotter.update()
            time.sleep(0.001)
    except Exception:
        pass

    try:
        plotter.close()
    except Exception:
        pass

# ==============================================================
# RENDER STATIS (volume / iso / scatter)
# ==============================================================
def render_orbital(density, phase, axis, n, l, m, mode="volume"):
    import pyvista as pv

    pv.set_plot_theme("dark")
    plotter = pv.Plotter(window_size=(1200, 800))
    plotter.set_background("black")
    max_dens = density.max()

    N = len(axis)
    grid = pv.ImageData(dimensions=(N, N, N),
                        spacing=((axis[-1]-axis[0])/(N-1),)*3,
                        origin=(axis[0], axis[0], axis[0]))
    grid["density"] = density.flatten(order="F")
    grid["phase"] = phase.flatten(order="F")

    if mode == "volume":
        plotter.add_volume(grid, scalars="density", cmap="hot",
                           opacity="sigmoid", clim=[0.01*max_dens, max_dens])
    elif mode == "iso":
        for lev in [0.05, 0.15, 0.40]:
            contour = grid.contour([lev * max_dens], scalars="density")
            if contour.n_points > 0:
                plotter.add_mesh(contour, opacity=0.3, cmap="coolwarm")
    elif mode == "scatter":
        mask = density > max_dens * 0.01
        idx = np.argwhere(mask)
        if len(idx) > 100000:
            sel = np.random.choice(len(idx), 100000, replace=False)
            idx = idx[sel]
        pts = np.column_stack([axis[idx[:,0]], axis[idx[:,1]], axis[idx[:,2]]])
        ph = phase[mask][:len(pts)] if len(idx) <= 100000 else phase[idx[:,0], idx[:,1], idx[:,2]]
        cloud = pv.PolyData(pts)
        cloud["phase"] = ph
        cmap = "RdBu" if m == 0 else "twilight"
        plotter.add_mesh(cloud, scalars="phase", cmap=cmap, point_size=3,
                         render_points_as_spheres=True)

    plotter.add_text(f"ψ({n},{l},{m}) — mode: {mode}", font_size=14, color="white")
    plotter.show()
