# render_mp4.jl
# Render simulasi orbital atom hidrogen ke file MP4
# Penggunaan: julia render_mp4.jl [n] [l] [m] [durasi_detik] [fps] [output.mp4]
# Contoh:     julia render_mp4.jl 4 3 1 10 60 orbital_4f.mp4

include("src/gpu_kernels.jl")
include("src/visualization.jl")

function render_to_mp4(n::Int, l::Int, m::Int;
                       duration::Float64=10.0,
                       fps::Int=60,
                       filename::String="orbital_$(n)$(l)$(m).mp4",
                       N_particles::Int=50000,
                       resolution::Tuple{Int,Int}=(1920, 1080),
                       zoom::Float64=0.1)

    total_frames = round(Int, duration * fps)
    dt = 1.0 / fps

    println("\n" * "="^55)
    println(" ⚛  RENDER MP4 — Orbital ψ($n, $l, $m)")
    println("="^55)
    println("→ Resolusi: $(resolution[1])×$(resolution[2])")
    println("→ Durasi: $(duration)s @ $(fps) FPS = $total_frames frames")
    println("→ Output: $filename")

    # === SAMPLING ===
    pool_size = N_particles * 3
    println("\n  Sampling pool $pool_size partikel ...")
    pool_xs, pool_ys, pool_zs, pool_probs = sample_particles(n, l, m, pool_size)

    xs = pool_xs[1:N_particles]
    ys = pool_ys[1:N_particles]
    zs = pool_zs[1:N_particles]
    probs = pool_probs[1:N_particles]

    # Koordinat bola
    rs     = sqrt.(xs.^2 .+ ys.^2 .+ zs.^2)
    rs    .= max.(rs, 1e-10)
    thetas = acos.(clamp.(zs ./ rs, -1.0, 1.0))
    phis   = atan.(ys, xs)
    sin_th = sin.(thetas)
    cos_th = cos.(thetas)

    # Kecepatan sudut Bohmian: omega = hbar*m / (mu * r^2 sin^2(theta)), skala dan clip proporsional m
    omega_scale = 0.02 * m
    omega_max = 0.08 * abs(m)
    omegas = Float64[clamp(omega_scale / max(rs[i]^2 * sin_th[i]^2, 0.01), -omega_max, omega_max) for i in 1:N_particles]
    r_max_vis = Float64(n^2) * 4.0
    r_sampling = Float64(n^2) * 4.0 + 5.0  # radius maks partikel

    # === SETUP SCENE (offscreen) ===
    set_theme!(theme_black())
    fig = Figure(size = resolution)

    # Title bar
    Label(fig[1, 1], "⚛  Orbital Atom Hidrogen  |  ψ($n, $l, $m)",
        fontsize = 22, color = :white, halign = :center, tellwidth = false)

    # 3D Scene
    ax3d = LScene(fig[2, 1], show_axis = false)

    # Info bar
    orbit_str = m != 0 ? (m > 0 ? "↺ CCW" : "↻ CW") : "—"
    info_str = "⚛ ψ($n,$l,$m)  |  E=$(round(energy_level(n),digits=2)) eV" *
               "  |  nodes: $(radial_nodes(n,l))r + $(l)θ" *
               "  |  ⟨r⟩=$(round(expected_r(n,l),digits=1)) a₀" *
               "  |  orbit: $orbit_str  |  N=$N_particles"
    Label(fig[3, 1], info_str, fontsize = 14, color = RGBAf(1,1,1,0.6),
        halign = :left, tellwidth = false)

    rowsize!(fig.layout, 1, 30)
    rowsize!(fig.layout, 3, 25)

    # 3D Grid
    draw_3d_grid!(ax3d, r_max_vis; n_divs=5)

    # Proton
    mesh!(ax3d, Sphere(Point3f(0), 0.15f0), color = :white)

    # Observable partikel
    pos_buf = Point3f.(xs, ys, zs)
    col_buf = Float32.(probs)
    positions = Observable(pos_buf)
    colors = Observable(col_buf)

    scatter!(ax3d, positions,
        color = colors,
        colormap = orbital_colormap(),
        colorrange = (0.0, 0.5),
        markersize = 3,
        overdraw = true
    )

    # === KAMERA: zoom_factor mengontrol seberapa dekat kamera ===
    # zoom=0.6 → dekat (atom besar), zoom=1.5 → jauh (atom kecil)
    cam_dist = r_sampling * zoom
    cam3d!(ax3d.scene,
        eyeposition = Vec3f(cam_dist, cam_dist * 0.8, cam_dist * 0.5),
        lookat = Vec3f(0, 0, 0),
        upvector = Vec3f(0, 0, 1)
    )

    # === RECORD ===
    swap_count = max(round(Int, N_particles * 0.01), 10)
    pool_idx = N_particles

    println("\n  🎬 Recording $total_frames frames ...")
    t_start = time()

    Makie.record(fig, filename, 1:total_frames; framerate = fps) do frame_num
        # 1. Orbit (m ≠ 0)
        if m != 0
            @inbounds for i in 1:N_particles
                phis[i] += omegas[i]
                pos_buf[i] = Point3f(
                    rs[i] * sin_th[i] * cos(phis[i]),
                    rs[i] * sin_th[i] * sin(phis[i]),
                    rs[i] * cos_th[i]
                )
            end
        end

        # 2. Pool swap 1%
        @inbounds for _ in 1:swap_count
            target = rand(1:N_particles)
            pool_idx = pool_idx % pool_size + 1
            px, py, pz = pool_xs[pool_idx], pool_ys[pool_idx], pool_zs[pool_idx]
            pos_buf[target] = Point3f(px, py, pz)
            col_buf[target] = Float32(pool_probs[pool_idx])

            r_new = max(sqrt(px^2 + py^2 + pz^2), 1e-10)
            rs[target] = r_new
            cos_th[target] = clamp(pz / r_new, -1.0, 1.0)
            sin_th[target] = sqrt(1.0 - cos_th[target]^2)
            phis[target] = atan(py, px)
            omegas[target] = clamp(omega_scale / max(r_new^2 * sin_th[target]^2, 0.01), -omega_max, omega_max)
        end

        notify(positions)
        notify(colors)

        # Progress
        if frame_num % fps == 0
            elapsed = time() - t_start
            pct = round(100 * frame_num / total_frames, digits=1)
            eta = round((elapsed / frame_num) * (total_frames - frame_num), digits=1)
            println("    Frame $frame_num/$total_frames ($pct%) — ETA: $(eta)s")
        end
    end

    elapsed_total = round(time() - t_start, digits=1)
    println("\n  ✅ Selesai! $(elapsed_total)s")
    println("  📁 File: $filename")
    println("  📐 Resolusi: $(resolution[1])×$(resolution[2]) @ $(fps) FPS")
end

# === CLI ===
function main_render()
    if length(ARGS) >= 3
        n = parse(Int, ARGS[1])
        l = parse(Int, ARGS[2])
        m = parse(Int, ARGS[3])
        duration = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 10.0
        fps = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 60
        filename = length(ARGS) >= 6 ? ARGS[6] : "orbital_$(n)$(l)$(m).mp4"
    else
        print("Bilangan kuantum n [>0]     : "); n = parse(Int, readline())
        print("Bilangan kuantum l [0..$(n-1)]  : "); l = parse(Int, readline())
        print("Bilangan kuantum m [-$l..$l] : "); m = parse(Int, readline())
        print("Durasi (detik) [10]         : "); s = readline(); duration = isempty(s) ? 10.0 : parse(Float64, s)
        print("FPS [60]                    : "); s = readline(); fps = isempty(s) ? 60 : parse(Int, s)
        print("Output [orbital.mp4]        : "); s = readline(); filename = isempty(s) ? "orbital_$(n)$(l)$(m).mp4" : s
    end

    @assert n >= 1        "n harus >= 1"
    @assert 0 <= l < n    "l harus 0 <= l < n"
    @assert -l <= m <= l  "m harus -l <= m <= l"

    render_to_mp4(n, l, m; duration, fps, filename)
end

main_render()
