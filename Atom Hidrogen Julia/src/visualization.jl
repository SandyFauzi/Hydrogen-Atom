# src/visualization.jl
# Orbital atom hidrogen — partikel dinamis dengan GLMakie

using GLMakie
using ColorSchemes
using Random

# ============================================================
# SAMPLING
# ============================================================

function sample_particles(n::Int, l::Int, m::Int, N_particles::Int)
    r_max = Float64(n^2) * 4.0 + 5.0

    max_prob = 0.0
    for ir in 1:200, ith in 1:100
        r = ir * r_max / 200
        theta = ith * π / 100
        p = probability_density(n, l, m, r, theta, 0.0) * r^2 * sin(theta)
        max_prob = max(max_prob, p)
    end
    max_prob *= 1.05

    xs = Vector{Float64}(undef, N_particles)
    ys = Vector{Float64}(undef, N_particles)
    zs = Vector{Float64}(undef, N_particles)
    probs = Vector{Float64}(undef, N_particles)
    collected = 0
    batch_size = N_particles * 5

    while collected < N_particles
        r_batch = rand(batch_size) .* r_max
        theta_batch = rand(batch_size) .* π
        phi_batch = rand(batch_size) .* 2π
        dice = rand(batch_size) .* max_prob
        for i in 1:batch_size
            collected >= N_particles && break
            r = r_batch[i]; theta = theta_batch[i]; phi = phi_batch[i]
            p = probability_density(n, l, m, r, theta, phi) * r^2 * sin(theta)
            if p > dice[i]
                collected += 1
                xs[collected] = r * sin(theta) * cos(phi)
                ys[collected] = r * sin(theta) * sin(phi)
                zs[collected] = r * cos(theta)
                # Warna pakai |psi|^2 lokal; pdf gabungan (r^2 sin theta) bikin
                # partikel dekat sumbu z gelap -> celah palsu di visual
                probs[collected] = probability_density(n, l, m, r, theta, phi)
            end
        end
    end
    max_d = maximum(probs)
    if max_d > 0.0
        probs .= (probs ./ max_d) .^ 0.4
    end
    return xs, ys, zs, probs
end

# ============================================================
# 3D GRID
# ============================================================

function draw_3d_grid!(ax3d, r_max; n_divs=4)
    half = Float32(r_max)
    ticks = range(-half, half, length=n_divs+1)
    gc = RGBAf(0.3, 0.4, 0.6, 0.12)
    for y in ticks, z in ticks
        lines!(ax3d, [Point3f(-half,y,z), Point3f(half,y,z)], color=gc, linewidth=0.5)
    end
    for x in ticks, z in ticks
        lines!(ax3d, [Point3f(x,-half,z), Point3f(x,half,z)], color=gc, linewidth=0.5)
    end
    for x in ticks, y in ticks
        lines!(ax3d, [Point3f(x,y,-half), Point3f(x,y,half)], color=gc, linewidth=0.5)
    end
    ac = RGBAf(0.4, 0.5, 0.7, 0.25)
    lines!(ax3d, [Point3f(-half,0,0), Point3f(half,0,0)], color=ac, linewidth=1)
    lines!(ax3d, [Point3f(0,-half,0), Point3f(0,half,0)], color=ac, linewidth=1)
    lines!(ax3d, [Point3f(0,0,-half), Point3f(0,0,half)], color=ac, linewidth=1)
end

# ============================================================
# COLORMAP
# ============================================================

function orbital_colormap()
    cgrad([
        RGBAf(0.0,  0.0,  0.0,  0.0),
        RGBAf(0.05, 0.0,  0.15, 0.05),
        RGBAf(0.15, 0.0,  0.4,  0.12),
        RGBAf(0.3,  0.0,  0.6,  0.2),
        RGBAf(0.5,  0.0,  0.7,  0.3),
        RGBAf(0.7,  0.1,  0.5,  0.4),
        RGBAf(0.85, 0.2,  0.3,  0.5),
        RGBAf(0.95, 0.4,  0.1,  0.6),
        RGBAf(1.0,  0.65, 0.0,  0.7),
        RGBAf(1.0,  0.85, 0.3,  0.8),
        RGBAf(1.0,  1.0,  0.8,  0.9),
        RGBAf(1.0,  1.0,  1.0,  1.0),
    ])
end

# ============================================================
# RENDER: Partikel Dinamis
# ============================================================

function render_orbital_dynamic(n::Int, l::Int, m::Int; N_particles::Int=50000)
    pool_size = N_particles * 3
    println("  Sampling pool $pool_size partikel ...")
    pool_xs, pool_ys, pool_zs, pool_probs = sample_particles(n, l, m, pool_size)

    xs = pool_xs[1:N_particles]
    ys = pool_ys[1:N_particles]
    zs = pool_zs[1:N_particles]
    probs = pool_probs[1:N_particles]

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

    # ===== FIGURE: LScene fullscreen + thin HUD bars =====
    set_theme!(theme_black())
    fig = Figure(size = (1280, 900))

    # Row 1: FPS (kiri) + Title (tengah) — tipis
    fps_obs = Observable("FPS: --")
    Label(fig[1, 1], fps_obs, fontsize = 13, color = :limegreen,
        halign = :left, tellwidth = false)
    Label(fig[1, 1], "⚛  Orbital Atom Hidrogen  |  ψ($n, $l, $m)",
        fontsize = 18, color = :white, halign = :center, tellwidth = false)

    # Row 2: 3D Scene — isi semua
    ax3d = LScene(fig[2, 1], show_axis = false)

    # Row 3: Info bar — tipis
    orbit_str = m != 0 ? (m > 0 ? "↺ CCW" : "↻ CW") : "—"
    info_str = "⚛ ψ($n,$l,$m)  |  E=$(round(energy_level(n),digits=2)) eV" *
               "  |  nodes: $(radial_nodes(n,l))r + $(l)θ" *
               "  |  ⟨r⟩=$(round(expected_r(n,l),digits=1)) a₀" *
               "  |  orbit: $orbit_str  |  N=$N_particles"
    Label(fig[3, 1], info_str, fontsize = 12, color = RGBAf(1,1,1,0.6),
        halign = :left, tellwidth = false)

    # Row heights: title=25px, info=20px, scene fills the rest
    rowsize!(fig.layout, 1, 25)
    rowsize!(fig.layout, 3, 20)

    draw_3d_grid!(ax3d, r_max_vis; n_divs=5)
    mesh!(ax3d, Sphere(Point3f(0), 0.15f0), color = :white)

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

    display(fig)

    # ===== ANIMASI =====
    println("  🔄 Animasi dimulai!")

    is_open = true
    on(events(fig).window_open) do open
        is_open = open
    end

    swap_count = max(round(Int, N_particles * 0.01), 10)
    pool_idx = N_particles
    frame_count = 0
    t_last_fps = time()

    while is_open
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

        frame_count += 1
        t_now = time()
        dt = t_now - t_last_fps
        if dt >= 0.5
            fps_obs[] = "FPS: $(round(frame_count / dt, digits=1))"
            frame_count = 0
            t_last_fps = t_now
        end

        yield()
    end

    return fig
end

# ============================================================
# RENDER STATIS
# ============================================================

function render_orbital(density, phase, axis, n, l, m; mode::Symbol=:volume)
    set_theme!(theme_black())
    fig = Figure(size = (1200, 800))
    ax_range = axis[1]..axis[end]
    ax3d = LScene(fig[1, 1])
    cmap = m == 0 ? :RdBu : :twilight
    max_dens = maximum(density)

    if mode == :volume
        dens_norm = (density ./ max_dens) .^ 0.4
        base_cs = ColorSchemes.colorschemes[cmap]
        nc = 256
        cmap_a = [RGBAf(base_cs[i/nc], (i/nc)^2) for i in 0:nc]
        volume!(ax3d, ax_range, ax_range, ax_range, dens_norm,
            algorithm=:absorption, absorption=50f0, colormap=cmap_a, colorrange=(0.01,1.0))
    elseif mode == :iso
        for (i, lev) in enumerate([0.05, 0.15, 0.40] .* max_dens)
            contour!(ax3d, ax_range, ax_range, ax_range, density,
                levels=[lev], alpha=0.3/i, colormap=cmap)
        end
    elseif mode == :scatter
        idx = findall(density .> max_dens * 0.01)
        sx=[axis[i[1]] for i in idx]; sy=[axis[i[2]] for i in idx]
        sz=[axis[i[3]] for i in idx]; sc=[phase[i] for i in idx]
        if length(sx)>100_000; s=randperm(length(sx))[1:100_000]; sx,sy,sz,sc=sx[s],sy[s],sz[s],sc[s] end
        scatter!(ax3d, sx, sy, sz, color=sc, colormap=cmap, markersize=3, alpha=0.2)
    end
    display(fig)
    return fig
end
