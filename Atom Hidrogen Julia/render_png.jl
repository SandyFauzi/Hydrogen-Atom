# render_png.jl
# Penggunaan: julia render_png.jl [n] [l] [m] [mode]
# Mode: particles, volume, iso

using GLMakie
using CUDA

include("src/gpu_kernels.jl")
include("src/visualization.jl")

function render_to_png(n::Int, l::Int, m::Int, mode::Symbol; resolution=(1920, 1080))
    # Output path
    # @__DIR__ is s:\Code\Atom Hidrogen\Atom Hidrogen Julia
    base_dir = dirname(@__DIR__)
    output_dir = joinpath(base_dir, "Image Plot")
    mkpath(output_dir)
    
    filename = "julia_$(n)$(l)$(m)_$(mode).png"
    filepath = joinpath(output_dir, filename)

    println("\n" * "="^55)
    println(" ⚛  RENDER PNG (JULIA) — Orbital ψ($n, $l, $m) | Mode: $mode")
    println("="^55)
    println("→ Resolusi: $(resolution[1])x$(resolution[2])")
    println("→ Output: $filepath")

    set_theme!(theme_black())
    fig = Figure(size = resolution)
    Label(fig[1, 1], "⚛ Julia ψ($n, $l, $m) | Mode: $(uppercase(String(mode)))", fontsize = 24, color = :white, tellwidth = false)
    ax3d = LScene(fig[2, 1], show_axis = false)

    if mode == :particles
        N_particles = 100000
        println("\n  Sampling $N_particles partikel ...")
        pool_xs, pool_ys, pool_zs, pool_probs = sample_particles(n, l, m, N_particles * 2)
        meshscatter!(ax3d, pool_xs[1:N_particles], pool_ys[1:N_particles], pool_zs[1:N_particles],
                     markersize = 0.15,
                     color = pool_probs[1:N_particles],
                     colormap = orbital_colormap(),
                     colorrange = (0.0, 0.5),
                     shading = NoShading)
    else
        println("\n  Computing GPU grid ...")
        density, phase, axis = compute_orbital_gpu(n, l, m)
        if mode == :volume
            volume!(ax3d, axis, axis, axis, density,
                    algorithm = :mip,
                    colormap = orbital_colormap(),
                    colorrange = (0.0, maximum(density)))
        elseif mode == :iso
            contour!(ax3d, axis, axis, axis, density,
                     levels = [0.05, 0.15, 0.4] .* maximum(density),
                     colormap = orbital_colormap(),
                     alpha = 0.5,
                     transparency = true)
        end
    end

    # Set camera
    r_max = Float64(n^2) * 5.0
    cam = cameracontrols(ax3d.scene)
    cam.lookat[] = [0, 0, 0]
    cam.eyeposition[] = [r_max, r_max, r_max*0.5]
    cam.upvector[] = [0, 0, 1]
    update_cam!(ax3d.scene)

    save(filepath, fig)
    println("✔ Selesai! Tersimpan di $filepath\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 4
        println("Penggunaan: julia render_png.jl [n] [l] [m] [mode]")
        println("Mode      : particles, volume, iso")
        println("Contoh    : julia render_png.jl 3 2 1 particles")
        exit(1)
    end
    
    n = parse(Int, ARGS[1])
    l = parse(Int, ARGS[2])
    m = parse(Int, ARGS[3])
    mode = Symbol(ARGS[4])
    
    render_to_png(n, l, m, mode)
end
