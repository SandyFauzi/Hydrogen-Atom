# main.jl
# Entry point simulasi orbital atom hidrogen
# Penggunaan: julia main.jl [n] [l] [m] [mode]
# Contoh:     julia main.jl 4 3 1 particles

include("src/gpu_kernels.jl")
include("src/visualization.jl")

function main()
    println("\n" * "="^55)
    println(" ⚛  SIMULASI ORBITAL ATOM HIDROGEN — Julia + GPU  ⚛")
    println("="^55)

    # === PARSE ARGUMEN CLI ===
    if length(ARGS) >= 3
        n = parse(Int, ARGS[1])
        l = parse(Int, ARGS[2])
        m = parse(Int, ARGS[3])
        mode = length(ARGS) >= 4 ? Symbol(ARGS[4]) : :particles
    else
        # Mode interaktif
        print("Bilangan kuantum n [>0]     : "); n = parse(Int, readline())
        print("Bilangan kuantum l [0..$(n-1)]  : "); l = parse(Int, readline())
        print("Bilangan kuantum m [-$l..$l] : "); m = parse(Int, readline())
        print("Mode (particles/volume/iso/scatter) : "); mode = Symbol(readline())
    end

    # Validasi
    @assert n >= 1          "n harus >= 1"
    @assert 0 <= l < n      "l harus 0 <= l < n"
    @assert -l <= m <= l    "m harus -l <= m <= l"
    @assert mode in (:particles, :volume, :iso, :scatter) "Mode: particles, volume, iso, atau scatter"

    println("\n→ Orbital ψ($n, $l, $m) | Mode: $mode")
    println("→ Energi: $(round(energy_level(n), digits=4)) eV")
    println("→ Simpul radial: $(radial_nodes(n, l))")

    if mode == :particles
        # === MODE PARTIKEL DINAMIS (tanpa GPU grid) ===
        println("\n🔵 Mode partikel dinamis — sampling langsung dari |ψ|²")
        render_orbital_dynamic(n, l, m; N_particles=50000)

    else
        # === MODE STATIS (volume/iso/scatter via GPU grid) ===
        use_gpu = CUDA_OK && CUDA.functional()
        
        if use_gpu
            println("\n🟢 GPU terdeteksi: $(CUDA.name(CUDA.device()))")
            println("→ Menghitung grid 200³ di GPU...")
            @time density, phase, axis = compute_orbital_gpu(n, l, m)
        else
            println("\n🟡 GPU tidak tersedia — fallback ke CPU")
            println("→ Menghitung grid 100³ di CPU...")
            @time density, phase, axis = compute_orbital_cpu(n, l, m; N=100)
        end

        println("→ Densitas max: $(maximum(density))")

        println("\n🎨 Merender orbital...")
        fig = render_orbital(density, phase, axis, n, l, m; mode=mode)

        println("\n[SELESAI] Gunakan mouse untuk memutar orbital 3D.")
        println("Tekan ENTER untuk keluar...")
        readline()
    end
end

main()
