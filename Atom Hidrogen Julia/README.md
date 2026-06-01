# ⚛ Simulasi Orbital Atom Hidrogen

**Visualisasi 3D real-time orbital atom hidrogen** dengan partikel dinamis yang mengorbit inti atom, dibangun sepenuhnya dari persamaan fisika dasar tanpa library fisika eksternal.

> **Stack**: Julia + CUDA.jl (GPU) + GLMakie.jl (rendering)  
> **GPU Target**: NVIDIA GTX 1650 Ti (Compute Capability 7.5, 4GB VRAM)

---

## Daftar Isi

- [Latar Belakang Fisika](#latar-belakang-fisika)
- [Persamaan Schrödinger](#persamaan-schrödinger)
- [Solusi Analitik](#solusi-analitik)
- [Implementasi Matematika](#implementasi-matematika)
- [Arsitektur Kode](#arsitektur-kode)
- [Cara Menjalankan](#cara-menjalankan)
- [Mode Visualisasi](#mode-visualisasi)

---

## Latar Belakang Fisika

Atom hidrogen adalah sistem kuantum paling fundamental: **satu proton** dan **satu elektron** berinteraksi via gaya Coulomb. Meskipun sederhana, ia adalah satu-satunya atom yang memiliki **solusi analitik eksak** untuk persamaan Schrödinger — menjadikannya batu ujian utama mekanika kuantum.

Dalam mekanika kuantum, elektron **bukan** partikel yang mengorbit inti secara klasik. Sebaliknya, keadaan elektron dideskripsikan oleh **fungsi gelombang** $\psi(r, \theta, \varphi)$, yang kuadrat modulusnya $|\psi|^2$ memberikan **kerapatan probabilitas** menemukan elektron di suatu titik ruang.

---

## Persamaan Schrödinger

### Persamaan Schrödinger Tak-Bergantung Waktu

Untuk atom hidrogen (dalam satuan SI):

$$-\frac{\hbar^2}{2m_e}\nabla^2\psi + V(r)\,\psi = E\,\psi$$

di mana:
- $\hbar$ = konstanta Planck tereduksi ($1.055 \times 10^{-34}$ J·s)
- $m_e$ = massa elektron ($9.109 \times 10^{-31}$ kg)
- $\nabla^2$ = operator Laplacian
- $V(r) = -\dfrac{e^2}{4\pi\varepsilon_0 \, r}$ = potensial Coulomb
- $E$ = energi total (eigenvalue)
- $\psi$ = fungsi gelombang (eigenfunction)

### Laplacian dalam Koordinat Bola

Karena potensial $V(r)$ hanya bergantung pada jarak $r$, kita gunakan koordinat bola $(r, \theta, \varphi)$:

$$\nabla^2\psi = \frac{1}{r^2}\frac{\partial}{\partial r}\!\left(r^2\frac{\partial\psi}{\partial r}\right) + \frac{1}{r^2\sin\theta}\frac{\partial}{\partial\theta}\!\left(\sin\theta\frac{\partial\psi}{\partial\theta}\right) + \frac{1}{r^2\sin^2\!\theta}\frac{\partial^2\psi}{\partial\varphi^2}$$

### Separasi Variabel

Kunci solusi: fungsi gelombang dapat dipisah menjadi tiga bagian independen:

$$\psi(r, \theta, \varphi) = R(r) \cdot \Theta(\theta) \cdot \Phi(\varphi) = R_{nl}(r) \cdot Y_l^m(\theta, \varphi)$$

di mana:
- $R_{nl}(r)$ = fungsi radial (bergantung pada $n$ dan $l$)
- $Y_l^m(\theta, \varphi)$ = harmonik bola (bergantung pada $l$ dan $m$)

Substitusi ke persamaan Schrödinger menghasilkan **tiga persamaan diferensial terpisah**:

1. **Persamaan Radial** → menghasilkan $R_{nl}(r)$ dan energi $E_n$
2. **Persamaan Polar** → menghasilkan $P_l^m(\cos\theta)$
3. **Persamaan Azimuthal** → menghasilkan $e^{im\varphi}$

---

## Solusi Analitik

### Bilangan Kuantum

Tiga bilangan kuantum muncul secara natural dari syarat batas:

| Bilangan | Simbol | Rentang | Makna Fisika |
|----------|--------|---------|-------------|
| Utama | $n$ | $1, 2, 3, \ldots$ | Kulit energi, ukuran orbital |
| Azimuth | $l$ | $0, 1, \ldots, n-1$ | Bentuk orbital ($s, p, d, f$) |
| Magnetik | $m$ | $-l, \ldots, 0, \ldots, +l$ | Orientasi dalam medan magnet |

### Energi Orbital

$$E_n = -\frac{13.6 \text{ eV}}{n^2}$$

Energi **hanya bergantung pada** $n$ (degenerasi). Beberapa nilai:

| $n$ | Energi (eV) | Nama |
|---|-------------|------|
| 1 | $-13.600$ | Ground state |
| 2 | $-3.400$ | First excited |
| 3 | $-1.511$ | Second excited |
| 4 | $-0.850$ | Third excited |

### Fungsi Radial $R_{nl}(r)$

$$R_{nl}(r) = \sqrt{\left(\frac{2}{na_0}\right)^3 \frac{(n-l-1)!}{2n\,[(n+l)!]}} \;\; e^{-\rho/2}\;\rho^{\,l}\; L_{n-l-1}^{2l+1}(\rho)$$

di mana:
- $a_0 \approx 0.529$ Å = radius Bohr (satuan jarak alami)
- $\rho = \dfrac{2r}{na_0}$ = variabel tanpa dimensi
- $L_{n-l-1}^{2l+1}(\rho)$ = polinomial Laguerre tergeneralisasi

**Properti fisika:**
- **Simpul radial** = $n - l - 1$ (titik di mana $R = 0$)
- **Nilai harap posisi**: $\langle r \rangle = \dfrac{n^2 a_0}{2}\left[3 - \dfrac{l(l+1)}{n^2}\right]$
- **Distribusi radial**: $P(r) = r^2|R(r)|^2$ — probabilitas menemukan elektron di kulit $r$

### Harmonik Bola $Y_l^m(\theta, \varphi)$

$$Y_l^m(\theta, \varphi) = (-1)^m \sqrt{\frac{(2l+1)}{4\pi}\frac{(l-|m|)!}{(l+|m|)!}} \;\; P_l^{|m|}(\cos\theta) \;\; e^{im\varphi}$$

di mana:
- $P_l^m(\cos\theta)$ = polinomial Legendre terasosiasi
- $e^{im\varphi}$ = fase azimuthal (membuat orbital "berputar" untuk $m \neq 0$)
- $(-1)^m$ = fase Condon-Shortley (konvensi standar fisika)

**Makna fisika bentuk orbital:**

| $l$ | Nama | Bentuk | Simpul angular |
|---|------|--------|---------------|
| 0 | $s$ | Bola simetris | 0 |
| 1 | $p$ | Dumbbell/barbel | 1 |
| 2 | $d$ | Daun semanggi | 2 |
| 3 | $f$ | Bentuk kompleks | 3 |

### Kerapatan Probabilitas

Kerapatan probabilitas menemukan elektron di posisi $(r, \theta, \varphi)$:

$$|\psi_{nlm}(r,\theta,\varphi)|^2 = |R_{nl}(r)|^2 \cdot |Y_l^m(\theta,\varphi)|^2$$

Normalisasi memenuhi:

$$\int_0^\infty \int_0^\pi \int_0^{2\pi} |\psi|^2 \, r^2 \sin\theta \; dr\,d\theta\,d\varphi = 1$$

### Arus Probabilitas

Untuk $m \neq 0$, ada **arus probabilitas azimuthal** — elektron "mengalir" melingkari sumbu $z$:

$$\mathbf{J}_\varphi = \frac{m\hbar}{m_e \, r \sin\theta}\;|\psi|^2\;\hat{\varphi}$$

Ini berarti orbital dengan $m > 0$ memiliki arus **berlawanan arah jarum jam** (CCW), dan $m < 0$ memiliki arus **searah jarum jam** (CW). Simulasi ini memvisualisasikan arus ini sebagai **partikel yang mengorbit inti atom** dengan kecepatan angular:

$$\omega_\varphi \propto \frac{m}{r^2\sin^2\!\theta}$$

---

## Implementasi Matematika

Semua fungsi matematika diimplementasi **dari relasi rekurensi** (tanpa library), agar **GPU-compatible** (no allocation, pure scalar math).

### Polinomial Laguerre Tergeneralisasi

Rekurensi 3-suku:

$$L_0^{(\alpha)}(x) = 1$$

$$L_1^{(\alpha)}(x) = 1 + \alpha - x$$

$$L_{k+1}^{(\alpha)}(x) = \frac{(2k + 1 + \alpha - x)\,L_k^{(\alpha)} - (k + \alpha)\,L_{k-1}^{(\alpha)}}{k + 1}$$

**File**: `src/math_functions.jl` → `assoc_laguerre(n, α, x)`

### Polinomial Legendre Terasosiasi

Rekurensi 3-tahap:

**Tahap 1** — Seed diagonal:

$$P_m^m(x) = (-1)^m\,(2m-1)!!\,(1-x^2)^{m/2}$$

**Tahap 2** — Satu langkah naik:

$$P_{m+1}^m(x) = x\,(2m+1)\,P_m^m(x)$$

**Tahap 3** — Rekurensi naik $l$:

$$P_l^m(x) = \frac{(2l-1)\,x\,P_{l-1}^m - (l+m-1)\,P_{l-2}^m}{l-m}$$

**Trik stabilitas numerik**: $\sqrt{(1-x)(1+x)}$ digunakan alih-alih $\sqrt{1-x^2}$ untuk menghindari *catastrophic cancellation* saat $x \approx 1$.

**File**: `src/math_functions.jl` → `assoc_legendre(l, m, x)`

### Harmonik Bola

Output berupa **(real, imaginary)** terpisah agar GPU-compatible:

$$Y_{\text{re}} = N \cdot P_l^{|m|}(\cos\theta) \cdot \cos(|m|\varphi)$$

$$Y_{\text{im}} = N \cdot P_l^{|m|}(\cos\theta) \cdot \sin(|m|\varphi)$$

Normalisasi $N$ dihitung iteratif:

$$\frac{(l-|m|)!}{(l+|m|)!} = \frac{1}{(l-|m|+1)(l-|m|+2)\cdots(l+|m|)}$$

untuk menghindari overflow faktorial.

**File**: `src/math_functions.jl` → `spherical_harmonic(l, m, θ, φ) → (re, im)`

---

## Arsitektur Kode

```
Atom Hidrogen Julia/
├── main.jl                    # Entry point — CLI parser + orchestrator
├── README.md                  # Dokumentasi ini
└── src/
    ├── math_functions.jl      # Laguerre, Legendre, Y_lm (from scratch)
    ├── wavefunction.jl        # R_{nl}, ψ_{nlm}, |ψ|², energi, nodes
    ├── gpu_kernels.jl         # CUDA kernel: grid 3D 200³ di GPU
    └── visualization.jl       # GLMakie: partikel dinamis + volume + iso
```

### Alur Data

```
                    ┌─────────────┐
                    │  main.jl    │
                    │  (CLI args) │
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        ┌──────────┐ ┌──────────┐ ┌──────────────┐
        │ particles│ │  volume  │ │  iso/scatter  │
        │   mode   │ │   mode   │ │     mode      │
        └────┬─────┘ └────┬─────┘ └──────┬───────┘
             │            │              │
             ▼            ▼              ▼
      ┌────────────┐ ┌─────────────────────────┐
      │ rejection  │ │   GPU kernel (CUDA)     │
      │ sampling   │ │   200³ = 8M voxels      │
      │ dari |ψ|²  │ │   density + phase grid  │
      └────┬───────┘ └──────────┬──────────────┘
           │                    │
           ▼                    ▼
      ┌─────────────────────────────────┐
      │         GLMakie Render          │
      │  scatter / volume / contour     │
      │  + 3D grid + HUD + animasi     │
      └─────────────────────────────────┘
```

### Dependensi antar file

```
math_functions.jl          ← tanpa dependensi (standalone)
       ↑
wavefunction.jl            ← include("math_functions.jl")
       ↑
gpu_kernels.jl             ← include("wavefunction.jl") + using CUDA
       ↑
visualization.jl           ← using GLMakie, ColorSchemes (standalone)
       ↑
main.jl                    ← include("gpu_kernels.jl") + include("visualization.jl")
```

---

## Cara Menjalankan

### Prasyarat

- **Julia** ≥ 1.10
- **NVIDIA GPU** dengan CUDA support (opsional — ada fallback CPU)
- Paket Julia: `CUDA.jl`, `GLMakie.jl`, `ColorSchemes.jl`

### Instalasi Paket

```julia
using Pkg
Pkg.add(["CUDA", "GLMakie", "ColorSchemes"])
```

### Menjalankan Simulasi

**Mode CLI** (langsung render):

```bash
julia main.jl 4 3 1 particles    # orbital 4f, partikel dinamis
julia main.jl 2 1 0 volume       # orbital 2p, volume rendering
julia main.jl 3 2 1 iso          # orbital 3d, isosurface
```

**Format**: `julia main.jl [n] [l] [m] [mode]`

| Argumen | Deskripsi | Contoh |
|---------|-----------|--------|
| `n` | Bilangan kuantum utama ($\geq 1$) | `4` |
| `l` | Bilangan kuantum azimuth ($0 \leq l < n$) | `3` |
| `m` | Bilangan kuantum magnetik ($-l \leq m \leq l$) | `1` |
| `mode` | Mode visualisasi | `particles` |

**Mode Interaktif** (tanpa argumen):

```bash
julia main.jl
```

---

## Mode Visualisasi

### 1. `particles` — Partikel Dinamis (Default)

50.000 partikel di-sampling dari distribusi $|\psi|^2$ menggunakan **rejection sampling Monte Carlo**. Untuk orbital dengan $m \neq 0$, partikel **mengorbit inti atom** sesuai arus probabilitas $\mathbf{J}_\varphi$.

**Fitur:**
- Partikel mengorbit sumbu-$z$ dengan kecepatan $\omega \propto m/(r^2\sin^2\!\theta)$
- Partikel dekat inti berputar lebih cepat
- $m > 0$ → orbit CCW, $m < 0$ → orbit CW, $m = 0$ → stasioner
- 1% partikel di-swap dari pool setiap frame (quantum jump)
- Custom colormap: Hitam → Ungu → Magenta → Oranye → Kuning → Putih
- FPS counter real-time
- 3D wireframe grid

### 2. `volume` — Volume Rendering

Grid 3D ($200^3 = 8 \times 10^6$ voxel) dihitung di GPU via CUDA kernel. Setiap voxel menyimpan $|\psi|^2$ dan fase. Dirender sebagai awan bercahaya semi-transparan.

### 3. `iso` — Isosurface

Menampilkan 3 level permukaan konstan $|\psi|^2$ (5%, 15%, 40% dari max). Mirip gambar orbital di buku teks fisika.

### 4. `scatter` — Scatter Plot Statis

Titik-titik 3D di posisi voxel dengan density $> $ threshold. Warna berdasarkan fase $\psi$.

---

## Orbital yang Menarik untuk Dicoba

| Perintah | Orbital | Bentuk |
|----------|---------|--------|
| `julia main.jl 1 0 0 particles` | $1s$ | Bola simetris |
| `julia main.jl 2 1 0 particles` | $2p_0$ | Dumbbell vertikal |
| `julia main.jl 2 1 1 particles` | $2p_1$ | Donut mengorbit |
| `julia main.jl 3 2 0 particles` | $3d_0$ | Cloverleaf + ring |
| `julia main.jl 3 2 1 particles` | $3d_1$ | Orbit kompleks |
| `julia main.jl 4 3 1 particles` | $4f_1$ | Multi-lobus mengorbit |
| `julia main.jl 4 3 3 particles` | $4f_3$ | Hexagonal orbit |

---

## Verifikasi

Semua fungsi telah diverifikasi:

| Test | Metode | Hasil |
|------|--------|-------|
| Laguerre $L_n^\alpha(x)$ | Bandingkan dengan nilai analitik | ✅ Pass |
| Legendre $P_l^m(x)$ | Bandingkan dengan tabel referensi | ✅ Pass |
| Harmonik bola $Y_l^m$ | Simetri $m$ negatif, nilai khusus | ✅ Pass |
| Normalisasi $\int|\psi|^2dV$ | Integrasi numerik 3D | ✅ $\approx 1.000$ |
| Energi $E_n$ | Rumus analitik | ✅ $E_1=-13.6$, $E_2=-3.4$ eV |
| Nodes & $\langle r\rangle$ | Rumus analitik | ✅ Cocok |

---

## Kontrol Interaktif

Saat window GLMakie terbuka:

| Input | Aksi |
|-------|------|
| **Klik kiri + drag** | Rotasi 3D |
| **Scroll** | Zoom in/out |
| **Klik kanan + drag** | Pan |
| **Tutup window** | Hentikan animasi |

---

## Referensi

1. Griffiths, D.J. *Introduction to Quantum Mechanics*, 3rd Ed. (2018)
2. Shankar, R. *Principles of Quantum Mechanics*, 2nd Ed. (1994)
3. NIST Atomic Spectra Database — https://physics.nist.gov/asd
4. kavan010/Atoms (C++ real-time orbital visualizer) — https://github.com/kavan010/Atoms
5. Julia CUDA.jl Documentation — https://cuda.juliagpu.org
6. Makie.jl Documentation — https://docs.makie.org

---