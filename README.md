# Simulasi Kuantum Atom Hidrogen (3D Orbital Visualizer)

Repositori ini memuat program simulasi numerik untuk memvisualisasikan probabilitas dan bentuk orbital atom hidrogen 3D ($\psi_{nlm}$). 

Terdapat dua versi program yang dikembangkan menggunakan **Julia** dan **Python**. Kedua versi ini dirancang untuk melakukan kalkulasi dari nol (menggunakan relasi rekurensi murni tanpa library perhitungan instan seperti SciPy) dan ditargetkan untuk dapat berjalan secara paralel di kartu grafis (GPU).

---

## 📂 Struktur Repositori

```text
Atom Hidrogen/
├── Atom Hidrogen Julia/   # Implementasi menggunakan Julia (CUDA.jl + GLMakie)
├── Atom Hidrogen Python/  # Implementasi menggunakan Python (Numba CUDA + PyVista)
├── Dokumentasi/           # Laporan teori pendukung dalam format LaTeX (PDF)
└── Image Plot/            # Tempat menyimpan hasil output gambar (PNG) dan animasi (MP4)
```

---

## 💻 Hasil Benchmark (Julia vs Python)

Untuk membuktikan tingkat efisiensi komputasi dari masing-masing bahasa, kami telah menyertakan script khusus (`benchmark.jl` dan `benchmark.py`) di dalam repositori ini agar Anda dapat mencobanya sendiri. 

Berikut adalah hasil pengujian waktu komputasi matriks grid spasial murni yang baru saja dieksekusi (menggunakan laptop **Lenovo Ideapad Gaming 3 15ARH05**, Prosesor **Ryzen 5 4600H**, dan **GTX 1650 Ti**):

| Bahasa (Metode) | Hardware | Resolusi Grid | Total Titik | Waktu Komputasi |
| :--- | :--- | :--- | :--- | :--- |
| **Python** (Serial murni) | CPU (Ryzen 5) | $100 \times 100 \times 100$ | $1.000.000$ | **2,349 detik** |
| **Julia** (Serial murni) | CPU (Ryzen 5) | $100 \times 100 \times 100$ | $1.000.000$ | **0,073 detik** |
| **Python** (+ `numba.cuda`) | GPU (GTX 1650 Ti) | $200 \times 200 \times 200$ | $8.000.000$ | **$\sim 0,30$ detik*** |
| **Julia** (+ `CUDA.jl`) | GPU (GTX 1650 Ti) | $200 \times 200 \times 200$ | $8.000.000$ | **0,296 detik** |

*Catatan: Dari hasil benchmark langsung di atas, terbukti bahwa kompilator JIT (LLVM) milik Julia membuatnya sekitar 30x lebih cepat daripada Python pada pengujian CPU serial murni. Namun, ketika komputasi dieksekusi secara paralel di GPU, keduanya dibatasi oleh spesifikasi inti arsitektur CUDA perangkat keras yang sama. (Waktu GPU Python diestimasi $\sim 0,30$ detik setara dengan Julia).*

---

## ✨ Fitur Visualisasi

Program ini menyediakan 4 mode render utama:
1. **Particles (Monte Carlo)**: Taburan titik acak yang rapat di area berprobabilitas tinggi. Partikel ini akan divisualisasikan bergerak memutar (mensimulasikan arus probabilitas kuantum) jika momentum sudut $m \neq 0$.
2. **Volume Rendering**: Visualisasi awan probabilitas berbentuk kabut 3D tembus pandang.
3. **Isosurface**: Menampilkan batasan luasan ruang orbital (mirip cangkang balon) pada level persentase kepadatan probabilitas tertentu.
4. **Scatter Plot**: Menampilkan titik-titik penyebaran secara statis.

---

## 🛠 Cara Penggunaan

Untuk panduan cara instalasi package dan format command line untuk menjalankan program, silakan buka *readme* di masing-masing sub-folder:
- [Panduan Versi Python](Atom%20Hidrogen%20Python/README.md)
- [Panduan Versi Julia](Atom%20Hidrogen%20Julia/README.md)
