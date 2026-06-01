# Simulasi Atom Hidrogen (Python + CUDA)

Bagian ini berisi implementasi dari proyek simulasi atom hidrogen menggunakan bahasa **Python**. Fokus utama kode ini adalah menghitung parameter persamaan gelombang kuantum murni dari awal dan merendernya secara 3D menggunakan pustaka grafis `PyVista`.

## ✨ Fitur Utama

- **Kalkulasi Matematis Mandiri**: Fungsi khusus fisika seperti Polinomial Laguerre dan Legendre dihitung secara manual menggunakan perulangan relasi rekurensi (tanpa memanggil pustaka instan seperti `SciPy`). Tujuannya agar seluruh perhitungan matematika ini sah dan kompatibel untuk di-*compile* secara paralel ke GPU.
- **Akselerasi GPU**: Menggunakan dekorator `@cuda.jit` dari library `Numba` untuk menjalankan komputasi paralel di GPU NVIDIA. Hal ini mengizinkan program menghindari masalah lambatnya proses serial (batas *Global Interpreter Lock* / GIL) bawaan interpreter Python.
- **Visualisasi PyVista**: Mampu menampilkan model bentuk orbital elektron dalam berbagai metode (*Particles*, *Volume Rendering*, *Isosurface*, dan *Scatter Plot*).

## ⚙️ Persyaratan Sistem

- Python versi 3.10 ke atas
- Hardware pendukung: GPU NVIDIA (apabila ingin menggunakan akselerasi CUDA)
- Pustaka tambahan Python yang perlu dipasang:
  ```bash
  pip install numpy numba pyvista
  ```

## 🚀 Cara Menjalankan Program

Program dapat dieksekusi melalui antarmuka baris perintah (Terminal/CMD) menggunakan file `main.py` dengan tambahan parameter berupa bilangan kuantum utama ($n$), azimut ($l$), magnetik ($m$), dan jenis *mode* render.

**Format Perintah:**
```bash
python main.py <n> <l> <m> <mode>
```

**Beberapa Contoh Eksekusi:**
```bash
# Menampilkan animasi titik partikel dinamis pada orbital 4f (m=1)
python main.py 4 3 1 particles

# Menampilkan kabut 3D probabilitas pada orbital 3d (m=0)
python main.py 3 2 0 volume

# Menampilkan batas permukaan / cangkang padat orbital 2p (m=0)
python main.py 2 1 0 iso
```

### 📸 Fitur Simpan Otomatis (Off-screen)
Jika Anda hanya ingin menyimpan hasil berupa file *image* atau *video* tanpa membuka jendela tampilan grafis 3D (GUI), gunakan skrip berikut:
```bash
# Output akan tersimpan di folder 'Image Plot/'
python render_png.py 4 3 1 particles
python render_mp4.py 4 3 1 particles
```

### ⏱ Pengukuran Benchmark Performa Sendiri
Kami telah menyediakan file `benchmark.py` untuk mengukur kecepatan mentah komputasi grid CPU dan GPU secara independen di komputer Anda. Silakan jalankan:
```bash
python benchmark.py
```
*(Contoh referensi: pada CPU AMD Ryzen 5 4600H, waktu yang dibutuhkan untuk menyelesaikan grid $100^3$ voksel adalah sekitar 2,3 detik).*
