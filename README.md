# Evaluasi Empiris Titik Break-Even CPU Multi-Core dan GPU pada Fast Fourier Transform dan Korelasi Sinyal Frekuensi Radio

## 1. Deskripsi Proyek

Proyek ini mengevaluasi performa komputasi sekuensial, CPU multi-core, dan GPU dalam pemrosesan sinyal frekuensi radio (RF) menggunakan dua operasi utama, yaitu Fast Fourier Transform (FFT) dan korelasi sinyal.

Eksperimen dilakukan untuk mengetahui pengaruh ukuran data dan tingkat paralelisme terhadap waktu eksekusi, serta menentukan titik ketika GPU mulai memberikan performa lebih baik dibandingkan CPU multi-core.

Ukuran data yang digunakan adalah:

- N = 10.000 sampel
- N = 100.000 sampel
- N = 1.000.000 sampel
- N = 10.000.000 sampel

## 2. Metode dan Implementasi

Proyek membandingkan tiga pendekatan komputasi:

### 2.1 Komputasi Sekuensial

Implementasi baseline menggunakan:

- FFT: `numpy.fft.fft`
- Korelasi: perulangan sekuensial menggunakan Python.

Implementasi sekuensial digunakan sebagai baseline untuk membandingkan performa implementasi paralel.

### 2.2 Komputasi CPU Parallel

Implementasi CPU parallel menggunakan:

- FFT: `scipy.fft.fft()` dengan parameter `workers=p`.
- Korelasi: Numba `@njit(parallel=True)` dengan `prange`.

Pengujian strong scaling dilakukan menggunakan konfigurasi:

`p = 1, 2, 4, 8`

Jumlah thread aktual pada implementasi korelasi Numba juga diperiksa untuk memastikan kesesuaian antara jumlah thread yang diminta dan yang digunakan.

### 2.3 Komputasi GPU

Implementasi GPU menggunakan CuPy pada Google Colab dengan GPU NVIDIA T4.

Operasi yang diuji:

- FFT menggunakan `cupy.fft`.
- Korelasi menggunakan kernel GPU.

Waktu transfer Host-to-Device (H2D), waktu eksekusi kernel, dan transfer Device-to-Host (D2H) dicatat secara terpisah.

Total waktu GPU dihitung dengan memperhitungkan ketiga komponen tersebut.

## 3. Dataset dan Parameter Pengujian

Dataset utama berupa sinyal I/Q sintetis dengan format `complex64`.

File dataset utama:

`verified/topik_a/iq_stream_10M_complex64.npy`

Dataset menggunakan sinyal QPSK sintetis dengan konfigurasi 8 samples per symbol dan SNR 10 dB. Dataset dibangkitkan menggunakan seed 2026.

Parameter eksperimen:

| Parameter | Nilai |
|---|---|
| Ukuran data | 10⁴, 10⁵, 10⁶, 10⁷ |
| Tipe data | complex64 |
| Panjang template korelasi | 128 |
| Mode korelasi | valid |
| Konjugasi template | conj(t[j]) |
| Template | stream[:128] |
| Konfigurasi thread CPU | 1, 2, 4, 8 |
| Pengulangan pengukuran | 5 kali |
| Ambang relative L2 error | < 10⁻⁴ |

Definisi korelasi yang digunakan:

\[
R[k]=\sum_{j=0}^{127}x[k+j]\cdot\operatorname{conj}(t[j])
\]

Semua implementasi harus menggunakan definisi operasi, tipe data, dan parameter yang konsisten agar hasil perbandingan valid.

## 4. Struktur Repository

```text
repo_kelompok/
│
├── bench/
│   └── run.py
│
├── src/
│   ├── sequential.py
│   ├── cpu_parallel.py
│   ├── gpu_cupy.py
│   └── inspect_dataset.py
│
├── tests/
│   └── test_correctness.py
│
├── verified/
│   ├── .gitignore
│   └── topik_a/
│       └── dataset_manifest.json
│
├── results/
│   ├── raw/
│   │   ├── cpu_results.csv
│   │   └── gpu_results.csv
│   ├── plots/
│   ├── scaling_metrics.csv
│   └── summary_stats.csv
│
├── requirements.txt
├── requirements-gpu.txt
├── .gitignore
└── README.md
```

Catatan:

- Struktur `results/raw/` dan `results/plots/` digunakan untuk menyimpan hasil eksperimen dan visualisasi.
- File dataset aktual tidak disimpan dalam repository karena ukurannya besar.
- File `dataset_manifest.json` digunakan sebagai dokumentasi dataset.
- Dataset harus tersedia secara lokal sesuai struktur direktori yang ditentukan sebelum benchmark dijalankan.

## 5. Lingkungan Eksperimen

### 5.1 Lingkungan CPU

Pengujian CPU dilakukan pada laptop ASUS Vivobook K3605VC.

| Komponen | Spesifikasi |
|---|---|
| Model | ASUS Vivobook K3605VC |
| Processor | Intel Core i5-13420H |
| Arsitektur CPU | Raptor Lake-H |
| Physical cores | 8 (4 P-Core + 4 E-Core) |
| Logical processors | 12 |
| RAM | 16 GB DDR4 |
| Sistem operasi host | Windows 11 Home Single Language 64-bit |
| Lingkungan eksekusi | Ubuntu 26.04.1 LTS melalui WSL2 |
| Python | CPython 3.14.4 |
| GIL | Aktif (standard GIL build) |
| Power plan | Balanced |
| Status charger | Terhubung dan charging |

Mode daya yang digunakan adalah Balanced, bukan High Performance.

Pemantauan suhu tambahan menggunakan HWiNFO dilakukan setelah benchmark selesai. Suhu maksimum yang terpantau mencapai 78 °C dan tidak ditemukan indikator thermal throttling aktif selama periode pemantauan tersebut. Karena pemantauan tidak dilakukan bersamaan dengan benchmark, kondisi thermal throttling selama eksperimen tidak dapat dipastikan.

### 5.2 Versi Library CPU

Versi library yang digunakan sesuai environment Python CPU:

| Library | Versi |
|---|---|
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| Numba | 0.68.1 |
| llvmlite | 0.50.0 |
| Pandas | 3.1.2 |
| Matplotlib | 3.11.2 |
| ContourPy | 1.4.0 |
| Cycler | 0.12.1 |
| FontTools | 4.69.1 |
| Kiwisolver | 1.5.1 |
| Packaging | 26.4 |
| Pillow | 13.0.0 |
| PyParsing | 3.3.4 |
| Python-dateutil | 4.0.0 |
| tzdata | 2026.6 |

### 5.3 Lingkungan GPU

Pengujian GPU dilakukan menggunakan Google Colab dengan akselerator NVIDIA T4.

Dependensi GPU dipisahkan dalam `requirements-gpu.txt` agar instalasi CuPy tidak mengganggu environment CPU lokal.

Isi dependensi GPU:

- `cupy-cuda13x==14.0.1`
- `numpy==2.4.6`
- `scipy==1.16.3`
- `pandas==2.2.3`

## 6. Instalasi dan Persiapan

### 6.1 Clone Repository

```bash
git clone https://github.com/primaazahra/Project-Pemrograman-Paralel-Kelompok-3.git
cd Project-Pemrograman-Paralel-Kelompok-3
```

### 6.2 Membuat Virtual Environment CPU

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 6.3 Instalasi Dependensi CPU

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6.4 Persiapan Dataset

Pastikan dataset telah tersedia pada:

```text
verified/topik_a/iq_stream_10M_complex64.npy
```

File dataset tidak otomatis tersedia melalui clone repository karena file data dikecualikan dari Git.

Dataset harus disiapkan secara terpisah sebelum menjalankan benchmark CPU maupun GPU.

## 7. Menjalankan Eksperimen

Benchmark dijalankan melalui `bench/run.py` dengan tiga mode utama.

### 7.1 Benchmark CPU

Jalankan pada laptop lokal atau WSL2:

```bash
python bench/run.py --mode cpu
```

Hasil benchmark disimpan dalam:

```text
results/raw/cpu_results.csv
```

Benchmark CPU mencakup pengujian FFT dan korelasi menggunakan implementasi sekuensial dan paralel.

**Catatan:** Program tidak akan menimpa file CPU hasil benchmark yang sudah ada dan tidak kosong. Pastikan file output belum tersedia atau telah diamankan sebelum menjalankan ulang benchmark.

### 7.2 Benchmark GPU

Pengujian GPU dilakukan pada Google Colab dengan akselerator NVIDIA T4.

Langkah persiapan:

1. Buka Google Colab.
2. Pilih runtime dengan akselerator GPU T4.
3. Clone repository kelompok.
4. Instal dependensi GPU.
5. Pastikan dataset tersedia pada direktori yang ditentukan.
6. Jalankan benchmark GPU.

Pemeriksaan GPU dapat dilakukan menggunakan:

```python
!nvidia-smi
```

Clone repository dan instal dependensi:

```bash
!git clone https://github.com/primaazahra/Project-Pemrograman-Paralel-Kelompok-3.git
%cd Project-Pemrograman-Paralel-Kelompok-3
!pip install -r requirements-gpu.txt
```

Setelah dataset tersedia di `verified/topik_a/iq_stream_10M_complex64.npy`, jalankan:

```bash
!python bench/run.py --mode gpu
```

Hasil benchmark disimpan dalam:

```text
results/raw/gpu_results.csv
```

**Catatan:** Pastikan runtime Colab menggunakan GPU dan dataset sudah tersedia sebelum benchmark dijalankan. File hasil GPU perlu disimpan atau diunduh sebelum runtime Colab berakhir.

### 7.3 Analisis Hasil

Analisis dilakukan setelah file CSV hasil CPU dan GPU tersedia.

Pastikan kedua file berada dalam direktori:

```text
results/raw/
├── cpu_results.csv
└── gpu_results.csv
```

Jika pengujian dilakukan pada perangkat atau lingkungan berbeda, pindahkan hasil CSV dari masing-masing lingkungan ke direktori tersebut sebelum analisis.

Jalankan:

```bash
python bench/run.py --mode analyze
```

Program akan menghasilkan:

- `results/summary_stats.csv`
- `results/scaling_metrics.csv`
- Grafik perbandingan waktu eksekusi pada `results/plots/`
- Grafik strong scaling pada `results/plots/`

Mode analisis hanya membaca file CPU dan GPU yang tersedia di `results/raw/`. Jika salah satu file belum tersedia, perbandingan gabungan CPU dan GPU belum dapat dilakukan secara lengkap.

## 8. Format Data CSV

Data mentah CPU dan GPU menggunakan struktur kolom yang sama:

| Kolom | Keterangan |
|---|---|
| operasi | Jenis operasi FFT atau korelasi |
| implementasi | Metode komputasi yang digunakan |
| N | Ukuran input |
| p | Jumlah thread CPU atau kosong untuk GPU |
| run_id | Identitas pengukuran |
| fase | Cold start, warm-up, atau ukur |
| t_total_s | Total waktu eksekusi |
| t_h2d_s | Waktu transfer Host-to-Device |
| t_kernel_s | Waktu eksekusi kernel GPU |
| t_d2h_s | Waktu transfer Device-to-Host |
| t_cold_start_s | Waktu inisialisasi atau kompilasi awal |
| mesin | Identitas mesin pengujian |

Nilai waktu menggunakan satuan detik.

Fase pengukuran yang digunakan:

- `cold_start_init`: inisialisasi awal.
- `cold_start_plan`: pembuatan plan awal GPU.
- `cold_start_jit`: kompilasi awal Numba.
- `warmup`: pemanasan implementasi sebelum pengukuran.
- `ukur`: pengukuran utama.

Fase warm-up dan cold start dipisahkan dari fase ukur agar waktu kompilasi dan inisialisasi tidak tercampur dengan pengukuran utama.

Pada implementasi CPU, kolom H2D, kernel, dan D2H tidak digunakan. Pada implementasi GPU, total waktu mencakup H2D, kernel, dan D2H.

## 9. Metrik Evaluasi

Metrik yang digunakan dalam analisis meliputi:

### 9.1 Execution Time

Waktu yang dibutuhkan untuk menyelesaikan operasi komputasi.

### 9.2 Speedup

Speedup digunakan untuk mengetahui peningkatan performa implementasi paralel dibandingkan baseline.

\[
S(p)=\frac{T_1}{T_p}
\]

### 9.3 Efficiency

Efficiency menunjukkan tingkat pemanfaatan sumber daya paralel.

\[
E(p)=\frac{S(p)}{p}
\]

### 9.4 Karp-Flatt Metric

Metrik Karp-Flatt digunakan untuk memperkirakan bagian serial dan overhead paralel berdasarkan hasil speedup.

\[
e=\frac{1/S(p)-1/p}{1-1/p}
\]

Analisis membedakan:

- **Absolute speedup:** perbandingan implementasi paralel terhadap implementasi sekuensial.
- **Relative speedup:** perbandingan implementasi paralel pada jumlah thread tertentu terhadap implementasi paralel dengan p = 1.

Pembedaan ini dilakukan agar pengaruh optimasi implementasi dan pengaruh penambahan thread dapat dianalisis secara terpisah.

### 9.5 Break-Even Point

Break-even dianalisis dengan membandingkan waktu eksekusi CPU dan GPU pada ukuran data yang sama.

Perhitungan waktu GPU memperhitungkan total waktu transfer data H2D, eksekusi kernel, dan transfer D2H.

Ukuran data ketika waktu GPU mulai lebih rendah dibandingkan CPU digunakan untuk mengidentifikasi rentang break-even berdasarkan titik pengujian yang tersedia.

## 10. Pengujian Correctness

Setiap implementasi dibandingkan dengan hasil referensi menggunakan normalized relative L2 error:

\[
\text{Error}=\frac{\|a-b\|}{\|a\|}
\]

Hasil dinyatakan benar apabila:

\[
\text{Error}<10^{-4}
\]

Pengujian correctness mencakup operasi FFT dan korelasi. Pengujian dasar dapat dijalankan dari direktori utama repository menggunakan:

```bash
PYTHONPATH=. python tests/test_correctness.py
```

Pengujian ini memeriksa kesesuaian bentuk output, tipe data, dan relative L2 error terhadap hasil referensi.

## 11. Pembagian Tugas Kelompok

| Anggota | Tanggung Jawab |
|---|---|
| Fathiya | Dataset dan implementasi sequential baseline |
| Elsa | Implementasi dan eksperimen CPU parallel |
| Naila | Implementasi dan eksperimen GPU CuPy |
| Prima | Benchmark integration, analisis metrik, visualisasi, dan break-even analysis |

## 12. Luaran Proyek

Luaran utama proyek meliputi:

1. Implementasi FFT dan korelasi pada CPU sequential, CPU parallel, dan GPU.
2. CSV pengukuran mentah untuk setiap implementasi.
3. Analisis execution time, speedup, efficiency, dan Karp-Flatt.
4. Grafik perbandingan performa CPU dan GPU.
5. Analisis empiris titik break-even CPU multi-core dan GPU.
6. Dokumentasi lingkungan eksperimen dan prosedur reproduksi.

---

**Repository:** [Project Pemrograman Paralel Kelompok 3](https://github.com/primaazahra/Project-Pemrograman-Paralel-Kelompok-3)

**Topik:** Akselerasi Pemrosesan Sinyal RF — CPU Multi-Core vs. GPU.
