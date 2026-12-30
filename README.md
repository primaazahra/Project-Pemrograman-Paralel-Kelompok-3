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

Proyek membandingkan tiga pendekatan komputasi, yaitu komputasi sekuensial, CPU parallel, dan GPU.

### 2.1 Komputasi Sekuensial

Implementasi baseline menggunakan:

- FFT: `numpy.fft.fft`
- Korelasi: perulangan sekuensial menggunakan Python.

Implementasi sekuensial digunakan sebagai baseline untuk membandingkan performa implementasi paralel. Baseline ini menjadi acuan pengukuran speedup absolut, sedangkan implementasi paralel dengan satu thread digunakan sebagai acuan speedup relatif.

### 2.2 Komputasi CPU Parallel

Implementasi CPU parallel menggunakan:

- FFT: `scipy.fft.fft()` dengan parameter `workers=p`.
- Korelasi: Numba `@njit(parallel=True)` dengan `prange`.

Pengujian strong scaling dilakukan menggunakan konfigurasi:

`p = 1, 2, 4, 8`

Implementasi korelasi Numba menggunakan backend threading OpenMP (`omp`). Jumlah thread dikonfigurasi menggunakan `set_num_threads(p)` dan diverifikasi melalui `get_num_threads()` sebelum pengukuran.

Hasil verifikasi menunjukkan bahwa seluruh konfigurasi 1, 2, 4, dan 8 thread berhasil diterapkan sesuai target.

Untuk mengurangi risiko oversubscription akibat penggunaan thread secara bersamaan oleh beberapa library komputasi, variabel lingkungan `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, dan `MKL_NUM_THREADS` ditetapkan menjadi `1` sebelum library komputasi diimpor melalui program benchmark. Pengaturan jumlah thread Numba tetap dilakukan secara terpisah menggunakan `set_num_threads(p)`.

FFT menggunakan implementasi SciPy yang telah dioptimalkan dan menyediakan dukungan pengaturan worker. Implementasi FFT manual menggunakan Numba tidak dipilih karena akan menambah kompleksitas algoritma dan bukan fokus utama eksperimen. Pendekatan multiprocessing juga tidak digunakan karena berpotensi menimbulkan overhead komunikasi antarproses dan pemindahan data, terutama pada ukuran sinyal yang besar.

### 2.3 Komputasi GPU

Implementasi GPU menggunakan CuPy pada Google Colab dengan GPU NVIDIA T4.

Operasi yang diuji:

- FFT menggunakan `cupy.fft`.
- Korelasi menggunakan kernel GPU.

Waktu transfer Host-to-Device (H2D), waktu eksekusi kernel, dan transfer Device-to-Host (D2H) dicatat secara terpisah.

Total waktu GPU dihitung dengan memperhitungkan ketiga komponen tersebut:

`t_total_s = t_h2d_s + t_kernel_s + t_d2h_s`

Dependensi GPU dipisahkan dalam `requirements-gpu.txt` agar instalasi CuPy tidak mengganggu environment CPU.

## 3. Dataset dan Parameter Pengujian

Dataset yang digunakan berupa sinyal I/Q sintetis bertipe `complex64`. Dataset disiapkan dalam dua berkas:

- `verified/topik_a/iq_stream_10M_complex64.npy`: rangkaian sinyal I/Q sintetis yang berisi 10.000.000 sampel dan digunakan sebagai sumber data utama untuk benchmark.
- `verified/topik_a/frames_sintetis_N2x128.npz`: kumpulan frame sinyal I/Q sintetis berukuran 2 × 128.

Data sintetis dibuat menggunakan generator versi 2.0.0 dengan seed 2026. Konfigurasi sinyal mencakup modulasi QPSK, 8 samples per symbol, dan SNR 10 dB. Penggunaan seed yang tetap membantu proses pembuatan dataset dilakukan kembali secara konsisten.

Informasi dataset dicatat dalam `verified/topik_a/dataset_manifest.json`. Manifest digunakan sebagai dokumentasi dataset, termasuk informasi pemeriksaan integritas melalui nilai SHA-256 apabila tercantum pada manifest. Pemeriksaan dataset dilakukan menggunakan skrip verifikasi yang tersedia pada proyek. Dataset yang telah diperiksa memperoleh status lolos verifikasi (`A=LOLOS`).

File dataset mentah tidak disimpan di repository karena ukurannya besar. File tersebut harus tersedia secara lokal sebelum benchmark dijalankan. Repository menyimpan manifest dan dokumentasi dataset agar informasi dataset tetap dapat diperiksa.

Parameter eksperimen:

| Parameter | Nilai |
|---|---|
| Ukuran data | 10⁴, 10⁵, 10⁶, 10⁷ |
| Tipe data input | `complex64` |
| Tipe data output | `complex64` |
| Panjang template korelasi | 128 |
| Template | `stream[:128]` |
| Mode korelasi | `valid` |
| Konjugasi template | `conj(t[j])` |
| Konfigurasi thread CPU | 1, 2, 4, 8 |
| Pengulangan pengukuran | Minimal 5 kali |
| Ambang relative L2 error | < 10⁻⁴ |
| Label mesin CPU | `laptop_elsa` |
| Label mesin GPU | `nailacolab_t4` |

Template korelasi diambil dari 128 sampel pertama sinyal, yaitu `stream[:128]`. Korelasi menggunakan mode valid, sehingga panjang output adalah `N - 128 + 1`.

Definisi korelasi yang digunakan:

\[
R[k]=\sum_{j=0}^{127}x[k+j]\cdot\operatorname{conj}(t[j])
\]

Semua implementasi harus menggunakan definisi operasi, tipe data, template, dan parameter yang konsisten agar hasil perbandingan valid.

## 4. Struktur Repository

Struktur utama repository adalah sebagai berikut:

```text
repo_kelompok/
│
├── bench/
│   └── run.py
│
├── results/
│   ├── plots/
│   ├── raw/
│   ├── readme
│   ├── scaling_metrics.csv
│   └── summary_stats.csv
│
├── src/
│   ├── cpu_parallel.py
│   ├── gpu_cupy.py
│   ├── inspect_dataset.py
│   ├── readme
│   └── sequential.py
│
├── tests/
│   ├── readme
│   ├── test_correctness.py
│   └── test_cross_implementation.py
│
├── verified/
│   └── topik_a/
│       ├── .gitignore
│       ├── dataset_manifest.json
│       └── readme
│
├── .gitignore
├── README.md
├── requirements-gpu.txt
└── requirements.txt
```

Catatan:

- `bench/` berisi program untuk menjalankan benchmark dan analisis.
- `src/` berisi implementasi sequential, CPU parallel, GPU, dan pemeriksaan dataset.
- `tests/` berisi pengujian correctness dan pengujian antarimplementasi.
- `verified/topik_a/` berisi manifest dan dokumentasi dataset.
- `results/raw/` digunakan untuk menyimpan hasil eksperimen mentah, sedangkan `results/plots/` digunakan untuk menyimpan visualisasi.
- File dataset aktual tidak disimpan dalam repository karena ukurannya besar dan dikecualikan melalui `.gitignore`.
- Dataset harus tersedia secara lokal sesuai struktur direktori yang ditentukan sebelum benchmark dijalankan.
- Hasil CSV eksperimen dapat disimpan secara lokal dan tidak harus dimasukkan ke commit dokumentasi.

## 5. Lingkungan Eksperimen

Pengujian CPU dan GPU dilakukan pada lingkungan yang berbeda. Karena itu, spesifikasi perangkat dan versi library masing-masing dicatat secara terpisah.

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
| Kernel WSL2 | Linux 6.18.58.1 |
| Python | CPython 3.14.4 |
| GIL | Aktif (standard GIL build) |
| Power plan | Balanced |
| Status charger | Terhubung dan charging |
| Numba threading layer | OpenMP (`omp`) |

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

Pengujian GPU dilakukan menggunakan Google Colab dengan akselerator NVIDIA Tesla T4.

| Komponen | Spesifikasi |
|---|---|
| GPU | NVIDIA Tesla T4 |
| VRAM | 15360 MiB |
| Driver NVIDIA | 580.82.07 |
| CUDA | 13.0 |
| CPU | 2 vCPU (1 core fisik terbaca oleh environment) |
| RAM | 12.67 GiB |
| Sistem operasi | Linux 6.6.159+ dengan glibc 2.39 |
| Python | 3.13.18 |
| GIL | Aktif |

Versi library GPU:

| Library | Versi |
|---|---|
| CuPy | 14.0.1 (`cupy-cuda13x`) |
| NumPy | 2.4.6 |
| SciPy | 1.16.3 |
| Pandas | 2.2.3 |

Dependensi GPU dipisahkan dalam `requirements-gpu.txt` agar instalasi CuPy tidak mengganggu environment CPU lokal.

### 5.4 Konfigurasi Threading

Benchmark CPU menggunakan pengaturan variabel lingkungan berikut:

```bash
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
```

Ketiga variabel tersebut ditetapkan sebelum library komputasi diimpor melalui `bench/run.py`, dengan mekanisme `os.environ.setdefault()`. Mekanisme tersebut menetapkan nilai `1` apabila variabel terkait belum memiliki nilai sebelumnya; jika variabel telah ditetapkan, nilai yang ada tidak ditimpa.

Numba menggunakan backend OpenMP (`omp`). Jumlah thread korelasi dikonfigurasi menggunakan `set_num_threads(p)` dan diperiksa menggunakan `get_num_threads()`.

Pengujian verifikasi menunjukkan bahwa konfigurasi target 1, 2, 4, dan 8 thread berhasil diterapkan sesuai jumlah thread yang dikembalikan oleh Numba, termasuk ketika ketiga variabel lingkungan tersebut bernilai `1`.

SciPy FFT menggunakan parameter `workers=p` untuk mengatur worker pada operasi FFT. Pengujian fungsi FFT berhasil dijalankan pada konfigurasi `workers=1, 2, 4, dan 8`.

Python yang digunakan merupakan standard GIL build dengan GIL aktif. Paralelisme korelasi Numba dijalankan melalui kode native yang dikompilasi dengan backend OpenMP, sedangkan pengaturan worker FFT dilakukan melalui mekanisme SciPy. Dengan demikian, status GIL aktif tidak berarti bahwa seluruh operasi paralel harus dijalankan sebagai bytecode Python biasa.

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

Pastikan dataset telah tersedia secara lokal pada lokasi berikut:

```text
verified/topik_a/iq_stream_10M_complex64.npy
verified/topik_a/frames_sintetis_N2x128.npz
```

File dataset tidak otomatis tersedia melalui clone repository karena file data dikecualikan dari Git. Dataset harus disiapkan secara terpisah sebelum menjalankan benchmark CPU maupun GPU.

Pastikan file yang digunakan sesuai dengan informasi pada `verified/topik_a/dataset_manifest.json`.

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

Pengukuran CPU menggunakan `time.perf_counter()`. Setiap konfigurasi menjalani warm-up sebelum pengukuran utama, dengan minimal lima pengulangan pengukuran. Waktu kompilasi awal JIT Numba dicatat secara terpisah pada fase `cold_start_jit` agar tidak tercampur dengan waktu eksekusi normal. Untuk korelasi Numba, waktu cold start mencakup kompilasi JIT dan satu eksekusi pertama fungsi paralel.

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

```python
!git clone https://github.com/primaazahra/Project-Pemrograman-Paralel-Kelompok-3.git
%cd Project-Pemrograman-Paralel-Kelompok-3
!pip install -r requirements-gpu.txt
```

Setelah dataset tersedia di `verified/topik_a/iq_stream_10M_complex64.npy`, jalankan:

```python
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

Data mentah CPU dan GPU menggunakan struktur kolom berikut:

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

Nilai `operasi` yang digunakan:

- `fft`
- `korelasi`

Nilai `implementasi` yang digunakan:

- `numpy_seq`
- `loop_seq`
- `scipy_fft`
- `numba_prange`
- `cupy_fft`
- `cupy_korelasi`

Fase pengukuran yang digunakan:

- `cold_start_init`: inisialisasi awal GPU.
- `cold_start_plan`: pembuatan plan awal cuFFT.
- `cold_start_jit`: kompilasi awal dan eksekusi pertama fungsi Numba.
- `warmup`: pemanasan implementasi sebelum pengukuran.
- `ukur`: pengukuran utama.

Fase warm-up dan cold start dipisahkan dari fase ukur agar waktu kompilasi dan inisialisasi tidak tercampur dengan pengukuran utama.

Pada implementasi CPU, kolom H2D, kernel, dan D2H tidak digunakan. Pada implementasi GPU, total waktu mencakup H2D, kernel, dan D2H.

Label mesin yang digunakan:

- `laptop_elsa`: benchmark CPU lokal.
- `nailacolab_t4`: benchmark GPU Google Colab T4.

## 9. Metrik Evaluasi

Metrik yang digunakan dalam analisis meliputi:

### 9.1 Execution Time

Waktu yang dibutuhkan untuk menyelesaikan operasi komputasi.

### 9.2 Speedup

Speedup digunakan untuk mengetahui peningkatan performa implementasi paralel dibandingkan baseline.

\[
S(p)=\frac{T_{\text{baseline}}}{T_p}
\]

Dua jenis baseline digunakan dalam analisis:

- **Absolute speedup:** menggunakan waktu implementasi sekuensial sebagai baseline.
- **Relative speedup:** menggunakan waktu implementasi paralel dengan `p = 1` sebagai baseline.

Dengan demikian, untuk absolute speedup, pembilang merupakan waktu sekuensial. Untuk relative speedup, pembilang merupakan waktu CPU parallel pada satu thread.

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

Perhitungan Karp-Flatt dilakukan untuk `p > 1`, karena persamaan tersebut tidak terdefinisi pada `p = 1`.

### 9.5 Break-Even Point

Break-even dianalisis dengan membandingkan waktu eksekusi CPU dan GPU pada ukuran data yang sama.

Perhitungan waktu GPU memperhitungkan total waktu transfer data H2D, eksekusi kernel, dan transfer D2H.

Ukuran data ketika waktu GPU mulai lebih rendah dibandingkan CPU digunakan untuk mengidentifikasi rentang break-even berdasarkan titik pengujian yang tersedia.

## 10. Pengujian Correctness

Setiap implementasi dibandingkan dengan hasil referensi menggunakan normalized relative L2 error:

\[
\text{Error}=\frac{\|a-b\|_2}{\|a\|_2}
\]

Hasil dinyatakan benar apabila:

\[
\text{Error}<10^{-4}
\]

Pengujian correctness mencakup operasi FFT dan korelasi. Pengujian dasar dapat dijalankan dari direktori utama repository menggunakan:

```bash
PYTHONPATH=. python tests/test_correctness.py
```

Pengujian antarimplementasi dapat dijalankan menggunakan:

```bash
PYTHONPATH=. python -m pytest tests/test_cross_implementation.py
```

Pengujian memeriksa kesesuaian bentuk output, tipe data, dan normalized relative L2 error terhadap hasil referensi.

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

## 13. Acknowledgment dan Penggunaan AI

Tim mengucapkan terima kasih kepada seluruh anggota kelompok yang telah bekerja sama dalam menyelesaikan penelitian ini.

Dalam proses pengerjaan proyek, Artificial Intelligence (AI) digunakan sebagai alat bantu untuk membuat dan mengembangkan beberapa bagian kode program, menyusun skrip generator dan verifikasi dataset, mencari solusi ketika ditemukan kesalahan pada program, serta memperbaiki penulisan dokumentasi agar lebih mudah dipahami. Kode yang dikembangkan dengan bantuan AI tetap diperiksa dan dijalankan kembali untuk memastikan fungsinya sesuai dengan kebutuhan penelitian.

Seluruh angka dan hasil pengujian yang disajikan dalam proyek ini diperoleh dari file CSV hasil eksperimen, sedangkan hasil verifikasi dataset didasarkan pada keluaran skrip verifikasi yang dijalankan. AI tidak digunakan untuk membuat atau mengubah hasil pengujian. Setiap anggota kelompok bertanggung jawab untuk memahami kode program, metode, proses verifikasi, dan hasil penelitian yang disusun dalam proyek ini.

---

**Repository:** [Project Pemrograman Paralel Kelompok 3](https://github.com/primaazahra/Project-Pemrograman-Paralel-Kelompok-3)

**Topik:** Akselerasi Pemrosesan Sinyal RF — CPU Multi-Core vs. GPU.
