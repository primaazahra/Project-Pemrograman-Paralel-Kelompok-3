# Evaluasi Empiris Titik Break-Even CPU Multi-Core dan GPU pada Fast Fourier Transform dan Korelasi Sinyal Frekuensi Radio

## 1. Deskripsi Proyek

Proyek ini mengevaluasi performa komputasi sekuensial, CPU multi-core, dan GPU dalam pemrosesan sinyal frekuensi radio (RF) menggunakan dua operasi utama, yaitu Fast Fourier Transform (FFT) dan korelasi sinyal.

Eksperimen dilakukan untuk mengetahui pengaruh ukuran data dan tingkat paralelisme terhadap waktu eksekusi, serta mengidentifikasi rentang ukuran data ketika GPU mulai memberikan performa lebih baik dibandingkan CPU multi-core.

Ukuran data yang digunakan dalam benchmark utama adalah:

- N = 10.000 sampel
- N = 100.000 sampel
- N = 1.000.000 sampel
- N = 10.000.000 sampel

Selain benchmark utama, dilakukan pengujian tambahan menggunakan dataset RadioML 2016.10a dan kumpulan frame I/Q sintetis untuk mengevaluasi kinerja korelasi secara batch.

## 2. Metode dan Implementasi

Proyek membandingkan tiga pendekatan komputasi, yaitu komputasi sekuensial, CPU parallel, dan GPU.

### 2.1 Komputasi Sekuensial

Implementasi baseline menggunakan:

- FFT: `numpy.fft.fft`
- Korelasi: perulangan sekuensial menggunakan Python.

Implementasi sekuensial digunakan sebagai baseline untuk membandingkan performa implementasi paralel. Baseline ini menjadi acuan pengukuran absolute speedup, sedangkan implementasi paralel dengan satu thread digunakan sebagai acuan relative speedup.

### 2.2 Komputasi CPU Parallel

Implementasi CPU parallel menggunakan:

- FFT: `scipy.fft.fft()` dengan parameter `workers=p`.
- Korelasi: Numba `@njit(parallel=True)` dengan `prange`.

Pengujian strong scaling dilakukan menggunakan konfigurasi:

`p = 1, 2, 4, 8`

Implementasi korelasi Numba menggunakan backend threading OpenMP (`omp`). Jumlah thread dikonfigurasi menggunakan `set_num_threads(p)` dan diperiksa melalui `get_num_threads()` sebelum pengukuran.

Untuk mengurangi risiko oversubscription akibat penggunaan thread secara bersamaan oleh beberapa library komputasi, variabel lingkungan `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, dan `MKL_NUM_THREADS` diatur menjadi `1` sebelum library komputasi diimpor melalui program benchmark. Pengaturan jumlah thread Numba dilakukan secara terpisah menggunakan `set_num_threads(p)`.

FFT menggunakan implementasi SciPy yang menyediakan dukungan pengaturan worker. Implementasi FFT manual menggunakan Numba tidak dipilih karena akan menambah kompleksitas algoritma dan bukan fokus utama eksperimen. Pendekatan multiprocessing juga tidak digunakan karena berpotensi menimbulkan overhead komunikasi antarproses dan pemindahan data, terutama pada ukuran sinyal yang besar.

### 2.3 Komputasi GPU

Implementasi GPU menggunakan CuPy pada Google Colab dengan GPU NVIDIA Tesla T4.

Operasi yang diuji:

- FFT menggunakan `cupy.fft`.
- Korelasi menggunakan kernel GPU.

Waktu transfer Host-to-Device (H2D), waktu eksekusi kernel, dan transfer Device-to-Host (D2H) dicatat secara terpisah.

Total waktu GPU dihitung dengan memperhitungkan ketiga komponen tersebut:

`t_total_s = t_h2d_s + t_kernel_s + t_d2h_s`

Dependensi GPU dipisahkan dalam `requirements-gpu.txt` agar instalasi CuPy tidak mengganggu environment CPU.

## 3. Dataset dan Parameter Pengujian

Penelitian ini menggunakan dua jenis dataset, yaitu dataset RadioML 2016.10a dan dataset I/Q sintetis. Kedua dataset memiliki karakteristik berbeda dan digunakan untuk mendukung pengujian serta evaluasi pemrosesan sinyal.

### 3.1 Dataset RadioML 2016.10a

Dataset RadioML 2016.10a diperoleh dari DeepSig melalui halaman resmi [DeepSig Dataset](https://www.deepsig.ai/datasets/). Dataset ini berisi sinyal radio yang dikelompokkan berdasarkan jenis modulasi dan nilai Signal-to-Noise Ratio (SNR).

Karakteristik dataset yang digunakan adalah sebagai berikut:

- Jumlah keseluruhan: 220.000 frame.
- Jumlah kombinasi modulasi dan SNR: 220.
- Jumlah jenis modulasi: 11.
- Rentang SNR: −20 dB hingga 18 dB dengan interval 2 dB.
- Jumlah frame untuk setiap kombinasi: 1.000.
- Bentuk setiap frame: `(2, 128)`, yang terdiri atas komponen In-phase (I) dan Quadrature (Q).

Sebelas jenis modulasi yang terdapat dalam dataset adalah:

`8PSK`, `AM-DSB`, `AM-SSB`, `BPSK`, `CPFSK`, `GFSK`, `PAM4`, `QAM16`, `QAM64`, `QPSK`, dan `WBFM`.

Berkas dataset hasil ekstraksi disimpan dengan nama `RML2016.10a_dict.pkl` pada direktori lokal `verified/topik_a/`.

Integritas arsip asli `RML2016.10a.tar.bz2` dan berkas hasil ekstraksi `RML2016.10a_dict.pkl` diperiksa menggunakan algoritma SHA-256. Informasi sumber unduhan, tanggal unduh, ukuran berkas, nilai hash, jumlah frame, serta indeks template didokumentasikan dalam catatan pemeriksaan integritas dataset.

Dataset RadioML 2016.10a disertai lisensi Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0). Penggunaan dataset mengikuti ketentuan lisensi dari DeepSig.

Dataset RadioML didokumentasikan secara terpisah dari dataset sintetis. Penggunaannya pada pengujian batch dan analisis tambahan dibedakan dari benchmark utama yang menggunakan stream sinyal sintetis.

### 3.2 Dataset I/Q Sintetis

Selain RadioML, penelitian ini menggunakan dataset I/Q sintetis yang dibuat menggunakan generator versi 2.0.0 dengan seed 2026. Konfigurasi sinyal mencakup modulasi QPSK, 8 samples per symbol, dan SNR 10 dB. Penggunaan seed tetap membantu proses pembangkitan dataset dilakukan kembali secara konsisten.

Dataset sintetis terdiri atas dua berkas:

- `verified/topik_a/iq_stream_10M_complex64.npy`: rangkaian sinyal I/Q sintetis yang berisi 10.000.000 sampel dan digunakan sebagai sumber data utama untuk benchmark.
- `verified/topik_a/frames_sintetis_N2x128.npz`: kumpulan 15.000 frame sinyal I/Q sintetis dengan dua komponen I dan Q, masing-masing sepanjang 128 sampel.

Informasi dataset sintetis dicatat dalam `verified/topik_a/dataset_manifest.json`. Manifest digunakan sebagai dokumentasi parameter pembangkitan dan informasi integritas dataset sintetis.

Dataset berukuran besar tidak ditampilkan sebagai bagian dari struktur file yang dilacak dalam repository. Dataset perlu disiapkan secara lokal sebelum eksperimen dijalankan.

### 3.3 Pengujian Korelasi Batch

Selain benchmark utama, dilakukan pengujian korelasi batch menggunakan RadioML 2016.10a dan frame I/Q sintetis.

Pengujian menggunakan operasi korelasi kompleks dengan template sepanjang 128 sampel:

`y[k] = sum(z[k,j] * conj(t[j]))`

Pengujian menggunakan dataset berikut:

| Dataset | Jumlah frame | Nilai K |
|---|---:|---|
| RadioML 2016.10a | 220.000 | 1.000; 10.000; 100.000; 220.000 |
| Frame sintetis | 15.000 | 1.000; 10.000; 15.000 |

Template RadioML diambil dari frame pertama pada kombinasi `('QPSK', 18)`, dengan indeks global `199000`. Template yang sama digunakan untuk pengujian batch agar hasil perbandingan konsisten.

Pengujian sequential batch menggunakan satu kali warm-up dan lima kali pengukuran untuk setiap nilai K. Hasil waktu dievaluasi menggunakan median, mean, dan standar deviasi.

Validasi hasil dilakukan menggunakan normalized relative L2 error terhadap referensi complex128 dengan ambang:

`relative L2 error < 1e-4`

Hasil pengujian batch disimpan secara terpisah dalam beberapa berkas:

- `results/raw/rml_cpu_results.csv`
- `results/raw/rml_gpu_results.csv`
- `results/raw/rml_seq_results.csv`

Hasil pengujian tersebut digunakan dalam analisis perbandingan performa korelasi batch antara CPU sequential, CPU parallel, dan GPU. Pengujian ini merupakan eksperimen tambahan dan tidak menggantikan benchmark utama FFT serta korelasi stream.

### 3.4 Parameter Pengujian

| Parameter | Nilai |
|---|---|
| Ukuran data benchmark utama | 10⁴, 10⁵, 10⁶, 10⁷ |
| Tipe data input | `complex64` |
| Tipe data output | `complex64` |
| Panjang template korelasi | 128 |
| Template benchmark utama | `stream[:128]` |
| Mode korelasi | `valid` |
| Konjugasi template | `conj(t[j])` |
| Konfigurasi thread CPU | 1, 2, 4, 8 |
| Pengulangan pengukuran | Minimal 5 kali |
| Ambang relative L2 error | < 10⁻⁴ |
| Label mesin CPU benchmark utama | `laptop_elsa` |
| Label mesin CPU sequential batch | `laptop_fathiya` |
| Label mesin GPU batch | `nailacolab_t4` |

Template korelasi benchmark utama diambil dari 128 sampel pertama sinyal, yaitu `stream[:128]`. Korelasi menggunakan mode valid, sehingga panjang output adalah `N - 128 + 1`.

Definisi korelasi yang digunakan:

\[
R[k]=\sum_{j=0}^{127}x[k+j]\cdot\operatorname{conj}(t[j])
\]

Seluruh implementasi harus menggunakan definisi operasi, tipe data, template, dan parameter yang konsisten agar hasil perbandingan valid.

## 4. Struktur Repository

Struktur utama repository proyek adalah sebagai berikut:

```text
Project-Pemrograman-Paralel-Kelompok-3/
│
├── bench/
│   ├── __init__.py
│   ├── control_cufft_order.py
│   ├── rml_batch.py
│   ├── run.py
│   ├── run_rml_seq.py
│   └── validate_gpu_and_noop.py
│
├── bukti_gpu/
│
├── data/
│   ├── download_verified_datasets.py
│   ├── radioml_source_sha256.txt
│   └── LICENSE.TXT
│
├── results/
│   ├── plots/
│   │   ├── loglog_fft.png
│   │   ├── loglog_korelasi.png
│   │   ├── readme
│   │   ├── rml_batch_comparison.png
│   │   ├── scaling_fft_N10000000.png
│   │   └── scaling_korelasi_N10000000.png
│   │
│   ├── raw/
│   │   ├── cpu_results.csv
│   │   ├── gpu_results.csv
│   │   ├── readme
│   │   ├── rml_cpu_results.csv
│   │   ├── rml_gpu_results.csv
│   │   └── rml_seq_results.csv
│   │
│   ├── breakeven_summary.csv
│   ├── cpu_correctness_validation.csv
│   ├── cross_test_log.txt
│   ├── gpu_control_and_noop_log.txt
│   ├── gpu_correctness_validation.csv
│   ├── readme
│   ├── rml_summary_stats.csv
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
│   ├── topik_a/
│   │   ├── dataset_manifest.json
│   │   └── readme
│   └── .gitignore
│
├── .gitignore
├── README.md
├── nailacolab_t4.ipynb
├── pyproject.toml
├── requirements-gpu.txt
├── requirements.txt
└── uv.lock
```

**Catatan:**

- `bench/` berisi program untuk menjalankan benchmark, pengujian korelasi batch, dan validasi GPU.
- `bukti_gpu/` berisi dokumentasi atau bukti pendukung eksperimen GPU.
- `data/` berisi skrip pengunduhan dataset, catatan pemeriksaan integritas SHA-256, dan informasi lisensi dataset RadioML.
- `results/` berisi hasil pengukuran, dokumentasi pengujian, ringkasan analisis, serta visualisasi.
- `results/raw/` berisi data mentah hasil eksperimen CPU, GPU, dan pengujian batch RadioML.
- `results/plots/` berisi grafik perbandingan performa dan scaling.
- `src/` berisi implementasi sequential, CPU parallel, GPU, dan pemeriksaan dataset.
- `tests/` berisi program pengujian correctness dan pengujian antarimplementasi.
- `verified/` digunakan untuk menyimpan dokumentasi dataset dan pengaturan berkas dataset yang dikecualikan dari repository.
- `verified/topik_a/dataset_manifest.json` digunakan sebagai manifest utama untuk dokumentasi dataset.
- `nailacolab_t4.ipynb` merupakan notebook eksperimen GPU.
- `requirements.txt` berisi dependensi untuk lingkungan CPU.
- `requirements-gpu.txt` berisi dependensi untuk lingkungan GPU.
- `pyproject.toml` dan `uv.lock` digunakan untuk konfigurasi serta pengelolaan dependensi proyek.

Berkas dataset berukuran besar tidak harus disimpan dalam repository. Dataset harus tersedia secara lokal sesuai struktur direktori yang ditentukan sebelum benchmark dijalankan.

## 5. Lingkungan Eksperimen

Pengujian CPU dan GPU dilakukan pada lingkungan yang berbeda. Karena itu, spesifikasi perangkat dan versi library masing-masing dicatat secara terpisah.

### 5.1 Lingkungan CPU

Pengujian CPU utama dilakukan pada laptop ASUS Vivobook K3605VC.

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

Pemantauan suhu tambahan menggunakan HWiNFO dilakukan setelah benchmark selesai. Suhu maksimum yang terpantau mencapai 78 °C. Tidak ditemukan indikator thermal throttling aktif selama periode pemantauan tersebut. Karena pemantauan tidak dilakukan bersamaan dengan benchmark, kondisi thermal throttling selama eksperimen tidak dapat dipastikan.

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

Ketiga variabel tersebut diatur sebelum library komputasi diimpor melalui program benchmark. Pengaturan ini digunakan untuk membatasi thread bawaan library agar tidak terjadi penggunaan thread berlebihan ketika pengujian paralel dijalankan.

Numba menggunakan backend OpenMP (`omp`). Jumlah thread korelasi dikonfigurasi menggunakan `set_num_threads(p)` dan diperiksa menggunakan `get_num_threads()`.

Pengujian korelasi menggunakan konfigurasi target 1, 2, 4, dan 8 thread.

SciPy FFT menggunakan parameter `workers=p` untuk mengatur worker pada operasi FFT.

Python yang digunakan merupakan standard GIL build dengan GIL aktif. Paralelisme korelasi Numba dijalankan melalui kode native yang dikompilasi dengan backend OpenMP, sedangkan pengaturan worker FFT dilakukan melalui mekanisme SciPy.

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

Sebelum menjalankan eksperimen, pastikan dataset yang diperlukan telah tersedia pada direktori yang sesuai.

Dataset sintetis yang digunakan dalam benchmark utama:

```text
verified/topik_a/
├── iq_stream_10M_complex64.npy
└── frames_sintetis_N2x128.npz
```

Informasi dataset sintetis dapat diperiksa melalui `verified/topik_a/dataset_manifest.json`.

Dataset RadioML 2016.10a merupakan dataset terpisah yang diperoleh dari situs resmi DeepSig. Berkas hasil ekstraksinya adalah:

```text
verified/topik_a/RML2016.10a_dict.pkl
```

Berkas dataset aktual tidak otomatis tersedia melalui clone repository apabila dikecualikan dari Git. Oleh karena itu, dataset perlu disiapkan secara terpisah sebelum digunakan. Setelah penyiapan, pastikan nama, lokasi, dan integritas berkas sesuai dengan dokumentasi yang tersedia.

## 7. Menjalankan Eksperimen

Benchmark utama dijalankan melalui `bench/run.py`.

### 7.1 Benchmark CPU

Jalankan pada lingkungan CPU lokal atau WSL2:

```bash
python bench/run.py --mode cpu
```

Hasil benchmark disimpan dalam:

```text
results/raw/cpu_results.csv
```

Benchmark CPU mencakup pengujian FFT dan korelasi menggunakan implementasi sekuensial dan paralel.

Pengukuran CPU menggunakan `time.perf_counter()`. Setiap konfigurasi menjalani warm-up sebelum pengukuran utama, dengan minimal lima pengulangan pengukuran. Waktu kompilasi awal JIT Numba dicatat secara terpisah pada fase `cold_start_jit` agar tidak tercampur dengan waktu eksekusi normal.

**Catatan:** Amankan hasil benchmark sebelumnya sebelum menjalankan ulang program agar data pengukuran yang sudah tersedia tidak hilang.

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

### 7.3 Pengujian Sequential Batch RadioML

Pengujian korelasi batch RadioML dan frame sintetis dijalankan menggunakan skrip terpisah:

```bash
python bench/run_rml_seq.py
```

Skrip ini menggunakan modul `bench/rml_batch.py` untuk memuat data dan menjalankan korelasi batch.

Pengujian dilakukan dengan satu warm-up dan lima pengukuran untuk setiap nilai K. Hasilnya disimpan dalam:

```text
results/raw/rml_seq_results.csv
```

Pengujian mencakup:

- RadioML 2016.10a: K = 1.000, 10.000, 100.000, dan 220.000.
- Frame sintetis: K = 1.000, 10.000, dan 15.000.

### 7.4 Pengujian CPU dan GPU Batch RadioML

Hasil pengujian korelasi batch dicatat secara terpisah dalam:

```text
results/raw/
├── rml_cpu_results.csv
├── rml_gpu_results.csv
└── rml_seq_results.csv
```

Ketiga file tersebut merupakan hasil pengujian batch yang berbeda dan dipertahankan sebagai file terpisah. Hasilnya digunakan dalam analisis tambahan perbandingan performa korelasi batch.

Ringkasan hasil analisis batch tersedia dalam:

```text
results/rml_summary_stats.csv
```

Visualisasi perbandingan batch tersedia dalam:

```text
results/plots/rml_batch_comparison.png
```

### 7.5 Analisis Hasil

Analisis benchmark utama dilakukan setelah file CSV hasil CPU dan GPU tersedia.

File hasil pengukuran utama berada dalam:

```text
results/raw/
├── cpu_results.csv
└── gpu_results.csv
```

Analisis dijalankan melalui:

```bash
python bench/run.py --mode analyze
```

Hasil analisis yang tersedia dalam repository meliputi:

- `results/summary_stats.csv`
- `results/scaling_metrics.csv`
- `results/breakeven_summary.csv`
- Grafik perbandingan waktu eksekusi pada `results/plots/`
- Grafik strong scaling pada `results/plots/`

Analisis tambahan korelasi batch RadioML didokumentasikan secara terpisah dari hasil benchmark utama.

## 8. Format Data CSV dan Dokumentasi Hasil

Data mentah CPU dan GPU menggunakan struktur kolom yang mencakup informasi operasi, implementasi, ukuran data, jumlah thread, identitas pengukuran, fase, waktu eksekusi, dan identitas mesin.

Kolom yang digunakan pada hasil benchmark utama meliputi:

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

### 8.1 Hasil Pengujian Korelasi Batch

Hasil korelasi batch disimpan dalam file terpisah di `results/raw/`:

- `rml_cpu_results.csv`
- `rml_gpu_results.csv`
- `rml_seq_results.csv`

Ringkasan statistik pengujian batch disimpan dalam `results/rml_summary_stats.csv`, sedangkan visualisasinya tersedia dalam `results/plots/rml_batch_comparison.png`.

Identitas mesin pada hasil pengujian batch:

- `laptop_fathiya`: pengujian sequential batch pada laptop Fathiya.
- `nailacolab_t4`: pengujian GPU batch pada Google Colab dengan NVIDIA T4.

Sementara itu, `laptop_elsa` digunakan sebagai label mesin pada benchmark CPU utama.

CSV pengujian batch tidak menggantikan format CSV benchmark utama karena tujuan dan parameter pengujiannya berbeda.

### 8.2 Ringkasan Hasil dan Visualisasi

File hasil analisis yang tersedia dalam direktori `results/` meliputi:

| File | Keterangan |
|---|---|
| `summary_stats.csv` | Ringkasan statistik hasil benchmark |
| `scaling_metrics.csv` | Metrik pengukuran scaling |
| `breakeven_summary.csv` | Ringkasan analisis break-even |
| `cpu_correctness_validation.csv` | Dokumentasi validasi correctness CPU |
| `gpu_correctness_validation.csv` | Dokumentasi validasi correctness GPU |
| `cross_test_log.txt` | Dokumentasi pengujian antarimplementasi |
| `gpu_control_and_noop_log.txt` | Dokumentasi pengujian kontrol dan no-op GPU |
| `rml_summary_stats.csv` | Ringkasan hasil pengujian korelasi batch RadioML |

Visualisasi yang tersedia pada `results/plots/` meliputi:

- `loglog_fft.png`
- `loglog_korelasi.png`
- `rml_batch_comparison.png`
- `scaling_fft_N10000000.png`
- `scaling_korelasi_N10000000.png`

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

Dokumentasi validasi correctness tersedia dalam:

- `results/cpu_correctness_validation.csv`
- `results/gpu_correctness_validation.csv`
- `results/cross_test_log.txt`
- `results/gpu_control_and_noop_log.txt`

## 11. Pembagian Tugas Kelompok

| Anggota | Tanggung Jawab |
|---|---|
| Fathiya | Penyiapan dan dokumentasi dataset, implementasi baseline sequential, pengujian sequential batch RadioML, pemeriksaan cross-test, serta penyusunan bagian Pendahuluan, Dataset, Acknowledgment/AI disclosure, dan References. |
| Elsa | Implementasi dan eksperimen CPU parallel serta dokumentasi lingkungan eksperimen CPU. |
| Naila | Implementasi dan eksperimen GPU CuPy serta dokumentasi validasi dan lingkungan GPU. |
| Prima | Integrasi benchmark, analisis metrik, visualisasi, analisis break-even, serta penyusunan bagian awal dan kesimpulan paper. |

## 12. Luaran Proyek

Luaran utama proyek meliputi:

1. Implementasi FFT dan korelasi pada CPU sequential, CPU parallel, dan GPU.
2. CSV pengukuran mentah untuk setiap implementasi.
3. Analisis execution time, speedup, efficiency, dan Karp-Flatt.
4. Grafik perbandingan performa CPU dan GPU.
5. Analisis empiris titik break-even CPU multi-core dan GPU.
6. Dokumentasi lingkungan eksperimen dan prosedur reproduksi.
7. Dokumentasi parameter dan integritas dataset.
8. Pengujian korelasi batch pada RadioML 2016.10a dan frame I/Q sintetis.
9. Validasi correctness untuk memastikan kesesuaian hasil antarimplementasi.

## 13. Acknowledgment dan Penggunaan AI

Tim mengucapkan terima kasih kepada seluruh anggota kelompok yang telah berkontribusi dan bekerja sama dalam pelaksanaan penelitian ini.

Dalam proses pengerjaan proyek, Artificial Intelligence (AI) digunakan sebagai alat bantu dalam pengembangan dan pemeriksaan beberapa bagian kode program, penyusunan skrip pembangkitan serta verifikasi dataset, penelusuran solusi terhadap kesalahan program, dan penyuntingan dokumentasi. Setiap kode dan saran yang diperoleh melalui bantuan AI tetap diperiksa serta diuji kembali oleh anggota kelompok sebelum digunakan.

Seluruh angka dan hasil pengujian yang disajikan dalam proyek diperoleh dari pelaksanaan eksperimen dan berkas hasil pengukuran. Informasi integritas dataset didasarkan pada pemeriksaan berkas dan dokumentasi manifest yang tersedia. AI tidak digunakan untuk membuat atau memanipulasi hasil eksperimen. Seluruh anggota kelompok tetap bertanggung jawab atas pemahaman, pemeriksaan, dan validitas kode, metode, data, serta hasil penelitian yang disajikan.

---

**Repository:** [Project Pemrograman Paralel Kelompok 3](https://github.com/primaazahra/Project-Pemrograman-Paralel-Kelompok-3)

**Topik:** Akselerasi Pemrosesan Sinyal RF — CPU Multi-Core vs. GPU.
