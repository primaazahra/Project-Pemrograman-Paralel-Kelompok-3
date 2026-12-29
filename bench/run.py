import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
    
import argparse
import csv
from pathlib import Path

CSV_COLUMNS = [
    "operasi",
    "implementasi",
    "N",
    "p",
    "run_id",
    "fase",
    "t_total_s",
    "t_h2d_s",
    "t_kernel_s",
    "t_d2h_s",
    "t_cold_start_s",
    "mesin",
]

VALID_OPERASI = ["fft", "korelasi"]
VALID_IMPLEMENTASI = [
    "numpy_seq",
    "loop_seq",
    "scipy_fft",
    "numba_prange",
    "cupy_fft",
    "cupy_korelasi",
]
VALID_N = [10000, 100000, 1000000, 10000000]
VALID_P_CPU = [1, 2, 4, 8]
VALID_FASE = [
    "cold_start_init",
    "cold_start_plan",
    "cold_start_jit",
    "warmup",
    "ukur",
]
VALID_MESIN = ["laptop_elsa", "nailacolab_t4"]

RAW_DIR = Path("results/raw")
PLOTS_DIR = Path("results/plots")


def ensure_csv_header(csv_path: Path):
    """Membuat file CSV dengan header standar jika belum ada."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()


def run_cpu():
    """Menjalankan baseline sekuensial (Fathiya) + CPU paralel (Elsa)."""
    print("[MODE CPU] Menyiapkan benchmark baseline sekuensial & CPU paralel...")
    out_csv = RAW_DIR / "cpu_results.csv"
    ensure_csv_header(out_csv)

    # Catatan aturan CSV CPU:
    # - mesin: "laptop_elsa"
    # - p: 1 (sekuensial) atau 1, 2, 4, 8 (CPU paralel)
    # - t_h2d_s, t_kernel_s, t_d2h_s: dikosongkan ("")
    # - t_cold_start_s: diisi hanya pada fase "cold_start_jit"
    # - Minimal 5 run fase="ukur" setelah warm-up
    print(f"[SELESAI] File CSV siap diisi di: {out_csv}")


def run_gpu():
    """Menjalankan benchmark GPU CuPy (Naila) di Google Colab T4."""
    print("[MODE GPU] Menyiapkan benchmark GPU CuPy...")
    out_csv = RAW_DIR / "gpu_results.csv"
    ensure_csv_header(out_csv)

    # Lazy import cupy HANYA di sini agar laptop lokal tanpa GPU tidak error
    try:
        import cupy as cp  # noqa: F401
    except ImportError:
        raise SystemExit(
            "Error: CuPy tidak ditemukan. Jalankan --mode gpu hanya di Google Colab T4."
        )

    # Catatan aturan CSV GPU:
    # - mesin: "nailacolab_t4"
    # - p: dikosongkan ("")
    # - t_total_s = t_h2d_s + t_kernel_s + t_d2h_s (dalam detik)
    # - t_cold_start_s: diisi hanya pada fase "cold_start_init" / "cold_start_plan"
    # - Minimal 5 run fase="ukur" setelah warm-up
    print(f"[SELESAI] File CSV siap diisi di: {out_csv}")


def run_analyze():
    """Menggabungkan CSV mentah, menghitung metrik, dan membuat grafik IEEE."""
    print("[MODE ANALYZE] Menggabungkan CSV & menghitung metrik...")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    cpu_csv = RAW_DIR / "cpu_results.csv"
    gpu_csv = RAW_DIR / "gpu_results.csv"

    print(f"- Mengecek {cpu_csv} (ada: {cpu_csv.exists()})")
    print(f"- Mengecek {gpu_csv} (ada: {gpu_csv.exists()})")

    # TODO: Setelah CSV mentah masuk:
    # 1. Filter hanya baris fase == "ukur" (pisahkan cold_start_* & warmup)
    # 2. Hitung median, mean ± std (>= 5 run)
    # 3. Hitung absolute & relative speedup S(p), efisiensi E(p), dan Karp-Flatt
    # 4. Generate grafik log-log break-even (FFT & korelasi) + S(p)/E(p)/Karp-Flatt
    print("[SELESAI] Kerangka analisis siap.")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Harness Topik A (CPU Multi-Core vs GPU)"
    )
    parser.add_argument(
        "--mode",
        choices=["cpu", "gpu", "analyze"],
        required=True,
        help="Pilih mode: cpu (laptop_elsa), gpu (nailacolab_t4), atau analyze (Prima)",
    )
    args = parser.parse_args()

    if args.mode == "cpu":
        run_cpu()
    elif args.mode == "gpu":
        run_gpu()
    elif args.mode == "analyze":
        run_analyze()


if __name__ == "__main__":
    main()
# TODO: Hapus tanda # setelah src/gpu_cupy.py dari Naila di-push ke GitHub
# from src.gpu_cupy import run_gpu_benchmark
# run_gpu_benchmark(data_dir="verified/topik_a", out_csv=out_csv, mesin="nailacolab_t4")
