import csv
from pathlib import Path
import random

CSV_COLUMNS = [
    "operasi", "implementasi", "N", "p", "run_id", "fase",
    "t_total_s", "t_h2d_s", "t_kernel_s", "t_d2h_s", "t_cold_start_s", "mesin"
]
RAW = Path("results/raw")
RAW.mkdir(parents=True, exist_ok=True)
random.seed(42)

Ns = [10000, 100000, 1000000, 10000000]
Ps = [1, 2, 4, 8]

# 1. Dummy CPU
with open(RAW / "cpu_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
    w.writeheader()
    for op, seq_impl, par_impl in [("fft", "numpy_seq", "scipy_fft"), ("korelasi", "loop_seq", "numba_prange")]:
        for N in Ns:
            base_t = 0.0005 * (N / 10000)
            for r in range(1, 6):
                w.writerow({
                    "operasi": op, "implementasi": seq_impl, "N": N, "p": 1, "run_id": r, "fase": "ukur",
                    "t_total_s": round(base_t * random.uniform(0.95, 1.05), 6),
                    "t_h2d_s": "", "t_kernel_s": "", "t_d2h_s": "", "t_cold_start_s": "", "mesin": "laptop_elsa"
                })
            for p in Ps:
                tp = base_t / (p ** 0.75)
                for r in range(1, 6):
                    w.writerow({
                        "operasi": op, "implementasi": par_impl, "N": N, "p": p, "run_id": r, "fase": "ukur",
                        "t_total_s": round(tp * random.uniform(0.95, 1.05), 6),
                        "t_h2d_s": "", "t_kernel_s": "", "t_d2h_s": "", "t_cold_start_s": "", "mesin": "laptop_elsa"
                    })

# 2. Dummy GPU
with open(RAW / "gpu_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
    w.writeheader()
    for op, gpu_impl in [("fft", "cupy_fft"), ("korelasi", "cupy_korelasi")]:
        for N in Ns:
            t_h2d = 0.001 + 0.00005 * (N / 10000)
            t_ker = 0.0002 + 0.00003 * (N / 10000)
            t_d2h = 0.001 + 0.00005 * (N / 10000)
            for r in range(1, 6):
                h = t_h2d * random.uniform(0.95, 1.05)
                k = t_ker * random.uniform(0.95, 1.05)
                d = t_d2h * random.uniform(0.95, 1.05)
                w.writerow({
                    "operasi": op, "implementasi": gpu_impl, "N": N, "p": "", "run_id": r, "fase": "ukur",
                    "t_total_s": round(h + k + d, 6),
                    "t_h2d_s": round(h, 6), "t_kernel_s": round(k, 6), "t_d2h_s": round(d, 6),
                    "t_cold_start_s": "", "mesin": "nailacolab_t4"
                })
print("CSV dummy selesai dibuat di results/raw/")
