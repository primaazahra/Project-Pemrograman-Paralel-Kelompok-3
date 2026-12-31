"""Validasi galat relatif L2 GPU (10^4 - 10^7) dan ukur overhead kernel noop CUDA.

Skrip ini diadaptasi dari sel notebook Colab `nailacolab_t4.ipynb`
(saat dijalankan di Colab pada 31 Des 2026 menggunakan path /content/...)
yang menghasilkan `results/gpu_correctness_validation.csv` serta pengukuran
overhead peluncuran kernel kosong CUDA (`noop`).
"""

import csv
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np
from scipy.signal import correlate as sp_correlate

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.gpu_cupy import (
    build_valid_corr_kernel,
    load_verified_stream,
    relative_l2_error,
    run_corr_valid_gpu,
    run_fft_gpu,
)


def main() -> None:
    # 1. Validasi galat relatif L2 GPU (10^4 - 10^7, M = 128)
    data_dir = REPO_ROOT / "verified" / "topik_a"
    stream = load_verified_stream(data_dir)
    M = 128
    h = np.ascontiguousarray(stream[:M], dtype=np.complex64)
    h_128 = h.astype(np.complex128)
    kernel = build_valid_corr_kernel(cp, M)

    out_val = REPO_ROOT / "results" / "gpu_correctness_validation.csv"
    out_val.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for N in (10_000, 100_000, 1_000_000, 10_000_000):
        x = np.ascontiguousarray(stream[:N], dtype=np.complex64)
        x_128 = x.astype(np.complex128)

        y_fft_ref = np.fft.fft(x_128)
        y_fft_gpu, _ = run_fft_gpu(x)
        err_fft = relative_l2_error(y_fft_ref, y_fft_gpu)
        rows.append({
            "operasi": "fft",
            "implementasi": "cupy_fft",
            "N": N,
            "M": "",
            "ref_dtype": "complex128",
            "rel_l2_error": f"{err_fft:.6e}",
            "tol": "1e-4",
            "status": "Lolos" if err_fft < 1e-4 else "Gagal",
            "mesin": "nailacolab_t4",
        })

        y_corr_ref = sp_correlate(x_128, h_128, mode="valid", method="fft")
        y_corr_gpu, _ = run_corr_valid_gpu(x, h, kernel=kernel)
        err_corr = relative_l2_error(y_corr_ref, y_corr_gpu)
        rows.append({
            "operasi": "korelasi",
            "implementasi": "cupy_korelasi",
            "N": N,
            "M": M,
            "ref_dtype": "complex128",
            "rel_l2_error": f"{err_corr:.6e}",
            "tol": "1e-4",
            "status": "Lolos" if err_corr < 1e-4 else "Gagal",
            "mesin": "nailacolab_t4",
        })
        print(
            f"N={N:>10d} | FFT err={err_fft:.3e} ({rows[-2]['status']}) "
            f"| Corr err={err_corr:.3e} ({rows[-1]['status']})"
        )

    with open(out_val, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Disimpan:", out_val)

    # 2. Ukur overhead peluncuran kernel kosong CUDA (noop)
    noop_kernel = cp.RawKernel(r'extern "C" __global__ void noop() {}', "noop")
    for _ in range(5):
        noop_kernel((1,), (1,), ())
    cp.cuda.Stream.null.synchronize()

    noop_gpu_ms, noop_host_ms = [], []
    for _ in range(50):
        s, e = cp.cuda.Event(), cp.cuda.Event()
        t0 = time.perf_counter()
        s.record()
        noop_kernel((1,), (1,), ())
        e.record()
        e.synchronize()
        t1 = time.perf_counter()
        noop_gpu_ms.append(float(cp.cuda.get_elapsed_time(s, e)))
        noop_host_ms.append((t1 - t0) * 1000.0)

    for label, arr in [
        ("GPU event", np.array(noop_gpu_ms)),
        ("Host+sync", np.array(noop_host_ms)),
    ]:
        print(
            f"Noop ({label}, 50 run): median={np.median(arr):.6f} ms "
            f"({np.median(arr)*1e3:.2f} us) "
            f"| mean={np.mean(arr):.6f} ± {np.std(arr, ddof=1):.6f} ms"
        )


if __name__ == "__main__":
    main()
