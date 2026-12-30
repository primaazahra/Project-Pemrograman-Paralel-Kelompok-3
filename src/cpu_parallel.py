
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import scipy.fft
from numba import (
    njit,
    prange,
    set_num_threads,
    get_num_threads,
)

from src.sequential import fft_seq, korelasi_seq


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

SIZES = (10_000, 100_000, 1_000_000, 10_000_000)
THREADS = (1, 2, 4, 8)
TEMPLATE_LEN = 128
MEASURE_RUNS = 5
WARMUP_RUNS = 1
MACHINE = "laptop_elsa"


@njit(parallel=True)
def korelasi_parallel(x, template):
    """
    Valid cross-correlation kompleks menggunakan Numba prange.
    Setiap indeks output dihitung secara independen.
    """
    n_out = len(x) - len(template) + 1
    result = np.empty(n_out, dtype=np.complex64)

    for i in prange(n_out):
        total = 0.0 + 0.0j

        for j in range(len(template)):
            total += x[i + j] * np.conj(template[j])

        result[i] = total

    return result


def relative_l2_error(reference, result):
    reference = np.asarray(reference, dtype=np.complex128)
    result = np.asarray(result, dtype=np.complex128)

    denominator = np.linalg.norm(reference)

    if denominator == 0:
        return float(np.linalg.norm(result))

    return float(
        np.linalg.norm(reference - result) / denominator
    )


def check_correctness(reference, result, operation, n, p):
    error = relative_l2_error(reference, result)

    if not np.isfinite(error) or error >= 1e-4:
        raise RuntimeError(
            f"{operation} correctness gagal: "
            f"N={n}, p={p}, relative_error={error:.8e}"
        )

    return error


def load_stream(data_dir):
    path = Path(data_dir) / "iq_stream_10M_complex64.npy"

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {path}"
        )

    stream = np.load(path, mmap_mode="r")

    if stream.ndim != 1 or stream.dtype != np.complex64:
        raise ValueError(
            "Dataset harus berupa array 1D complex64."
        )

    if len(stream) < max(SIZES):
        raise ValueError(
            "Panjang dataset lebih kecil dari ukuran eksperimen."
        )

    return stream


def append_rows(out_csv, rows):
    path = Path(out_csv)
    path.parent.mkdir(parents=True, exist_ok=True)

    write_header = (
        not path.exists() or path.stat().st_size == 0
    )

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS,
        )

        if write_header:
            writer.writeheader()

        writer.writerows(rows)


def timed_call(function, *args):
    start = time.perf_counter()
    result = function(*args)
    elapsed = time.perf_counter() - start

    return result, elapsed


def make_row(
    operasi,
    implementasi,
    n,
    p,
    run_id,
    fase,
    t_total_s="",
    t_cold_start_s="",
):
    return {
        "operasi": operasi,
        "implementasi": implementasi,
        "N": n,
        "p": p,
        "run_id": run_id,
        "fase": fase,
        "t_total_s": t_total_s,
        "t_h2d_s": "",
        "t_kernel_s": "",
        "t_d2h_s": "",
        "t_cold_start_s": t_cold_start_s,
        "mesin": MACHINE,
    }


def run_cpu_benchmark(
    data_dir=Path("verified/topik_a"),
    out_csv=Path("results/raw/cpu_results.csv"),
    sizes=SIZES,
    measure_runs=MEASURE_RUNS,
):
    stream = load_stream(data_dir)

    original_threads = get_num_threads()

    template = np.ascontiguousarray(
        stream[:TEMPLATE_LEN],
        dtype=np.complex64,
    )

    sizes = tuple(sizes)

    if measure_runs < 5:
        raise ValueError(
            "Jumlah pengukuran minimal 5 kali."
        )

    rows = []

    print("Dataset berhasil dimuat.")
    print("Ukuran eksperimen:", sizes)
    print("Jumlah pengukuran:", measure_runs)
    print("Jumlah thread awal:", original_threads)

    try:
        for n in sizes:
            print(f"\n===== N = {n:,} =====")

            x = np.ascontiguousarray(
                stream[:n],
                dtype=np.complex64,
            )

            if len(x) < len(template):
                raise ValueError(
                    "Ukuran sinyal lebih kecil dari template."
                )

            # ==========================================
            # 1. FFT SEQUENTIAL
            # ==========================================

            print("[FFT] Baseline NumPy")

            reference_fft = fft_seq(x)

            # Warm-up
            _, _ = timed_call(fft_seq, x)

            rows.append(
                make_row(
                    "fft",
                    "numpy_seq",
                    n,
                    1,
                    "warmup",
                    "warmup",
                )
            )

            for run in range(1, measure_runs + 1):
                _, elapsed = timed_call(fft_seq, x)

                rows.append(
                    make_row(
                        "fft",
                        "numpy_seq",
                        n,
                        1,
                        run,
                        "ukur",
                        elapsed,
                    )
                )

            # ==========================================
            # 2. KORELASI SEQUENTIAL
            # ==========================================

            print("[KORELASI] Baseline sequential")

            reference_corr = korelasi_seq(
                x,
                template,
            )

            # Warm-up
            _, _ = timed_call(
                korelasi_seq,
                x,
                template,
            )

            rows.append(
                make_row(
                    "korelasi",
                    "loop_seq",
                    n,
                    1,
                    "warmup",
                    "warmup",
                )
            )

            for run in range(1, measure_runs + 1):
                _, elapsed = timed_call(
                    korelasi_seq,
                    x,
                    template,
                )

                rows.append(
                    make_row(
                        "korelasi",
                        "loop_seq",
                        n,
                        1,
                        run,
                        "ukur",
                        elapsed,
                    )
                )

            # ==========================================
            # 3. FFT PARALLEL - SCIPY
            # ==========================================

            for p in THREADS:
                print(f"[FFT] SciPy workers={p}")

                def fft_function():
                    return scipy.fft.fft(
                        x,
                        workers=p,
                    )

                # Warm-up
                warm_result = fft_function()

                error = check_correctness(
                    reference_fft,
                    warm_result,
                    "FFT",
                    n,
                    p,
                )

                print(
                    f"  Warm-up correctness: "
                    f"{error:.8e}"
                )

                rows.append(
                    make_row(
                        "fft",
                        "scipy_fft",
                        n,
                        p,
                        "warmup",
                        "warmup",
                    )
                )

                for run in range(1, measure_runs + 1):
                    result, elapsed = timed_call(
                        fft_function
                    )

                    check_correctness(
                        reference_fft,
                        result,
                        "FFT",
                        n,
                        p,
                    )

                    rows.append(
                        make_row(
                            "fft",
                            "scipy_fft",
                            n,
                            p,
                            run,
                            "ukur",
                            elapsed,
                        )
                    )

            # ==========================================
            # 4. KORELASI PARALLEL - NUMBA
            # ==========================================

            for p in THREADS:
                # Atur jumlah thread Numba sesuai konfigurasi eksperimen.
                set_num_threads(p)

                # Verifikasi jumlah thread yang benar-benar aktif.
                actual_threads = get_num_threads()

                print(
                    f"[KORELASI] Target threads={p}, "
                    f"Actual threads={actual_threads}"
                )

                if actual_threads != p:
                    raise RuntimeError(
                        f"Jumlah thread Numba tidak sesuai: "
                        f"target={p}, aktual={actual_threads}"
                    )

                # Cold JIT compilation.
                # Hanya dilakukan sekali pada konfigurasi
                # pertama agar waktu kompilasi tidak tercampur
                # dengan pengukuran warm execution.
                if n == sizes[0] and p == THREADS[0]:
                    _, cold_elapsed = timed_call(
                        korelasi_parallel,
                        x,
                        template,
                    )

                    rows.append(
                        make_row(
                            "korelasi",
                            "numba_prange",
                            n,
                            p,
                            "jit",
                            "cold_start_jit",
                            t_cold_start_s=cold_elapsed,
                        )
                    )

                # Warm-up
                warm_result = korelasi_parallel(
                    x,
                    template,
                )

                error = check_correctness(
                    reference_corr,
                    warm_result,
                    "Korelasi",
                    n,
                    p,
                )

                print(
                    f"  Warm-up correctness: "
                    f"{error:.8e}"
                )

                rows.append(
                    make_row(
                        "korelasi",
                        "numba_prange",
                        n,
                        p,
                        "warmup",
                        "warmup",
                    )
                )

                for run in range(1, measure_runs + 1):
                    result, elapsed = timed_call(
                        korelasi_parallel,
                        x,
                        template,
                    )

                    check_correctness(
                        reference_corr,
                        result,
                        "Korelasi",
                        n,
                        p,
                    )

                    rows.append(
                        make_row(
                            "korelasi",
                            "numba_prange",
                            n,
                            p,
                            run,
                            "ukur",
                            elapsed,
                        )
                    )

            # Simpan setiap ukuran N setelah selesai.
            append_rows(out_csv, rows)
            rows.clear()

            print(
                f"[SELESAI] N={n:,} berhasil disimpan."
            )

    finally:
        set_num_threads(original_threads)

    print(f"\nBenchmark selesai: {out_csv}")
    return Path(out_csv)


if __name__ == "__main__":
    run_cpu_benchmark()
