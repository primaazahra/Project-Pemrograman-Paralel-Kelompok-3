
import os
import sys
import csv
import time
from pathlib import Path

# Kunci jumlah thread sebelum NumPy diimpor.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

# Menambahkan folder utama proyek ke Python path.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.rml_batch import (
    load_radioml_frames,
    load_synth_frames,
    corr_seq_batch,
)

# Konfigurasi benchmark
DATA_DIR = ROOT / "verified" / "topik_a"
OUT_CSV = ROOT / "results" / "raw" / "rml_seq_results.csv"

TEMPLATE_INDEX = 199000
TOLERANCE = 1e-4
MEASURE_RUNS = 5
CHUNK_SIZE = 8192
MACHINE = "laptop_fathiya"

COLUMNS = [
    "dataset",
    "K",
    "implementasi",
    "p",
    "fase",
    "median_total_s",
    "mean_total_s",
    "std_total_s",
    "rel_l2_c128",
    "pass_1e4",
    "has_template",
    "template_score",
    "template_is_max",
    "mesin",
]


def relative_error_chunked(z, template, result):
    """Menghitung galat relatif menggunakan referensi complex128."""
    error_squared = 0.0
    reference_squared = 0.0

    template_128 = template.astype(np.complex128)

    for start in range(0, len(z), CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, len(z))

        z128 = z[start:end].astype(np.complex128)

        reference = np.einsum(
            "kj,j->k",
            z128,
            np.conj(template_128),
        )

        difference = reference - result[start:end].astype(np.complex128)

        error_squared += float(np.sum(np.abs(difference) ** 2))
        reference_squared += float(np.sum(np.abs(reference) ** 2))

    if reference_squared == 0:
        return 0.0 if error_squared == 0 else float("inf")

    return float(np.sqrt(error_squared / reference_squared))


def benchmark_dataset(dataset_name, frames, template, k_values):
    rows = []

    for k in k_values:
        print(f"\nDataset: {dataset_name} | K = {k}")

        z = frames[:k]

        # 1 kali warm-up
        start = time.perf_counter()
        warm_result = corr_seq_batch(z, template)
        warm_time = time.perf_counter() - start

        warm_error = relative_error_chunked(
            z, template, warm_result
        )

        if warm_error >= TOLERANCE:
            raise RuntimeError(
                f"Validasi warm-up gagal: {dataset_name}, K={k}"
            )

        has_template = (
            dataset_name == "radioml_2016_10a"
            and k > TEMPLATE_INDEX
        )

        rows.append({
            "dataset": dataset_name,
            "K": k,
            "implementasi": "rml_seq",
            "p": 1,
            "fase": "warmup",
            "median_total_s": warm_time,
            "mean_total_s": warm_time,
            "std_total_s": 0.0,
            "rel_l2_c128": warm_error,
            "pass_1e4": True,
            "has_template": has_template,
            "template_score": "",
            "template_is_max": "",
            "mesin": MACHINE,
        })

        # 5 kali pengukuran
        times = []
        final_result = None

        for run in range(MEASURE_RUNS):
            start = time.perf_counter()

            final_result = corr_seq_batch(z, template)

            elapsed = time.perf_counter() - start
            times.append(elapsed)

            print(f"Run {run + 1}: {elapsed:.8f} s")

        # Validasi hasil pengukuran
        error = relative_error_chunked(
            z, template, final_result
        )

        passed = error < TOLERANCE

        if not passed:
            raise RuntimeError(
                f"Validasi gagal: {dataset_name}, K={k}, "
                f"error={error}"
            )

        template_score = ""
        template_is_max = ""

        if has_template:
            template_score = float(
                abs(final_result[TEMPLATE_INDEX])
            )

            template_is_max = bool(
                np.argmax(np.abs(final_result)) == TEMPLATE_INDEX
            )

        median_time = float(np.median(times))
        mean_time = float(np.mean(times))
        std_time = float(np.std(times, ddof=1))

        rows.append({
            "dataset": dataset_name,
            "K": k,
            "implementasi": "rml_seq",
            "p": 1,
            "fase": "ukur",
            "median_total_s": median_time,
            "mean_total_s": mean_time,
            "std_total_s": std_time,
            "rel_l2_c128": error,
            "pass_1e4": passed,
            "has_template": has_template,
            "template_score": template_score,
            "template_is_max": template_is_max,
            "mesin": MACHINE,
        })

        print(f"Median : {median_time:.8f} s")
        print(f"Mean   : {mean_time:.8f} s")
        print(f"Std    : {std_time:.8f} s")
        print(f"Error  : {error:.3e}")
        print(f"PASS   : {passed}")

    return rows


def main():
    print("========================================")
    print("SEQUENTIAL BATCH CORRELATION BENCHMARK")
    print("========================================")

    # Memuat RadioML dan memverifikasi SHA-256.
    print("\nMemuat dataset RadioML...")

    z_rml, template, idx, keys = load_radioml_frames(
        DATA_DIR / "RML2016.10a_dict.pkl"
    )

    if idx != TEMPLATE_INDEX:
        raise RuntimeError(
            f"Indeks template salah: {idx}"
        )

    print("RadioML:", z_rml.shape)
    print("Template index:", idx)
    print("Jumlah key:", len(keys))

    # Memuat dataset sintetis.
    print("\nMemuat dataset sintetis...")

    z_synth = load_synth_frames(
        DATA_DIR / "frames_sintetis_N2x128.npz"
    )

    print("Sintetis:", z_synth.shape)

    # Menjalankan benchmark.
    rows = []

    rows.extend(
        benchmark_dataset(
            "radioml_2016_10a",
            z_rml,
            template,
            [1000, 10000, 100000, 220000],
        )
    )

    rows.extend(
        benchmark_dataset(
            "frames_sintetis_npz",
            z_synth,
            template,
            [1000, 10000, 15000],
        )
    )

    # Menyimpan hasil ke CSV.
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    if OUT_CSV.exists():
        raise FileExistsError(
            f"File sudah ada: {OUT_CSV}. "
            "Jangan menimpa hasil lama tanpa memeriksanya."
        )

    with open(
        OUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=COLUMNS,
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n========================================")
    print("BENCHMARK SELESAI")
    print("Jumlah baris:", len(rows))
    print("CSV:", OUT_CSV)
    print("Semua validasi berhasil.")
    print("========================================")


if __name__ == "__main__":
    main()
