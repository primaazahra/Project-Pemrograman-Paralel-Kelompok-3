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
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    print("[MODE ANALYZE] Menggabungkan CSV & menghitung metrik...")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    cpu_csv = RAW_DIR / "cpu_results.csv"
    gpu_csv = RAW_DIR / "gpu_results.csv"

    dfs = []
    for path in (cpu_csv, gpu_csv):
        if path.exists():
            dfs.append(pd.read_csv(path))
            print(f"- Membaca {path}")
        else:
            print(f"- [LEWAT] {path} belum ditemukan")

    if not dfs:
        raise SystemExit("Error: Tidak ada file CSV di results/raw/ untuk dianalisis.")

    df = pd.concat(dfs, ignore_index=True)

    df_ukur = df[df["fase"] == "ukur"].copy()
    if df_ukur.empty:
        raise SystemExit("Error: Tidak ada baris dengan fase == 'ukur'.")

    for col in ("t_total_s", "t_h2d_s", "t_kernel_s", "t_d2h_s"):
        df_ukur[col] = pd.to_numeric(df_ukur[col], errors="coerce")

    df_ukur["p_key"] = df_ukur["p"].fillna("gpu").astype(str)

    stats = (
        df_ukur.groupby(["operasi", "implementasi", "N", "p_key"], as_index=False)
        .agg(
            n_run=("t_total_s", "count"),
            median_total_s=("t_total_s", "median"),
            mean_total_s=("t_total_s", "mean"),
            std_total_s=("t_total_s", "std"),
            median_kernel_s=("t_kernel_s", "median"),
        )
    )
    stats_path = Path("results/summary_stats.csv")
    stats.to_csv(stats_path, index=False)
    print(f"- Ringkasan statistik disimpan ke: {stats_path}")

    scaling_rows = []
    mapping_seq = {"fft": ("numpy_seq", "scipy_fft"), "korelasi": ("loop_seq", "numba_prange")}

    for op, (seq_impl, par_impl) in mapping_seq.items():
        for n_val in sorted(stats["N"].unique()):
            sub_seq = stats[(stats["operasi"] == op) & (stats["implementasi"] == seq_impl) & (stats["N"] == n_val)]
            sub_par = stats[(stats["operasi"] == op) & (stats["implementasi"] == par_impl) & (stats["N"] == n_val)]
            if sub_seq.empty or sub_par.empty:
                continue

            t1_abs = sub_seq["median_total_s"].values[0]
            p1_row = sub_par[sub_par["p_key"].isin(["1", "1.0"])]
            t1_rel = p1_row["median_total_s"].values[0] if not p1_row.empty else np.nan

            for _, row in sub_par.iterrows():
                p = int(float(row["p_key"]))
                tp = row["median_total_s"]
                s_abs = t1_abs / tp
                s_rel = (t1_rel / tp) if not np.isnan(t1_rel) else np.nan
                e_abs = s_abs / p
                e_rel = (s_rel / p) if not np.isnan(s_rel) else np.nan
                kf_abs = ((1.0 / s_abs) - (1.0 / p)) / (1.0 - (1.0 / p)) if p > 1 else np.nan
                kf_rel = ((1.0 / s_rel) - (1.0 / p)) / (1.0 - (1.0 / p)) if (p > 1 and not np.isnan(s_rel)) else np.nan

                scaling_rows.append({
                    "operasi": op, "N": n_val, "p": p,
                    "t_p_s": tp, "S_abs": s_abs, "E_abs": e_abs, "KF_abs": kf_abs,
                    "S_rel": s_rel, "E_rel": e_rel, "KF_rel": kf_rel,
                })

    scaling_df = pd.DataFrame(scaling_rows)
    scaling_path = Path("results/scaling_metrics.csv")
    scaling_df.to_csv(scaling_path, index=False)
    print(f"- Metrik speedup/efisiensi/Karp-Flatt disimpan ke: {scaling_path}")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
    })

    gpu_map = {"fft": "cupy_fft", "korelasi": "cupy_korelasi"}
    for op, (seq_impl, par_impl) in mapping_seq.items():
        fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
        sub_op = stats[stats["operasi"] == op]

        s_seq = sub_op[sub_op["implementasi"] == seq_impl].sort_values("N")
        if not s_seq.empty:
            ax.loglog(s_seq["N"], s_seq["median_total_s"], "o-", label="Sekuensial")

        s_cpu = sub_op[sub_op["implementasi"] == par_impl].copy()
        if not s_cpu.empty:
            max_p = max(int(float(x)) for x in s_cpu["p_key"].unique())
            s_cpu_max = s_cpu[s_cpu["p_key"].isin([str(max_p), f"{max_p}.0"])].sort_values("N")
            ax.loglog(s_cpu_max["N"], s_cpu_max["median_total_s"], "s-", label=f"CPU Paralel (p={max_p})")

        s_gpu = sub_op[sub_op["implementasi"] == gpu_map[op]].sort_values("N")
        if not s_gpu.empty:
            ax.loglog(s_gpu["N"], s_gpu["median_total_s"], "^-", label="GPU (H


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
