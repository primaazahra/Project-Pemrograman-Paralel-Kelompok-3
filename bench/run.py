
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import sys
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
REPO_ROOT = Path(__file__).resolve().parent.parent


def ensure_csv_header(csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with open(
            csv_path,
            mode="w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=CSV_COLUMNS,
            )
            writer.writeheader()


def run_cpu():
    print("[MODE CPU] Menjalankan benchmark CPU...")

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from src.cpu_parallel import run_cpu_benchmark

    out_csv = RAW_DIR / "cpu_results.csv"

    if out_csv.exists() and out_csv.stat().st_size > 0:
        raise SystemExit(
            f"Error: {out_csv} sudah ada.\n"
            "Arsipkan CSV lama terlebih dahulu agar data tidak tercampur."
        )

    out_path = run_cpu_benchmark(
        data_dir=REPO_ROOT / "verified/topik_a",
        out_csv=out_csv,
    )

    print(f"[SELESAI] Benchmark CPU selesai: {out_path}")


def run_gpu():
    print("[MODE GPU] Menyiapkan benchmark GPU CuPy...")

    out_csv = RAW_DIR / "gpu_results.csv"
    data_dir = REPO_ROOT / "verified/topik_a"

    try:
        import cupy as cp  # noqa: F401
    except ImportError:
        raise SystemExit(
            "Error: CuPy tidak ditemukan. "
            "Jalankan mode GPU di Google Colab T4."
        )

    stream_path = data_dir / "iq_stream_10M_complex64.npy"

    if not stream_path.exists():
        raise SystemExit(
            f"Error: Dataset tidak ditemukan: {stream_path}"
        )

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from src.gpu_cupy import run_gpu_benchmark

    if out_csv.exists():
        out_csv.unlink()

    out_path = run_gpu_benchmark(
        data_dir=data_dir,
        out_csv=out_csv,
        mesin="nailacolab_t4",
    )

    print(f"[SELESAI] Benchmark GPU selesai: {out_path}")


def run_analyze():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    print("[MODE ANALYZE] Menggabungkan CSV dan menghitung metrik...")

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
        raise SystemExit(
            "Error: Tidak ada file CSV untuk dianalisis."
        )

    df = pd.concat(dfs, ignore_index=True)

    missing_columns = [
        col for col in CSV_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise SystemExit(
            f"Error: Kolom CSV tidak lengkap: {missing_columns}"
        )

    df_ukur = df[df["fase"] == "ukur"].copy()

    if df_ukur.empty:
        raise SystemExit(
            "Error: Tidak ada baris dengan fase == 'ukur'."
        )

    numeric_columns = [
        "N",
        "p",
        "t_total_s",
        "t_h2d_s",
        "t_kernel_s",
        "t_d2h_s",
    ]

    for col in numeric_columns:
        df_ukur[col] = pd.to_numeric(
            df_ukur[col],
            errors="coerce",
        )

    # Kolom p_key digunakan untuk membedakan konfigurasi CPU dan GPU.
    # Konversi ke string dilakukan sebelum mengisi nilai kosong.
    df_ukur["p_key"] = (
        df_ukur["p"]
        .astype("string")
        .fillna("gpu")
    )

    stats = (
        df_ukur.groupby(
            [
                "operasi",
                "implementasi",
                "N",
                "p_key",
            ],
            as_index=False,
        )
        .agg(
            n_run=("t_total_s", "count"),
            median_total_s=("t_total_s", "median"),
            mean_total_s=("t_total_s", "mean"),
            std_total_s=("t_total_s", "std"),
            median_kernel_s=("t_kernel_s", "median"),
        )
    )

    stats_path = Path("results/summary_stats.csv")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(stats_path, index=False)

    print(f"- Ringkasan statistik: {stats_path}")

    # Baseline sequential dan implementasi parallel.
    mapping_seq = {
        "fft": ("numpy_seq", "scipy_fft"),
        "korelasi": ("loop_seq", "numba_prange"),
    }

    scaling_rows = []

    for op, (seq_impl, par_impl) in mapping_seq.items():

        n_values = sorted(
            stats.loc[
                stats["operasi"] == op,
                "N",
            ].unique()
        )

        for n_val in n_values:

            sub_seq = stats[
                (stats["operasi"] == op)
                & (stats["implementasi"] == seq_impl)
                & (stats["N"] == n_val)
            ]

            sub_par = stats[
                (stats["operasi"] == op)
                & (stats["implementasi"] == par_impl)
                & (stats["N"] == n_val)
            ]

            if sub_seq.empty or sub_par.empty:
                continue

            t_seq = sub_seq["median_total_s"].iloc[0]

            # Perbaikan utama:
            # Cari baseline p=1 menggunakan konversi numerik,
            # sehingga nilai "1" maupun "1.0" dapat dikenali.
            p_numeric = pd.to_numeric(
                sub_par["p_key"],
                errors="coerce",
            )

            p1_row = sub_par[p_numeric == 1]

            t_p1 = (
                p1_row["median_total_s"].iloc[0]
                if not p1_row.empty
                else np.nan
            )

            if pd.isna(t_p1):
                print(
                    f"[PERINGATAN] Baseline p=1 tidak ditemukan: "
                    f"{op}, N={n_val}"
                )

            for _, row in sub_par.iterrows():

                p = pd.to_numeric(
                    row["p_key"],
                    errors="coerce",
                )

                if pd.isna(p):
                    continue

                p = int(p)
                tp = row["median_total_s"]

                if tp <= 0 or pd.isna(tp):
                    continue

                # Absolute speedup:
                # Sequential baseline dibandingkan CPU parallel.
                s_abs = (
                    t_seq / tp
                    if pd.notna(t_seq) and t_seq > 0
                    else np.nan
                )

                # Relative speedup:
                # CPU parallel p=1 dibandingkan CPU parallel p.
                s_rel = (
                    t_p1 / tp
                    if pd.notna(t_p1) and t_p1 > 0
                    else np.nan
                )

                e_abs = (
                    s_abs / p
                    if pd.notna(s_abs) and p > 0
                    else np.nan
                )

                e_rel = (
                    s_rel / p
                    if pd.notna(s_rel) and p > 0
                    else np.nan
                )

                # Karp-Flatt relatif hanya valid untuk p > 1.
                if (
                    p > 1
                    and pd.notna(s_rel)
                    and s_rel > 0
                ):
                    kf_rel = (
                        (1.0 / s_rel) - (1.0 / p)
                    ) / (
                        1.0 - (1.0 / p)
                    )
                else:
                    kf_rel = np.nan

                scaling_rows.append({
                    "operasi": op,
                    "N": n_val,
                    "p": p,
                    "t_seq_s": t_seq,
                    "t_p1_s": t_p1,
                    "t_p_s": tp,
                    "S_abs": s_abs,
                    "E_abs": e_abs,
                    "S_rel": s_rel,
                    "E_rel": e_rel,
                    "KF_rel": kf_rel,
                })

    scaling_df = pd.DataFrame(scaling_rows)

    scaling_path = Path("results/scaling_metrics.csv")
    scaling_df.to_csv(scaling_path, index=False)

    print(f"- Metrik scaling: {scaling_path}")

    # Pengaturan grafik.
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
    })

    gpu_map = {
        "fft": "cupy_fft",
        "korelasi": "cupy_korelasi",
    }

    # Grafik perbandingan waktu eksekusi.
    for op, (seq_impl, par_impl) in mapping_seq.items():

        fig, ax = plt.subplots(
            figsize=(3.5, 2.6),
            dpi=300,
        )

        sub_op = stats[
            stats["operasi"] == op
        ]

        s_seq = sub_op[
            sub_op["implementasi"] == seq_impl
        ].sort_values("N")

        if not s_seq.empty:
            ax.loglog(
                s_seq["N"],
                s_seq["median_total_s"],
                "o-",
                label="CPU Sequential",
            )

        s_cpu = sub_op[
            sub_op["implementasi"] == par_impl
        ].copy()

        if not s_cpu.empty:

            s_cpu["p_num"] = pd.to_numeric(
                s_cpu["p_key"],
                errors="coerce",
            )

            max_p = int(s_cpu["p_num"].max())

            s_cpu_max = s_cpu[
                s_cpu["p_num"] == max_p
            ].sort_values("N")

            ax.loglog(
                s_cpu_max["N"],
                s_cpu_max["median_total_s"],
                "s-",
                label=f"CPU Parallel (p={max_p})",
            )

        s_gpu = sub_op[
            sub_op["implementasi"] == gpu_map[op]
        ].sort_values("N")

        if not s_gpu.empty:

            ax.loglog(
                s_gpu["N"],
                s_gpu["median_total_s"],
                "^-",
                label="GPU Total (H2D+Kernel+D2H)",
            )

            kernel = s_gpu.dropna(
                subset=["median_kernel_s"]
            )

            if not kernel.empty:
                ax.loglog(
                    kernel["N"],
                    kernel["median_kernel_s"],
                    "v--",
                    label="GPU Kernel",
                )

        ax.set_xlabel("Ukuran Sinyal N (sampel)")
        ax.set_ylabel("Waktu Eksekusi Median (s)")

        ax.grid(
            True,
            which="both",
            linestyle="--",
            linewidth=0.4,
            alpha=0.6,
        )

        ax.legend(
            loc="best",
            frameon=True,
        )

        fig.tight_layout()

        out_fig = PLOTS_DIR / f"loglog_{op}.png"

        fig.savefig(
            out_fig,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"- Grafik tersimpan: {out_fig}")

    # Grafik strong scaling pada ukuran N terbesar.
    if not scaling_df.empty:

        max_n = scaling_df["N"].max()

        sub_n = scaling_df[
            scaling_df["N"] == max_n
        ]

        for op in sub_n["operasi"].unique():

            d_op = sub_n[
                sub_n["operasi"] == op
            ].sort_values("p")

            fig, axes = plt.subplots(
                1,
                3,
                figsize=(7.0, 2.2),
                dpi=300,
            )

            # Relative speedup.
            axes[0].plot(
                d_op["p"],
                d_op["S_rel"],
                "s--",
                label="Relative Speedup",
            )

            axes[0].plot(
                d_op["p"],
                d_op["p"],
                "k:",
                linewidth=0.8,
                label="Ideal Speedup",
            )

            axes[0].set_xlabel("Jumlah Thread p")
            axes[0].set_ylabel("Relative Speedup S(p)")
            axes[0].legend()
            axes[0].grid(
                True,
                linestyle="--",
                linewidth=0.4,
            )

            # Relative efficiency.
            axes[1].plot(
                d_op["p"],
                d_op["E_rel"],
                "s--",
                label="Relative Efficiency",
            )

            axes[1].axhline(
                1.0,
                color="gray",
                linestyle=":",
            )

            axes[1].set_xlabel("Jumlah Thread p")
            axes[1].set_ylabel("Relative Efficiency E(p)")
            axes[1].legend()
            axes[1].grid(
                True,
                linestyle="--",
                linewidth=0.4,
            )

            # Relative Karp-Flatt.
            d_kf = d_op[
                d_op["p"] > 1
            ]

            if not d_kf.empty:
                axes[2].plot(
                    d_kf["p"],
                    d_kf["KF_rel"],
                    "s--",
                    label="Relative Karp-Flatt",
                )

            axes[2].set_xlabel("Jumlah Thread p")
            axes[2].set_ylabel("Karp-Flatt e")
            axes[2].legend()
            axes[2].grid(
                True,
                linestyle="--",
                linewidth=0.4,
            )

            fig.tight_layout()

            out_fig = (
                PLOTS_DIR
                / f"scaling_{op}_N{max_n}.png"
            )

            fig.savefig(
                out_fig,
                bbox_inches="tight",
            )

            plt.close(fig)

            print(f"- Grafik tersimpan: {out_fig}")

    print(
        "[SELESAI] Analisis CSV dan grafik berhasil dibuat."
    )


def main():

    parser = argparse.ArgumentParser(
        description="Benchmark Harness Topik A (CPU Multi-Core vs GPU)"
    )

    parser.add_argument(
        "--mode",
        choices=["cpu", "gpu", "analyze"],
        required=True,
        help="Pilih mode: cpu, gpu, atau analyze.",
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
