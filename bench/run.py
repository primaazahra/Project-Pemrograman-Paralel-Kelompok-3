from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import subprocess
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

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "verified" / "topik_a"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results"


def _fmt_id(val: float, decimals: int = 3) -> str:
    if abs(val) < 0.5 * (10.0 ** (-decimals)):
        val = 0.0
    return f"{val:,.{decimals}f}".replace(",", " ").replace(".", ",")


def _fmt_int_sp(val: float) -> str:
    return f"{int(round(val)):,}".replace(",", " ")


def _apply_id_decimal_yaxis(ax, max_decimals: int = 4) -> None:
    """Format tick sumbu-Y linear dengan koma desimal Indonesia tanpa artefak float."""
    import numpy as np
    from matplotlib.ticker import FixedLocator, FuncFormatter

    y0, y1 = ax.get_ylim()
    lo, hi = (min(y0, y1), max(y0, y1))
    tol = (hi - lo) * 1e-9 + 1e-12
    ticks = [float(t) for t in ax.get_yticks() if lo - tol <= t <= hi + tol]
    if not ticks:
        return

    decimals = 0
    for d in range(max_decimals + 1):
        if all(abs(t - round(t, d)) <= 1e-9 for t in ticks):
            decimals = d
            break
    else:
        decimals = max_decimals

    # Cegah dua tick berbeda membulat menjadi label yang sama
    while decimals < max_decimals:
        labels = [_fmt_id(t, decimals) for t in ticks]
        if len(set(labels)) == len(labels):
            break
        decimals += 1

    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos, _d=decimals: _fmt_id(v, _d)))


def _ensure_repo_on_path() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def _resolve_paths(output_dir: Path | None) -> tuple[Path, Path, Path]:
    out_root = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    return out_root, out_root / "raw", out_root / "plots"


def ensure_csv_header(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
            writer.writeheader()


def run_cpu(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    overwrite: bool = False,
) -> str:
    _, raw_dir, _ = _resolve_paths(output_dir)
    out_csv = raw_dir / "cpu_results.csv"

    if out_csv.exists() and out_csv.stat().st_size > 0 and not overwrite:
        raise SystemExit(
            f"Error: {out_csv} sudah ada.\n"
            "Arsipkan CSV lama, gunakan --output-dir lain, atau tambahkan --overwrite "
            "agar data eksperimen utama tidak tercampur."
        )

    stream_path = Path(data_dir) / "iq_stream_10M_complex64.npy"
    if not stream_path.exists():
        raise SystemExit(f"Error: Dataset tidak ditemukan: {stream_path}")

    print("[MODE CPU] Menjalankan benchmark CPU...")
    _ensure_repo_on_path()
    from src.cpu_parallel import run_cpu_benchmark

    if overwrite and out_csv.exists():
        out_csv.unlink()

    out_path = run_cpu_benchmark(data_dir=Path(data_dir), out_csv=out_csv)
    print(f"[SELESAI] Benchmark CPU selesai: {out_path}")
    return f"SELESAI ({out_path})"


def _has_cupy_gpu() -> tuple[bool, str]:
    try:
        import cupy as cp
        n_dev = int(cp.cuda.runtime.getDeviceCount())
        if n_dev <= 0:
            return False, "CuPy terpasang, tetapi tidak ada perangkat CUDA aktif."
        return True, f"{n_dev} perangkat CUDA terdeteksi."
    except ImportError:
        return False, "CuPy tidak ditemukan (butuh lingkungan CUDA / Google Colab T4)."
    except Exception as exc:
        return False, f"Gagal mengakses CUDA: {exc}"


def run_gpu(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    overwrite: bool = False,
) -> str:
    _, raw_dir, _ = _resolve_paths(output_dir)
    out_csv = raw_dir / "gpu_results.csv"

    if out_csv.exists() and out_csv.stat().st_size > 0 and not overwrite:
        raise SystemExit(
            f"Error: {out_csv} sudah ada.\n"
            "Untuk melindungi data final GPU, skrip tidak menimpa file yang sudah ada.\n"
            "Gunakan --output-dir <folder_sementara> atau tambahkan --overwrite."
        )

    ok, reason = _has_cupy_gpu()
    if not ok:
        raise SystemExit(f"Error: {reason}")

    stream_path = Path(data_dir) / "iq_stream_10M_complex64.npy"
    if not stream_path.exists():
        raise SystemExit(f"Error: Dataset tidak ditemukan: {stream_path}")

    print("[MODE GPU] Menyiapkan benchmark GPU CuPy...")
    _ensure_repo_on_path()
    from src.gpu_cupy import run_gpu_benchmark

    if overwrite and out_csv.exists():
        out_csv.unlink()

    out_path = run_gpu_benchmark(
        data_dir=Path(data_dir),
        out_csv=out_csv,
        mesin="nailacolab_t4",
    )
    print(f"[SELESAI] Benchmark GPU selesai: {out_path}")
    return f"SELESAI ({out_path})"


def run_rml(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    overwrite: bool = False,
) -> str:
    data_dir = Path(data_dir)
    out_root, raw_dir, _ = _resolve_paths(output_dir)
    rml_pkl = data_dir / "RML2016.10a_dict.pkl"
    syn_npz = data_dir / "frames_sintetis_N2x128.npz"
    rml_module = REPO_ROOT / "bench" / "rml_batch.py"

    print("[MODE RML] Memeriksa modul dan berkas uji batch 2x128...")
    missing = []
    if not rml_module.exists():
        missing.append("bench/rml_batch.py")
    if not rml_pkl.exists():
        missing.append(str(rml_pkl))
    if not syn_npz.exists():
        missing.append(str(syn_npz))

    if missing:
        msg = "Dilewati - belum lengkap: " + ", ".join(missing)
        print(f"[LEWAT] {msg}")
        return f"LEWAT ({msg})"

    _ensure_repo_on_path()
    from bench import rml_batch

    if not hasattr(rml_batch, "run_rml_benchmark"):
        msg = "Dilewati - bench/rml_batch.py belum menyediakan fungsi run_rml_benchmark()."
        print(f"[LEWAT] {msg}")
        return f"LEWAT ({msg})"

    out_path = rml_batch.run_rml_benchmark(
        data_dir=data_dir,
        out_dir=raw_dir,
        summary_dir=out_root,
        overwrite=overwrite,
    )
    print(f"[SELESAI] Uji batch 2x128 selesai: {out_path}")
    return f"SELESAI ({out_path})"


def run_validasi(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> str:
    import pandas as pd

    out_root, raw_dir, _ = _resolve_paths(output_dir)
    print("[MODE VALIDASI] Menjalankan uji kebenaran...")

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    if str(REPO_ROOT) not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)

    results_notes: list[str] = []
    failed = False

    t_basic = REPO_ROOT / "tests" / "test_correctness.py"
    if t_basic.exists():
        proc = subprocess.run(
            [sys.executable, str(t_basic)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            print("- [LOLOS] tests/test_correctness.py")
            results_notes.append("test_correctness=LOLOS")
        else:
            print("- [GAGAL] tests/test_correctness.py")
            if proc.stdout:
                print(proc.stdout.strip())
            if proc.stderr:
                print(proc.stderr.strip())
            results_notes.append("test_correctness=GAGAL")
            failed = True
    else:
        print("- [LEWAT] tests/test_correctness.py tidak ditemukan")
        results_notes.append("test_correctness=LEWAT")

    t_cross = REPO_ROOT / "tests" / "test_cross_implementation.py"
    stream_path = Path(data_dir) / "iq_stream_10M_complex64.npy"
    if t_cross.exists() and stream_path.exists():
        proc = subprocess.run(
            [sys.executable, str(t_cross)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            print("- [LOLOS] tests/test_cross_implementation.py")
            results_notes.append("test_cross=LOLOS")
        else:
            print("- [GAGAL] tests/test_cross_implementation.py")
            if proc.stdout:
                print(proc.stdout.strip())
            if proc.stderr:
                print(proc.stderr.strip())
            results_notes.append("test_cross=GAGAL")
            failed = True
    elif t_cross.exists():
        print(f"- [LEWAT] tests/test_cross_implementation.py (dataset tidak ada: {stream_path})")
        results_notes.append("test_cross=LEWAT(no_dataset)")

    for label, fname in (
        ("CPU", "cpu_correctness_validation.csv"),
        ("GPU", "gpu_correctness_validation.csv"),
    ):
        vpath = out_root / fname
        if not vpath.exists():
            alt = DEFAULT_OUTPUT_DIR / fname
            if alt.exists() and out_root != DEFAULT_OUTPUT_DIR:
                vpath = alt
        if vpath.exists():
            vdf = pd.read_csv(vpath)
            if "status" in vdf.columns:
                n_total = len(vdf)
                n_pass = int((vdf["status"].astype(str).str.upper() == "LOLOS").sum())
                max_err = (
                    float(pd.to_numeric(vdf["galat_relatif_l2"], errors="coerce").max())
                    if "galat_relatif_l2" in vdf.columns
                    else float("nan")
                )
                print(
                    f"- [CSV {label}] {vpath}: {n_pass}/{n_total} LOLOS "
                    f"(max galat L2 = {max_err:.3e})"
                )
                results_notes.append(f"csv_{label.lower()}={n_pass}/{n_total}")
                if n_pass < n_total:
                    failed = True
            else:
                print(f"- [CSV {label}] {vpath}: {len(vdf)} baris (tanpa kolom status)")
        else:
            print(f"- [BELUM ADA] CSV validasi {label}: {out_root / fname}")
            results_notes.append(f"csv_{label.lower()}=BELUM_ADA")

    cross_log = out_root / "cross_test_log.txt"
    if cross_log.exists():
        print(f"- [ADA] Log cross-test: {cross_log}")
    else:
        print(f"- [BELUM ADA] Log cross-test: {cross_log}")

    rml_gpu_csv = raw_dir / "rml_gpu_results.csv"
    if rml_gpu_csv.exists():
        print(f"- [ADA] CSV batch RML GPU: {rml_gpu_csv}")
    else:
        print(f"- [BELUM ADA] CSV batch RML GPU: {rml_gpu_csv}")

    if failed:
        raise SystemExit("Validasi gagal. Periksa log di atas.")

    print("[SELESAI] Validasi selesai.")
    return "SELESAI (" + ", ".join(results_notes) + ")"


def compute_breakeven_log_linear(n_vals, t_cpu_s, t_gpu_s):
    import numpy as np

    n_arr = np.asarray(n_vals, dtype=float)
    c_arr = np.asarray(t_cpu_s, dtype=float)
    g_arr = np.asarray(t_gpu_s, dtype=float)

    mask = (
        np.isfinite(n_arr)
        & np.isfinite(c_arr)
        & np.isfinite(g_arr)
        & (n_arr > 0)
        & (c_arr > 0)
        & (g_arr > 0)
    )
    n_arr, c_arr, g_arr = n_arr[mask], c_arr[mask], g_arr[mask]

    if len(n_arr) == 0:
        return {"status": "insufficient_data", "method": "insufficient_data"}

    order = np.argsort(n_arr)
    n_arr, c_arr, g_arr = n_arr[order], c_arr[order], g_arr[order]
    diff = np.log10(c_arr) - np.log10(g_arr)

    if np.all(diff > 0):
        return {
            "status": "below_min",
            "method": "observed_bound",
            "x_min": float(n_arr[0]),
        }
    if np.all(diff < 0):
        return {
            "status": "above_max",
            "method": "observed_bound",
            "x_min": float(n_arr[-1]),
        }

    for i in range(len(n_arr)):
        if diff[i] == 0:
            return {
                "status": "crossed",
                "method": "exact_sample",
                "x_star": float(n_arr[i]),
                "t_star_s": float(g_arr[i]),
                "x_low": float(n_arr[i]),
                "x_high": float(n_arr[i]),
                "t_cpu_low_s": float(c_arr[i]),
                "t_cpu_high_s": float(c_arr[i]),
                "t_gpu_low_s": float(g_arr[i]),
                "t_gpu_high_s": float(g_arr[i]),
            }

    for i in range(len(n_arr) - 1):
        if diff[i] < 0 and diff[i + 1] > 0:
            x1, x2 = np.log10(n_arr[i]), np.log10(n_arr[i + 1])
            yg1, yg2 = np.log10(g_arr[i]), np.log10(g_arr[i + 1])
            frac = float(-diff[i] / (diff[i + 1] - diff[i]))
            x_star = float(10.0 ** (x1 + frac * (x2 - x1)))
            t_star_s = float(10.0 ** (yg1 + frac * (yg2 - yg1)))
            return {
                "status": "crossed",
                "method": "log_linear_interpolation",
                "x_star": x_star,
                "t_star_s": t_star_s,
                "x_low": float(n_arr[i]),
                "x_high": float(n_arr[i + 1]),
                "t_cpu_low_s": float(c_arr[i]),
                "t_cpu_high_s": float(c_arr[i + 1]),
                "t_gpu_low_s": float(g_arr[i]),
                "t_gpu_high_s": float(g_arr[i + 1]),
            }

    return {"status": "no_cpu_to_gpu_cross", "method": "none"}


def _configure_ieee_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Liberation Serif",
            "TeX Gyre Termes",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 6.4,
        "axes.edgecolor": "black",
        "axes.linewidth": 0.9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.linewidth": 1.35,
        "lines.markersize": 4.6,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "0.65",
    })


def plot_loglog_clean(stats, be_df, op: str, out_path: Path) -> None:
    import numpy as np
    import matplotlib.pyplot as plt

    _configure_ieee_style()

    fig, ax = plt.subplots(figsize=(3.55, 2.75), dpi=300)
    sub = stats[stats["operasi"] == op].copy()
    seq_impl = "numpy_seq" if op == "fft" else "loop_seq"
    par_impl = "scipy_fft" if op == "fft" else "numba_prange"
    gpu_impl = "cupy_fft" if op == "fft" else "cupy_korelasi"

    s_seq = sub[sub["implementasi"] == seq_impl].sort_values("N")
    s_par = sub[sub["implementasi"] == par_impl].copy()
    s_par["p_num"] = s_par["p_key"].astype(int)
    s_best = (
        s_par.sort_values(["N", "median_total_s"])
        .groupby("N", as_index=False)
        .first()
        .sort_values("N")
    )
    s_gpu = sub[sub["implementasi"] == gpu_impl].sort_values("N")
    s_kern = s_gpu.dropna(subset=["median_kernel_s"])

    if not s_seq.empty:
        ax.loglog(
            s_seq["N"],
            s_seq["median_total_s"],
            "o-",
            color="#1f77b4",
            linewidth=1.45,
            markersize=4.8,
            label="CPU Sequential",
            zorder=3,
        )
    if not s_best.empty:
        ax.loglog(
            s_best["N"],
            s_best["median_total_s"],
            "s-",
            color="#ff7f0e",
            linewidth=1.45,
            markersize=4.8,
            label="CPU Parallel (terbaik per N)",
            zorder=4,
        )
    if not s_gpu.empty:
        ax.loglog(
            s_gpu["N"],
            s_gpu["median_total_s"],
            "^-",
            color="#2ca02c",
            linewidth=1.45,
            markersize=5.2,
            label="GPU Total (H2D+Kernel+D2H)",
            zorder=4,
        )
    if not s_kern.empty:
        ax.loglog(
            s_kern["N"],
            s_kern["median_kernel_s"],
            "v--",
            color="#d62728",
            linewidth=1.45,
            markersize=5.0,
            label="GPU Kernel",
            zorder=3,
        )

    if op == "fft":
        ax.set_xlim(5.2e3, 1.95e7)
        ax.set_ylim(1.0e-5, 5.5e0)
        p_offsets = {
            10_000: (0, -6.5, "center", "top"),
            100_000: (0, 7.0, "center", "center"),
            1_000_000: (0, 6.8, "center", "center"),
            10_000_000: (0, 6.8, "center", "center"),
        }
        p_fontsize = 5.4
        p_bbox = dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.92)
    else:
        ax.set_xlim(5.2e3, 1.95e7)
        ax.set_ylim(1.1e-5, 2.5e4)
        p_offsets = {
            10_000: (0, 6.5, "center", "bottom"),
            100_000: (0, 6.5, "center", "bottom"),
            1_000_000: (0, 6.5, "center", "bottom"),
            10_000_000: (-2, 6.5, "center", "bottom"),
        }
        p_fontsize = 5.8
        p_bbox = None

    for r in s_best.itertuples():
        dx, dy, ha, va = p_offsets.get(int(r.N), (0, 6.2, "center", "bottom"))
        ax.annotate(
            f"p={int(r.p_num)}",
            xy=(r.N, r.median_total_s),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=p_fontsize,
            fontweight="bold",
            color="#a64b00",
            ha=ha,
            va=va,
            bbox=p_bbox,
            zorder=6,
        )

    be_sub = be_df[(be_df["operasi"] == op) & (be_df["pembanding_cpu"] == "cpu_terbaik_per_N")]
    if not be_sub.empty:
        be_row = be_sub.iloc[0]
        if be_row["status"] == "crossed":
            n_star = float(be_row["x_star"])
            t_star_s = float(be_row["t_star_s"])
            t_star_ms = t_star_s * 1000.0
            ax.vlines(
                n_star,
                ax.get_ylim()[0],
                t_star_s,
                colors="#444444",
                linestyles=":",
                linewidth=0.85,
                zorder=2,
            )
            ax.scatter(
                [n_star],
                [t_star_s],
                marker="D",
                s=32,
                facecolor="#d62728",
                edgecolor="white",
                linewidths=0.7,
                zorder=6,
                label="Break-even N*",
            )
            ax.annotate(
                f"N* ≈ {_fmt_int_sp(n_star)}\n"
                f"t* ≈ {_fmt_id(t_star_ms, 4)} ms\n"
                "interpolasi log-linear\n"
                "(bukan titik ukur langsung)",
                xy=(n_star, t_star_s),
                xytext=(2.6e5, 1.55e-5),
                fontsize=5.8,
                color="#222222",
                ha="left",
                va="bottom",
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor="white",
                    edgecolor="0.45",
                    linewidth=0.7,
                    alpha=0.96,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#333333",
                    linewidth=0.75,
                    connectionstyle="arc3,rad=-0.16",
                ),
                zorder=7,
            )
        elif be_row["status"] == "below_min":
            n_min = float(be_row["x_min"])
            g_first = float(s_gpu.loc[s_gpu["N"] == n_min, "median_total_s"].iloc[0])
            c_first = float(s_best.loc[s_best["N"] == n_min, "median_total_s"].iloc[0])
            y_mid = float(np.sqrt(g_first * c_first))
            ax.annotate(
                "break-even < $10^4$",
                xy=(n_min, y_mid),
                xytext=(1.8e4, 1.4e-1),
                fontsize=6.3,
                fontweight="bold",
                color="#222222",
                ha="left",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor="white",
                    edgecolor="0.45",
                    linewidth=0.7,
                    alpha=0.96,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#333333",
                    linewidth=0.8,
                    connectionstyle="arc3,rad=0.18",
                    shrinkA=2,
                    shrinkB=2,
                ),
                zorder=7,
            )

    ax.set_xlabel("Ukuran sinyal N (sampel)", fontsize=8.0)
    ax.set_ylabel("Waktu eksekusi median (s)", fontsize=8.0)
    ax.tick_params(axis="both", which="major", labelsize=7.5)
    ax.tick_params(axis="both", which="minor", labelsize=5.5)
    ax.grid(True, which="both", linestyle="--", linewidth=0.35, alpha=0.55)
    ax.legend(
        loc="upper left",
        fontsize=6.0,
        handlelength=1.8,
        borderpad=0.3,
        labelspacing=0.25,
    )

    fig.tight_layout(pad=0.45)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"- Grafik tersimpan: {out_path}")


def _plot_rml_if_available(out_root: Path, raw_dir: Path, plots_dir: Path) -> bool:
    import pandas as pd
    import matplotlib.pyplot as plt

    # Baca hanya CSV mentah agar ringkasan lama tidak dihitung ulang.
    source_names = (
        "rml_seq_results.csv",
        "rml_cpu_results.csv",
        "rml_gpu_results.csv",
    )
    rml_files = [raw_dir / name for name in source_names if (raw_dir / name).is_file()]

    if not rml_files:
        print("- [LEWAT] CSV batch 2x128 RadioML belum ditemukan (Fig. 5 & TABLE IX menunggu data).")
        return False

    dfs = []
    for path in rml_files:
        tmp = pd.read_csv(path)
        if tmp.empty:
            print(f"- [LEWAT] CSV kosong: {path}")
            continue
        tmp["_source_file"] = path.name
        dfs.append(tmp)
        print(f"- Membaca CSV RML: {path}")

    if not dfs:
        print("- [LEWAT] Semua CSV RML kosong; Fig. 5 dilewati.")
        return False

    df = pd.concat(dfs, ignore_index=True)
    col_map = {str(c).lower(): c for c in df.columns}
    k_col = col_map.get("k")
    impl_col = col_map.get("implementasi")
    dataset_col = col_map.get("dataset")
    fase_col = col_map.get("fase")
    p_col = col_map.get("p")
    t_col = col_map.get("median_total_s") or col_map.get("t_total_s")

    if not (k_col and impl_col and t_col):
        print("- [LEWAT] Kolom CSV RadioML belum lengkap (butuh K, implementasi, dan median_total_s/t_total_s); Fig. 5 dilewati.")
        return False

    if fase_col is not None:
        df = df[df[fase_col].astype(str).str.strip() == "ukur"].copy()

    df[k_col] = pd.to_numeric(df[k_col], errors="coerce")
    df[t_col] = pd.to_numeric(df[t_col], errors="coerce")
    if p_col is not None:
        df[p_col] = pd.to_numeric(df[p_col], errors="coerce")

    df = df.dropna(subset=[k_col, t_col]).copy()
    df = df[df[t_col] > 0].copy()
    if df.empty:
        print("- [LEWAT] Tidak ada baris valid (fase == 'ukur') pada CSV RadioML; Fig. 5 dilewati.")
        return False

    group_cols = []
    if dataset_col is not None:
        df[dataset_col] = df[dataset_col].fillna("unknown").astype(str).str.strip()
        group_cols.append(dataset_col)
    group_cols.extend([impl_col, k_col])
    if p_col is not None:
        group_cols.append(p_col)

    agg_spec = {"median_total_s": (t_col, "median")}
    for extra_key in (
        "mean_total_s", "std_total_s", "median_h2d_s",
        "median_kernel_s", "median_d2h_s", "rel_l2_c128", "template_score",
    ):
        ecol = col_map.get(extra_key)
        if ecol is not None:
            df[ecol] = pd.to_numeric(df[ecol], errors="coerce")
            agg_spec[extra_key] = (ecol, "median")

    agg = (
        df.groupby(group_cols, as_index=False, dropna=False)
        .agg(**agg_spec)
        .sort_values(group_cols, na_position="last")
    )

    out_root.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    rml_summary_path = out_root / "rml_summary_stats.csv"
    agg.to_csv(rml_summary_path, index=False)
    print(f"- Ringkasan RML tersimpan: {rml_summary_path}")
    print(f"- Jumlah kelompok ringkasan: {len(agg)}")

    _configure_ieee_style()
    styles = ["o-", "s-", "^-", "D-", "v--", "P-", "X--", "*-", "h--", "+-"]

    # Pisahkan dataset ke panel masing-masing agar legenda tidak menutupi data.
    if dataset_col is not None:
        datasets = sorted(agg[dataset_col].dropna().astype(str).unique().tolist())
    else:
        datasets = ["all_datasets"]

    if len(datasets) == 1:
        fig, axes = plt.subplots(1, 1, figsize=(4.2, 3.0), dpi=300, squeeze=False)
    else:
        fig, axes = plt.subplots(
            1, len(datasets), figsize=(7.2, 3.25), dpi=300,
            sharey=True, squeeze=False
        )
    axes = axes.ravel()

    for ax, dataset_name in zip(axes, datasets):
        if dataset_col is not None:
            panel = agg[agg[dataset_col].astype(str) == dataset_name].copy()
        else:
            panel = agg.copy()

        series_group_cols = [impl_col]
        if p_col is not None:
            series_group_cols.append(p_col)

        for idx, (keys, grp) in enumerate(
            panel.groupby(series_group_cols, dropna=False, sort=True)
        ):
            grp = grp.sort_values(k_col)
            if not isinstance(keys, tuple):
                keys = (keys,)

            label_parts = [str(keys[0])]
            if p_col is not None and len(keys) > 1 and pd.notna(keys[1]):
                label_parts.append(f"p={int(keys[1])}")

            ax.loglog(
                grp[k_col], grp["median_total_s"],
                styles[idx % len(styles)],
                linewidth=1.45, markersize=4.5,
                label=" | ".join(label_parts),
            )

        ax.set_title(dataset_name.replace("_", " "), fontsize=8.0)
        ax.set_xlabel("Jumlah frame, K (frame)", fontsize=8.0)
        ax.tick_params(axis="both", which="major", labelsize=7.0)
        ax.tick_params(axis="both", which="minor", labelsize=5.5)
        ax.grid(True, which="both", linestyle="--", linewidth=0.35, alpha=0.55)
        ax.legend(
            loc="upper left", bbox_to_anchor=(0.0, -0.23),
            ncol=2, fontsize=5.8, handlelength=1.6,
            borderpad=0.3, labelspacing=0.25, columnspacing=0.8,
            frameon=True,
        )

    axes[0].set_ylabel("Waktu eksekusi median (s)", fontsize=8.0)
    fig.tight_layout(pad=0.7, rect=(0, 0.12, 1, 1))

    out_fig = plots_dir / "rml_batch_comparison.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"- Grafik tersimpan: {out_fig}")
    return True


def run_analyze(output_dir: Path = DEFAULT_OUTPUT_DIR) -> str:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    out_root, raw_dir, plots_dir = _resolve_paths(output_dir)
    print("[MODE ANALYZE] Menggabungkan CSV dan menghitung metrik...")

    plots_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    cpu_csv = raw_dir / "cpu_results.csv"
    gpu_csv = raw_dir / "gpu_results.csv"

    dfs = []
    for path in (cpu_csv, gpu_csv):
        if path.exists():
            dfs.append(pd.read_csv(path))
            print(f"- Membaca {path}")
        else:
            print(f"- [LEWAT] {path} belum ditemukan")

    if not dfs:
        raise SystemExit("Error: Tidak ada file CSV untuk dianalisis.")

    df = pd.concat(dfs, ignore_index=True)

    missing_columns = [col for col in CSV_COLUMNS if col not in df.columns]
    if missing_columns:
        raise SystemExit(f"Error: Kolom CSV tidak lengkap: {missing_columns}")

    df_ukur = df[df["fase"] == "ukur"].copy()
    if df_ukur.empty:
        raise SystemExit("Error: Tidak ada baris dengan fase == 'ukur'.")

    for col in ("N", "p", "t_total_s", "t_h2d_s", "t_kernel_s", "t_d2h_s"):
        df_ukur[col] = pd.to_numeric(df_ukur[col], errors="coerce")

    df_ukur = df_ukur.dropna(subset=["N", "t_total_s"]).copy()
    df_ukur["N"] = df_ukur["N"].astype(int)
    df_ukur["p_key"] = df_ukur["p"].apply(lambda v: "gpu" if pd.isna(v) else str(int(v)))

    stats = (
        df_ukur.groupby(
            ["operasi", "implementasi", "N", "p_key"],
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

    stats_path = out_root / "summary_stats.csv"
    stats.to_csv(stats_path, index=False)
    print(f"- Ringkasan statistik: {stats_path}")

    mapping_seq = {
        "fft": ("numpy_seq", "scipy_fft"),
        "korelasi": ("loop_seq", "numba_prange"),
    }
    gpu_map = {
        "fft": "cupy_fft",
        "korelasi": "cupy_korelasi",
    }

    scaling_rows = []
    for op, (seq_impl, par_impl) in mapping_seq.items():
        n_values = sorted(stats.loc[stats["operasi"] == op, "N"].unique())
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
            p_numeric = pd.to_numeric(sub_par["p_key"], errors="coerce")
            p1_row = sub_par[p_numeric == 1]
            t_p1 = p1_row["median_total_s"].iloc[0] if not p1_row.empty else np.nan

            if pd.isna(t_p1):
                print(f"[PERINGATAN] Baseline p=1 tidak ditemukan: {op}, N={int(n_val)}")

            for _, row in sub_par.iterrows():
                p = pd.to_numeric(row["p_key"], errors="coerce")
                if pd.isna(p):
                    continue
                p = int(p)
                tp = row["median_total_s"]
                if tp <= 0 or pd.isna(tp):
                    continue

                s_abs = t_seq / tp if pd.notna(t_seq) and t_seq > 0 else np.nan
                s_rel = t_p1 / tp if pd.notna(t_p1) and t_p1 > 0 else np.nan
                e_abs = s_abs / p if pd.notna(s_abs) and p > 0 else np.nan
                e_rel = s_rel / p if pd.notna(s_rel) and p > 0 else np.nan
                kf_rel = (
                    ((1.0 / s_rel) - (1.0 / p)) / (1.0 - (1.0 / p))
                    if (p > 1 and pd.notna(s_rel) and s_rel > 0)
                    else np.nan
                )

                scaling_rows.append({
                    "operasi": op,
                    "N": int(n_val),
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
    scaling_path = out_root / "scaling_metrics.csv"
    scaling_df.to_csv(scaling_path, index=False)
    print(f"- Metrik scaling: {scaling_path}")

    be_columns = [
        "operasi",
        "pembanding_cpu",
        "status",
        "x_star",
        "t_star_s",
        "x_low",
        "x_high",
        "t_cpu_low_s",
        "t_cpu_high_s",
        "t_gpu_low_s",
        "t_gpu_high_s",
        "method",
        "x_min",
    ]
    breakeven_rows = []
    for op, (_, par_impl) in mapping_seq.items():
        sub_op = stats[stats["operasi"] == op]
        s_cpu = sub_op[sub_op["implementasi"] == par_impl].copy()
        s_gpu = sub_op[sub_op["implementasi"] == gpu_map[op]].sort_values("N")
        if s_cpu.empty or s_gpu.empty:
            continue

        s_cpu["p_num"] = pd.to_numeric(s_cpu["p_key"], errors="coerce")
        s_cpu = s_cpu.dropna(subset=["p_num"])

        idx_best = s_cpu.groupby("N")["median_total_s"].idxmin()
        s_best = s_cpu.loc[idx_best].sort_values("N")
        merged_best = pd.merge(
            s_best[["N", "median_total_s"]].rename(columns={"median_total_s": "t_cpu_s"}),
            s_gpu[["N", "median_total_s"]].rename(columns={"median_total_s": "t_gpu_s"}),
            on="N",
            how="inner",
        ).sort_values("N")

        be_best = compute_breakeven_log_linear(
            merged_best["N"], merged_best["t_cpu_s"], merged_best["t_gpu_s"]
        )
        row_best = {col: np.nan for col in be_columns}
        row_best["operasi"] = op
        row_best["pembanding_cpu"] = "cpu_terbaik_per_N"
        row_best.update(be_best)
        breakeven_rows.append(row_best)

        max_p = int(s_cpu["p_num"].max())
        s_pmax = s_cpu[s_cpu["p_num"] == max_p].sort_values("N")
        merged_pmax = pd.merge(
            s_pmax[["N", "median_total_s"]].rename(columns={"median_total_s": "t_cpu_s"}),
            s_gpu[["N", "median_total_s"]].rename(columns={"median_total_s": "t_gpu_s"}),
            on="N",
            how="inner",
        ).sort_values("N")

        be_pmax = compute_breakeven_log_linear(
            merged_pmax["N"], merged_pmax["t_cpu_s"], merged_pmax["t_gpu_s"]
        )
        row_pmax = {col: np.nan for col in be_columns}
        row_pmax["operasi"] = op
        row_pmax["pembanding_cpu"] = f"cpu_p{max_p}"
        row_pmax.update(be_pmax)
        breakeven_rows.append(row_pmax)

    be_df = pd.DataFrame(breakeven_rows, columns=be_columns)
    be_path = out_root / "breakeven_summary.csv"
    be_df.to_csv(be_path, index=False)

    for op in mapping_seq:
        for r in be_df[be_df["operasi"] == op].itertuples():
            label = "vs CPU terbaik per N" if r.pembanding_cpu == "cpu_terbaik_per_N" else f"vs CPU {r.pembanding_cpu.replace('cpu_', '')}"
            if r.status == "crossed":
                print(
                    f"[BREAK-EVEN] {op} | {label:20s}: "
                    f"N* = {_fmt_int_sp(r.x_star)}, "
                    f"t* = {_fmt_id(r.t_star_s * 1000.0, 4)} ms ({r.method})"
                )
            elif r.status == "below_min":
                print(
                    f"[BREAK-EVEN] {op} | {label:20s}: "
                    f"break-even < {_fmt_int_sp(r.x_min)}"
                )
        if not stats[stats["operasi"] == op].empty:
            plot_loglog_clean(stats, be_df, op, plots_dir / f"loglog_{op}.png")

    _configure_ieee_style()
    if not scaling_df.empty:
        max_n = int(scaling_df["N"].max())
        sub_n = scaling_df[scaling_df["N"] == max_n]

        for op in sorted(sub_n["operasi"].unique()):
            d_op = sub_n[sub_n["operasi"] == op].sort_values("p")
            p_vals = sorted(d_op["p"].astype(int).unique())

            fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), dpi=300)

            axes[0].plot(d_op["p"], d_op["S_rel"], "s--", color="#1f77b4", label="Relative Speedup")
            axes[0].plot(d_op["p"], d_op["p"], "k:", linewidth=0.9, label="Ideal Speedup")
            axes[0].xaxis.set_major_locator(FixedLocator(p_vals))
            axes[0].set_xlim(0.6, max(p_vals) + 0.5)
            axes[0].set_ylim(0.4, max(p_vals) + 0.6)
            axes[0].set_xlabel("Jumlah Thread, p (thread)", fontsize=8)
            axes[0].set_ylabel("Relative Speedup, S(p) (×)", fontsize=8)
            axes[0].tick_params(axis="both", labelsize=8)
            _apply_id_decimal_yaxis(axes[0])
            axes[0].legend(loc="upper left", fontsize=6.4)
            axes[0].grid(True, linestyle="--", linewidth=0.35, alpha=0.6)

            axes[1].plot(d_op["p"], d_op["E_rel"], "s--", color="#1f77b4", label="Relative Efficiency")
            axes[1].axhline(1.0, color="gray", linestyle=":", linewidth=0.9, label="Ideal (1,0)")
            axes[1].xaxis.set_major_locator(FixedLocator(p_vals))
            axes[1].set_xlim(0.6, max(p_vals) + 0.5)
            y_min_e = max(0.0, float(d_op["E_rel"].min()) - 0.14)
            axes[1].set_ylim(y_min_e, 1.15)
            axes[1].set_xlabel("Jumlah Thread, p (thread)", fontsize=8)
            axes[1].set_ylabel("Relative Efficiency, E(p) (rasio)", fontsize=8)
            axes[1].tick_params(axis="both", labelsize=8)
            _apply_id_decimal_yaxis(axes[1])
            axes[1].legend(loc="lower left", fontsize=6.4)
            axes[1].grid(True, linestyle="--", linewidth=0.35, alpha=0.6)

            d_kf = d_op[d_op["p"] > 1].sort_values("p")
            kf_p_vals = sorted(d_kf["p"].astype(int).unique())
            if not d_kf.empty:
                axes[2].plot(d_kf["p"], d_kf["KF_rel"], "s--", color="#1f77b4", label="Relative Karp–Flatt")
                kf_min = float(d_kf["KF_rel"].min())
                kf_max = float(d_kf["KF_rel"].max())
                pad = max(0.015, (kf_max - kf_min) * 0.25)
                axes[2].set_ylim(kf_min - pad, kf_max + pad * 1.45)
                axes[2].xaxis.set_major_locator(FixedLocator(kf_p_vals))
                axes[2].set_xlim(min(kf_p_vals) - 0.5, max(kf_p_vals) + 0.5)
            axes[2].set_xlabel("Jumlah Thread, p (thread)", fontsize=8)
            axes[2].set_ylabel("Karp–Flatt, e (rasio)", fontsize=8)
            axes[2].tick_params(axis="both", labelsize=8)
            _apply_id_decimal_yaxis(axes[2])
            axes[2].legend(loc="upper left", fontsize=6.4)
            axes[2].grid(True, linestyle="--", linewidth=0.35, alpha=0.6)

            fig.tight_layout(pad=0.65, w_pad=1.0)
            out_fig = plots_dir / f"scaling_{op}_N{max_n}.png"
            fig.savefig(out_fig, dpi=300, bbox_inches="tight", pad_inches=0.04)
            plt.close(fig)
            print(f"- Grafik tersimpan: {out_fig}")

    _plot_rml_if_available(out_root, raw_dir, plots_dir)
    print(f"- Ringkasan break-even: {be_path}")
    print("[SELESAI] Analisis CSV dan grafik berhasil dibuat.")
    return f"SELESAI ({out_root})"


def run_all(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    overwrite: bool = False,
) -> None:
    out_root, raw_dir, _ = _resolve_paths(output_dir)
    summary: list[tuple[str, str]] = []

    print("[MODE ALL] Memulai pipeline reproduksi Topik A...")
    print(f"- Dataset dir : {data_dir}")
    print(f"- Output dir  : {out_root}")
    print(f"- Overwrite   : {overwrite}")

    try:
        st_val = run_validasi(data_dir=data_dir, output_dir=out_root)
        summary.append(("validasi", st_val))
    except SystemExit as exc:
        summary.append(("validasi", f"GAGAL ({exc})"))
        print("[ERROR] Pipeline dihentikan karena uji kebenaran gagal.")
        _print_summary(summary)
        raise

    cpu_csv = raw_dir / "cpu_results.csv"
    if cpu_csv.exists() and cpu_csv.stat().st_size > 0 and not overwrite:
        msg = f"LEWAT ({cpu_csv} sudah ada; gunakan --overwrite untuk rerun)"
        print(f"[MODE CPU] {msg}")
        summary.append(("cpu", msg))
    else:
        try:
            st_cpu = run_cpu(data_dir=data_dir, output_dir=out_root, overwrite=overwrite)
            summary.append(("cpu", st_cpu))
        except SystemExit as exc:
            summary.append(("cpu", f"LEWAT/ERROR ({exc})"))
            print(f"[PERINGATAN] CPU tidak dijalankan: {exc}")

    gpu_csv = raw_dir / "gpu_results.csv"
    if gpu_csv.exists() and gpu_csv.stat().st_size > 0 and not overwrite:
        msg = f"LEWAT ({gpu_csv} sudah ada; gunakan --overwrite untuk rerun)"
        print(f"[MODE GPU] {msg}")
        summary.append(("gpu", msg))
    else:
        ok_gpu, reason_gpu = _has_cupy_gpu()
        if not ok_gpu:
            msg = f"LEWAT ({reason_gpu})"
            print(f"[MODE GPU] {msg}")
            summary.append(("gpu", msg))
        else:
            try:
                st_gpu = run_gpu(data_dir=data_dir, output_dir=out_root, overwrite=overwrite)
                summary.append(("gpu", st_gpu))
            except SystemExit as exc:
                summary.append(("gpu", f"ERROR ({exc})"))
                print(f"[PERINGATAN] GPU tidak dijalankan: {exc}")

    st_rml = run_rml(data_dir=data_dir, output_dir=out_root, overwrite=overwrite)
    summary.append(("rml", st_rml))

    st_ana = run_analyze(output_dir=out_root)
    summary.append(("analyze", st_ana))

    _print_summary(summary)


def _print_summary(summary: list[tuple[str, str]]) -> None:
    print("\n=== RINGKASAN MODE ALL ===")
    for step, status in summary:
        print(f"- {step:8s}: {status}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Harness Topik A (CPU Multi-Core vs GPU)"
    )
    parser.add_argument(
        "--mode",
        choices=["cpu", "gpu", "rml", "validasi", "analyze", "all"],
        required=True,
        help="Pilih mode: cpu, gpu, rml, validasi, analyze, atau all.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Direktori dataset lokal (default: verified/topik_a).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Direktori keluaran hasil (default: results).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Izinkan menimpa raw CSV yang sudah ada (hati-hati: jangan aktifkan untuk data final).",
    )

    args = parser.parse_args()

    if args.mode == "cpu":
        run_cpu(data_dir=args.data_dir, output_dir=args.output_dir, overwrite=args.overwrite)
    elif args.mode == "gpu":
        run_gpu(data_dir=args.data_dir, output_dir=args.output_dir, overwrite=args.overwrite)
    elif args.mode == "rml":
        run_rml(data_dir=args.data_dir, output_dir=args.output_dir, overwrite=args.overwrite)
    elif args.mode == "validasi":
        run_validasi(data_dir=args.data_dir, output_dir=args.output_dir)
    elif args.mode == "analyze":
        run_analyze(output_dir=args.output_dir)
    elif args.mode == "all":
        run_all(data_dir=args.data_dir, output_dir=args.output_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()