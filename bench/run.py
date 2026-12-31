from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import hashlib
import subprocess
import sys
import time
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

# Skema kolom CSV batch 2x128 RadioML & frame sintetis (kesepakatan tim)
RML_SUMMARY_COLUMNS = [
    "dataset",
    "K",
    "implementasi",
    "p",
    "median_total_s",
    "mean_total_s",
    "std_total_s",
    "median_h2d_s",
    "median_kernel_s",
    "median_d2h_s",
    "rel_l2_c128",
    "idx_template",
    "y_template_abs",
    "max_y_abs",
    "argmax_idx",
    "is_template_max",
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

# Metadata integritas lokal RadioML2016.10a (bukti sumber & cek lokal,
# BUKAN entri manifest paket dosen).
RML_LOCAL_CHECKSUMS = {
    "RML2016.10a.tar.bz2": {
        "sha256": "7a1603dd61e557f45b6e113dc0c59be02a14509b77856c31bbb324a993f7974c",
        "size_bytes": 228_491_318,
    },
    "RML2016.10a_dict.pkl": {
        "sha256": "b29ccc25b00d0718cd3b70ffa9158662ec83f6d9b63ffd845c7bcbe3b3096e8c",
        "size_bytes": 640_919_653,
    },
}

SYNTHETIC_FILES = [
    "iq_stream_10M_complex64.npy",
    "frames_sintetis_N2x128.npz",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "verified" / "topik_a"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_OUT_BASE = REPO_ROOT / "verified"

MAPPING_SEQ = {
    "fft": ("numpy_seq", "scipy_fft"),
    "korelasi": ("loop_seq", "numba_prange"),
}

GPU_MAP = {
    "fft": "cupy_fft",
    "korelasi": "cupy_korelasi",
}


# ---------------------------------------------------------------------------
# Utilitas umum
# ---------------------------------------------------------------------------
def ensure_csv_header(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
            writer.writeheader()


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def format_id_int(value: float | int) -> str:
    """Format integer dengan pemisah ribuan spasi sesuai gaya paper."""
    return f"{int(round(float(value))):,}".replace(",", " ")


def format_id_float(value: float, decimals: int = 3) -> str:
    """Format angka desimal dengan koma Indonesia & ribuan spasi."""
    text = f"{float(value):,.{decimals}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", " ")


def format_p_key(value: object, impl: object = "") -> str:
    """Normalisasi p_key agar konsisten: '1','2','4','8' atau 'gpu'."""
    impl_str = str(impl).strip().lower()
    if value is None or (isinstance(value, float) and value != value):
        return "gpu"
    raw = str(value).strip()
    if raw == "" or raw.lower() in {"nan", "na", "none", "<na>", "gpu"}:
        return "gpu"
    try:
        num = float(raw)
        if num == 0 and any(tok in impl_str for tok in ("gpu", "cupy", "cuda")):
            return "gpu"
        if num.is_integer():
            return str(int(num))
        return str(num)
    except ValueError:
        return raw


def clean_int_or_val(value: object) -> object:
    try:
        num = float(value)
        if num == num and num.is_integer():
            return int(num)
        return value
    except (TypeError, ValueError):
        return value


def ensure_repo_on_path() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def _csv_has_data(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _warn_unexpected_values(df) -> None:
    checks = [
        ("operasi", VALID_OPERASI),
        ("implementasi", VALID_IMPLEMENTASI),
        ("fase", VALID_FASE),
        ("mesin", VALID_MESIN),
    ]
    for col, allowed in checks:
        if col not in df.columns:
            continue
        actual = set(df[col].dropna().astype(str).str.strip().unique())
        extra = sorted(actual - set(allowed))
        if extra:
            print(f"[PERINGATAN] Nilai kolom '{col}' di luar daftar baku: {extra}")


def _interpolate_breakeven_loglog(cpu_series, gpu_series) -> dict[str, object]:
    """Cari titik perpotongan CPU vs GPU dalam ruang log10(N)-log10(t)."""
    import numpy as np

    cpu_clean = cpu_series.dropna()
    gpu_clean = gpu_series.dropna()
    cpu_clean = cpu_clean[cpu_clean > 0].sort_index()
    gpu_clean = gpu_clean[gpu_clean > 0].sort_index()

    common_x = sorted(set(cpu_clean.index).intersection(gpu_clean.index))
    if not common_x:
        return {"status": "no_overlap"}

    xs = [float(x) for x in common_x]
    t_cpu = [float(cpu_clean.loc[x]) for x in common_x]
    t_gpu = [float(gpu_clean.loc[x]) for x in common_x]
    diffs = [np.log10(tc) - np.log10(tg) for tc, tg in zip(t_cpu, t_gpu)]

    if diffs[0] > 0:
        return {
            "status": "below_min",
            "x_min": xs[0],
            "x_star": np.nan,
            "t_star_s": np.nan,
            "method": "observed_bound",
        }

    for i in range(len(xs) - 1):
        d1, d2 = diffs[i], diffs[i + 1]
        if d1 == 0.0:
            return {
                "status": "crossed",
                "x_star": xs[i],
                "t_star_s": t_cpu[i],
                "x_low": xs[i],
                "x_high": xs[i],
                "method": "exact_point",
            }
        if d1 < 0.0 and d2 >= 0.0:
            if d2 == 0.0:
                return {
                    "status": "crossed",
                    "x_star": xs[i + 1],
                    "t_star_s": t_cpu[i + 1],
                    "x_low": xs[i + 1],
                    "x_high": xs[i + 1],
                    "method": "exact_point",
                }
            lx1, lx2 = np.log10(xs[i]), np.log10(xs[i + 1])
            ly_c1, ly_c2 = np.log10(t_cpu[i]), np.log10(t_cpu[i + 1])
            frac = (-d1) / (d2 - d1)
            lx_star = lx1 + frac * (lx2 - lx1)
            ly_star = ly_c1 + frac * (ly_c2 - ly_c1)
            return {
                "status": "crossed",
                "x_star": float(10.0 ** lx_star),
                "t_star_s": float(10.0 ** ly_star),
                "x_low": xs[i],
                "x_high": xs[i + 1],
                "t_cpu_low_s": t_cpu[i],
                "t_cpu_high_s": t_cpu[i + 1],
                "t_gpu_low_s": t_gpu[i],
                "t_gpu_high_s": t_gpu[i + 1],
                "method": "log_linear_interpolation",
            }

    return {
        "status": "above_max",
        "x_max": xs[-1],
        "x_star": np.nan,
        "t_star_s": np.nan,
        "method": "observed_bound",
    }


def _select_best_cpu_per_size(sub_par, size_col: str = "N"):
    """Ambil baris CPU parallel dengan median_total_s terkecil per ukuran."""
    import pandas as pd

    if sub_par.empty:
        return pd.DataFrame()
    work = sub_par.copy()
    work["median_total_s"] = pd.to_numeric(work["median_total_s"], errors="coerce")
    work = work.dropna(subset=["median_total_s"])
    if work.empty:
        return work
    idx = work.groupby(size_col)["median_total_s"].idxmin()
    return work.loc[idx].sort_values(size_col).reset_index(drop=True)


def _format_power10_tex(value: float) -> str:
    import numpy as np

    exp = np.log10(value)
    if abs(exp - round(exp)) < 1e-6:
        return rf"$10^{{{int(round(exp))}}}$"
    return format_id_int(value)


def _classify_rml_impl(impl_name: str) -> str:
    low = str(impl_name).strip().lower()
    if any(tok in low for tok in ("gpu", "cupy", "cuda")):
        return "gpu"
    if any(tok in low for tok in ("seq", "numpy", "loop")):
        return "seq"
    return "cpu"


def _write_rml_rows_safe(
    out_csv: Path,
    rows: list[dict],
    overwrite: bool = False,
) -> None:
    """Tulis CSV batch 2x128 dengan urutan kolom baku (hindari bug key-order append_csv)."""
    if not rows:
        return
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if (overwrite or not out_csv.exists() or out_csv.stat().st_size == 0) else "a"
    write_header = mode == "w"
    with open(out_csv, mode, newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RML_SUMMARY_COLUMNS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow({col: r.get(col, "") for col in RML_SUMMARY_COLUMNS})


def _build_numba_batch_corr():
    import numpy as np
    from numba import njit, prange

    @njit(parallel=True, cache=False)
    def _corr_batch_numba(z_batch, t_conj):
        k_len = z_batch.shape[0]
        m_len = z_batch.shape[1]
        out = np.empty(k_len, dtype=np.complex64)
        for k in prange(k_len):
            acc_re = np.float32(0.0)
            acc_im = np.float32(0.0)
            for j in range(m_len):
                zv = z_batch[k, j]
                tv = t_conj[j]
                acc_re += zv.real * tv.real - zv.imag * tv.imag
                acc_im += zv.real * tv.imag + zv.imag * tv.real
            out[k] = np.complex64(acc_re + 1j * acc_im)
        return out

    return _corr_batch_numba


def _load_rml_batch_frames(raw_dir: Path):
    """Muat semua CSV hasil batch 2x128 di results/raw/rml*results*.csv."""
    import pandas as pd

    if not raw_dir.exists():
        return pd.DataFrame(), []

    candidates = sorted(
        p for p in raw_dir.glob("rml*results*.csv")
        if p.is_file() and p.stat().st_size > 0
    )
    if not candidates:
        return pd.DataFrame(), []

    frames = []
    loaded_paths = []
    for path in candidates:
        df = pd.read_csv(path)
        if df.empty:
            continue

        df = df.rename(columns={c: c.strip() for c in df.columns})
        if "K" not in df.columns and "N" in df.columns:
            df["K"] = df["N"]
        if "fase" in df.columns:
            df["fase"] = df["fase"].astype(str).str.strip()
            df = df[df["fase"] == "ukur"].copy()
            if df.empty:
                continue

        if "dataset" not in df.columns:
            df["dataset"] = "unspecified"
        else:
            df["dataset"] = (
                df["dataset"].astype("string").fillna("unspecified").str.strip()
            )
            df.loc[df["dataset"] == "", "dataset"] = "unspecified"

        if "median_total_s" in df.columns:
            work = df.copy()
            for col in (
                "K",
                "median_total_s",
                "mean_total_s",
                "std_total_s",
                "median_h2d_s",
                "median_kernel_s",
                "median_d2h_s",
                "rel_l2_c128",
            ):
                if col in work.columns:
                    work[col] = pd.to_numeric(work[col], errors="coerce")
                else:
                    work[col] = float("nan")
            work["implementasi"] = work["implementasi"].astype(str).str.strip()
            if "p" not in work.columns:
                work["p"] = ""
            work["p_key"] = [
                format_p_key(pv, iv)
                for pv, iv in zip(work["p"], work["implementasi"])
            ]
            frames.append(work)
            loaded_paths.append(path)
        elif "t_total_s" in df.columns:
            work = df.copy()
            for col in ("K", "t_total_s", "t_h2d_s", "t_kernel_s", "t_d2h_s", "rel_l2_c128"):
                if col in work.columns:
                    work[col] = pd.to_numeric(work[col], errors="coerce")
                else:
                    work[col] = float("nan")
            work["implementasi"] = work["implementasi"].astype(str).str.strip()
            if "p" not in work.columns:
                work["p"] = ""
            work["p_key"] = [
                format_p_key(pv, iv)
                for pv, iv in zip(work["p"], work["implementasi"])
            ]
            agg = (
                work.groupby(["dataset", "K", "implementasi", "p_key"], as_index=False)
                .agg(
                    median_total_s=("t_total_s", "median"),
                    mean_total_s=("t_total_s", "mean"),
                    std_total_s=("t_total_s", "std"),
                    median_h2d_s=("t_h2d_s", "median"),
                    median_kernel_s=("t_kernel_s", "median"),
                    median_d2h_s=("t_d2h_s", "median"),
                    rel_l2_c128=("rel_l2_c128", "max"),
                )
            )
            agg["p"] = agg["p_key"]
            frames.append(agg)
            loaded_paths.append(path)
        else:
            print(f"[PERINGATAN] Skema kolom RML tidak dikenali di {path}; dilewati.")

    if not frames:
        return pd.DataFrame(), loaded_paths

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["dataset", "K", "implementasi", "p_key"],
        keep="last",
    ).sort_values(["dataset", "K", "implementasi", "p_key"]).reset_index(drop=True)
    return combined, loaded_paths


# ---------------------------------------------------------------------------
# Mode-mode utama
# ---------------------------------------------------------------------------
def run_cpu(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    overwrite: bool = False,
    skip_existing: bool = False,
) -> Path | None:
    print("[MODE CPU] Menjalankan benchmark CPU...")
    raw_dir = results_dir / "raw"
    out_csv = raw_dir / "cpu_results.csv"

    if _csv_has_data(out_csv) and not overwrite:
        if skip_existing:
            print(f"[AMAN] Melewati CPU: {out_csv} sudah ada (tidak ditimpa).")
            return out_csv
        raise SystemExit(
            f"Error: {out_csv} sudah ada.\n"
            "Arsipkan CSV lama terlebih dahulu atau gunakan --overwrite agar data tidak tercampur."
        )

    ensure_repo_on_path()
    from src.cpu_parallel import run_cpu_benchmark

    raw_dir.mkdir(parents=True, exist_ok=True)
    if out_csv.exists() and overwrite:
        out_csv.unlink()

    out_path = run_cpu_benchmark(
        data_dir=data_dir,
        out_csv=out_csv,
    )
    print(f"[SELESAI] Benchmark CPU selesai: {out_path}")
    return Path(out_path)


def run_gpu(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    overwrite: bool = False,
    skip_existing: bool = False,
    mesin: str = "nailacolab_t4",
) -> Path | None:
    print("[MODE GPU] Menyiapkan benchmark GPU CuPy...")
    raw_dir = results_dir / "raw"
    out_csv = raw_dir / "gpu_results.csv"

    if _csv_has_data(out_csv) and not overwrite:
        if skip_existing:
            print(f"[AMAN] Melewati GPU: {out_csv} sudah ada (tidak ditimpa).")
            return out_csv
        raise SystemExit(
            f"Error: {out_csv} sudah ada.\n"
            "Arsipkan CSV lama terlebih dahulu atau gunakan --overwrite agar data tidak tercampur."
        )

    try:
        import cupy as cp  # noqa: F401
    except ImportError:
        msg = (
            "CuPy tidak ditemukan. Mode GPU memerlukan CUDA/CuPy "
            "(Google Colab T4)."
        )
        if skip_existing:
            print(f"[LEWAT] {msg}")
            return None
        raise SystemExit(f"Error: {msg}")

    stream_path = data_dir / "iq_stream_10M_complex64.npy"
    if not stream_path.exists():
        msg = f"Dataset tidak ditemukan: {stream_path}"
        if skip_existing:
            print(f"[LEWAT] {msg}")
            return None
        raise SystemExit(f"Error: {msg}")

    ensure_repo_on_path()
    from src.gpu_cupy import run_gpu_benchmark

    raw_dir.mkdir(parents=True, exist_ok=True)
    if out_csv.exists() and overwrite:
        out_csv.unlink()

    out_path = run_gpu_benchmark(
        data_dir=data_dir,
        out_csv=out_csv,
        mesin=mesin,
    )
    print(f"[SELESAI] Benchmark GPU selesai: {out_path}")
    return Path(out_path)


def run_rml(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    overwrite: bool = False,
    skip_existing: bool = False,
    n_warmup: int = 2,
    n_runs: int = 5,
    verify_hash: bool = True,
) -> None:
    """Jalankan benchmark korelasi batch 2x128 memakai helper `bench/rml_batch.py`."""
    import numpy as np

    print("[MODE RML] Menyiapkan benchmark korelasi batch 2x128 (RadioML / NPZ)...")
    rml_script = REPO_ROOT / "bench" / "rml_batch.py"
    if not rml_script.exists():
        msg = f"Modul tidak ditemukan: {rml_script}"
        if skip_existing:
            print(f"[LEWAT] {msg}")
            return
        raise SystemExit(f"Error: {msg}")

    ensure_repo_on_path()
    from bench.rml_batch import (
        BATCH_SIZES,
        load_radioml_frames,
        load_synth_frames,
        corr_seq_batch,
        rel_l2_complex128,
        summarize_runs,
    )

    raw_dir = results_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cpu_out_csv = raw_dir / "rml_cpu_results.csv"
    gpu_out_csv = raw_dir / "rml_gpu_results.csv"

    pkl_path = data_dir / "RML2016.10a_dict.pkl"
    npz_path = data_dir / "frames_sintetis_N2x128.npz"

    datasets: list[tuple[str, np.ndarray, np.ndarray, int | None, list[int]]] = []

    if pkl_path.exists():
        z_rml, t_rml, idx_tpl, keys = load_radioml_frames(pkl_path, verify_hash=verify_hash)
        # BATCH_SIZES = (1000, 10000, 100000); tambahkan penuh (220000) tanpa mengubah rml_batch.py.
        k_rml = sorted({k for k in BATCH_SIZES if k <= len(z_rml)} | {len(z_rml)})
        print(
            f"- [ADA] RadioML2016.10a: {len(keys)} kunci, {format_id_int(len(z_rml))} frame, "
            f"idx_template={idx_tpl}, K={k_rml}"
        )
        datasets.append(("radioml2016_10a", z_rml, t_rml, idx_tpl, k_rml))
    else:
        print(f"- [TIDAK ADA] RadioML pkl: {pkl_path}")

    if npz_path.exists():
        z_npz = load_synth_frames(npz_path)
        t_npz = z_npz[0].copy()
        k_npz = [len(z_npz)]
        print(f"- [ADA] NPZ sintetis: {format_id_int(len(z_npz))} frame, K={k_npz}")
        datasets.append(("sintetis_npz", z_npz, t_npz, 0, k_npz))
    else:
        print(f"- [TIDAK ADA] NPZ sintetis: {npz_path}")

    if not datasets:
        msg = "Tidak ada dataset batch 2x128 (NPZ maupun RML2016.10a_dict.pkl)."
        if skip_existing:
            print(f"[LEWAT] {msg}")
            return
        raise SystemExit(f"Error: {msg}")

    def _template_info(y_arr: np.ndarray, idx_tpl: int | None, k_val: int) -> dict:
        mags = np.abs(y_arr)
        argmax_i = int(np.argmax(mags))
        max_y = float(mags[argmax_i])
        if idx_tpl is None or idx_tpl >= k_val:
            return {
                "idx_template": "" if idx_tpl is None else idx_tpl,
                "y_template_abs": "",
                "max_y_abs": max_y,
                "argmax_idx": argmax_i,
                "is_template_max": "",
            }
        return {
            "idx_template": idx_tpl,
            "y_template_abs": float(mags[idx_tpl]),
            "max_y_abs": max_y,
            "argmax_idx": argmax_i,
            "is_template_max": bool(argmax_i == idx_tpl),
        }

    # --- 1) CPU (numpy_seq + numba_prange p=1..8) ---
    if _csv_has_data(cpu_out_csv) and not overwrite:
        print(f"[AMAN] Melewati RML CPU: {cpu_out_csv} sudah ada (tidak ditimpa).")
    else:
        cpu_rows: list[dict] = []
        nb_kernel = None
        nb_threads_available: list[int] = []
        try:
            import numba

            nb_kernel = _build_numba_batch_corr()
            max_nb = int(numba.config.NUMBA_NUM_THREADS)
            nb_threads_available = [p for p in VALID_P_CPU if p <= max_nb]
            if max_nb < max(VALID_P_CPU):
                print(
                    f"[PERINGATAN] NUMBA_NUM_THREADS={max_nb} < {max(VALID_P_CPU)} "
                    "(kemungkinan terpotong OMP_NUM_THREADS=1). "
                    f"Thread numba_prange yang dijalankan: {nb_threads_available}."
                )
        except ImportError:
            print("[PERINGATAN] Numba tidak tersedia; hanya menjalankan numpy_seq pada CPU.")

        for ds_name, z_all, t_vec, idx_tpl, k_list in datasets:
            t_conj = np.conj(t_vec).astype(np.complex64, copy=False)
            for k_val in k_list:
                z_batch = np.ascontiguousarray(z_all[:k_val])

                y_seq = None
                for _ in range(n_warmup):
                    y_seq = corr_seq_batch(z_batch, t_vec)
                times_seq = []
                for _ in range(n_runs):
                    t0 = time.perf_counter()
                    y_seq = corr_seq_batch(z_batch, t_vec)
                    times_seq.append(time.perf_counter() - t0)
                med_s, mean_s, std_s = summarize_runs(times_seq)
                err_seq = rel_l2_complex128(z_batch, t_vec, y_seq)
                tpl_info = _template_info(y_seq, idx_tpl, k_val)
                if ds_name == "radioml2016_10a" and tpl_info["y_template_abs"] != "":
                    print(
                        f"  [CEK TEMPLATE] K={format_id_int(k_val)} | "
                        f"|y[{idx_tpl}]|={tpl_info['y_template_abs']:.6g} | "
                        f"max|y|={tpl_info['max_y_abs']:.6g} (argmax={tpl_info['argmax_idx']}) | "
                        f"is_max={tpl_info['is_template_max']}"
                    )
                cpu_rows.append({
                    "dataset": ds_name,
                    "K": k_val,
                    "implementasi": "numpy_seq",
                    "p": 1,
                    "median_total_s": med_s,
                    "mean_total_s": mean_s,
                    "std_total_s": std_s,
                    "median_h2d_s": 0.0,
                    "median_kernel_s": med_s,
                    "median_d2h_s": 0.0,
                    "rel_l2_c128": err_seq,
                    **tpl_info,
                })

                if nb_kernel is not None:
                    import numba

                    for p_val in nb_threads_available:
                        numba.set_num_threads(p_val)
                        y_nb = None
                        for _ in range(n_warmup):
                            y_nb = nb_kernel(z_batch, t_conj)
                        times_nb = []
                        for _ in range(n_runs):
                            t0 = time.perf_counter()
                            y_nb = nb_kernel(z_batch, t_conj)
                            times_nb.append(time.perf_counter() - t0)
                        med_p, mean_p, std_p = summarize_runs(times_nb)
                        err_nb = rel_l2_complex128(z_batch, t_vec, y_nb)
                        tpl_nb = _template_info(y_nb, idx_tpl, k_val)
                        cpu_rows.append({
                            "dataset": ds_name,
                            "K": k_val,
                            "implementasi": "numba_prange",
                            "p": p_val,
                            "median_total_s": med_p,
                            "mean_total_s": mean_p,
                            "std_total_s": std_p,
                            "median_h2d_s": 0.0,
                            "median_kernel_s": med_p,
                            "median_d2h_s": 0.0,
                            "rel_l2_c128": err_nb,
                            **tpl_nb,
                        })

        _write_rml_rows_safe(cpu_out_csv, cpu_rows, overwrite=overwrite)
        print(f"[SELESAI] RML CPU tersimpan: {cpu_out_csv} ({len(cpu_rows)} baris)")

    # --- 2) GPU (opsional; tidak menimpa rml_gpu_results.csv Naila bila sudah ada) ---
    if _csv_has_data(gpu_out_csv) and not overwrite:
        print(f"[AMAN] Melewati RML GPU: {gpu_out_csv} sudah ada (tidak ditimpa).")
        return

    try:
        import cupy as cp
    except ImportError:
        print("[LEWAT] CuPy tidak ditemukan. RML GPU dilewati (jalankan di Google Colab T4).")
        return

    gpu_rows: list[dict] = []
    for ds_name, z_all, t_vec, idx_tpl, k_list in datasets:
        t_conj_h = np.conj(t_vec).astype(np.complex64, copy=False)
        for k_val in k_list:
            z_batch = np.ascontiguousarray(z_all[:k_val])

            for _ in range(n_warmup):
                z_d = cp.asarray(z_batch)
                t_d = cp.asarray(t_conj_h)
                y_d = z_d @ t_d
                _ = cp.asnumpy(y_d)
            cp.cuda.Stream.null.synchronize()

            t_totals, t_h2ds, t_kernels, t_d2hs = [], [], [], []
            y_gpu = None
            for _ in range(n_runs):
                e0 = cp.cuda.Event()
                e1 = cp.cuda.Event()
                e2 = cp.cuda.Event()
                e3 = cp.cuda.Event()
                e0.record()
                z_d = cp.asarray(z_batch)
                t_d = cp.asarray(t_conj_h)
                e1.record()
                y_d = z_d @ t_d
                e2.record()
                y_gpu = cp.asnumpy(y_d)
                e3.record()
                e3.synchronize()
                t_h2ds.append(cp.cuda.get_elapsed_time(e0, e1) / 1000.0)
                t_kernels.append(cp.cuda.get_elapsed_time(e1, e2) / 1000.0)
                t_d2hs.append(cp.cuda.get_elapsed_time(e2, e3) / 1000.0)
                t_totals.append(cp.cuda.get_elapsed_time(e0, e3) / 1000.0)

            med_t, mean_t, std_t = summarize_runs(t_totals)
            med_h2d, _, _ = summarize_runs(t_h2ds)
            med_ker, _, _ = summarize_runs(t_kernels)
            med_d2h, _, _ = summarize_runs(t_d2hs)
            err_gpu = rel_l2_complex128(z_batch, t_vec, y_gpu)
            tpl_g = _template_info(y_gpu, idx_tpl, k_val)
            gpu_rows.append({
                "dataset": ds_name,
                "K": k_val,
                "implementasi": "cupy_rml_gpu",
                "p": 0,
                "median_total_s": med_t,
                "mean_total_s": mean_t,
                "std_total_s": std_t,
                "median_h2d_s": med_h2d,
                "median_kernel_s": med_ker,
                "median_d2h_s": med_d2h,
                "rel_l2_c128": err_gpu,
                **tpl_g,
            })

    _write_rml_rows_safe(gpu_out_csv, gpu_rows, overwrite=overwrite)
    print(f"[SELESAI] RML GPU tersimpan: {gpu_out_csv} ({len(gpu_rows)} baris)")


def run_validasi(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    out_base: Path = DEFAULT_OUT_BASE,
    deep_validasi: bool = False,
) -> None:
    """Validasi dataset sintetis (skrip resmi), SHA-256 lokal RadioML, dan status CSV."""
    print("[MODE VALIDASI] Memeriksa dataset dan artefak verifikasi...")

    # 1. Verifikasi 2 berkas sintetis melalui skrip paket (bukan untuk RadioML).
    dl_script = REPO_ROOT / "data" / "download_verified_datasets.py"
    if dl_script.exists():
        cmd = [
            sys.executable,
            str(dl_script),
            "verify",
            "--topik",
            "A",
            "--out",
            str(out_base),
        ]
        print(f"- Verifikasi sintetis: {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        if proc.stdout.strip():
            print(proc.stdout.strip())
        if proc.returncode != 0:
            if proc.stderr.strip():
                print(proc.stderr.strip())
            print("[PERINGATAN] Verifikasi sintetis mengembalikan status non-nol.")
    else:
        print(f"[PERINGATAN] Skrip tidak ditemukan: {dl_script}")

    # 2. Pastikan keberadaan 2 berkas sintetis di folder lokal
    for fname in SYNTHETIC_FILES:
        fpath = data_dir / fname
        if fpath.exists():
            print(f"- [SINTETIS ADA] {fname} ({format_id_int(fpath.stat().st_size)} byte)")
        else:
            print(f"- [SINTETIS HILANG] {fpath}")

    # 3. Bukti sumber & cek integritas lokal RadioML (BUKAN manifest dosen)
    print("- Cek integritas LOKAL RadioML (bukan entri manifest dosen):")
    for fname, meta in RML_LOCAL_CHECKSUMS.items():
        fpath = data_dir / fname
        if not fpath.exists():
