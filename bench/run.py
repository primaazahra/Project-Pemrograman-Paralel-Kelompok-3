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
    return f"{int(round(float(value))):,}".replace(",", " ")


def format_id_float(value: float, decimals: int = 3) -> str:
    text = f"{float(value):,.{decimals}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", " ")


def format_p_key(value: object, impl: object = "") -> str:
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
        import cupy as cp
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
    print("[MODE VALIDASI] Memeriksa dataset dan artefak verifikasi...")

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

    for fname in SYNTHETIC_FILES:
        fpath = data_dir / fname
        if fpath.exists():
            print(f"- [SINTETIS ADA] {fname} ({format_id_int(fpath.stat().st_size)} byte)")
        else:
            print(f"- [SINTETIS HILANG] {fpath}")

    print("- Cek integritas LOKAL RadioML (bukan entri manifest dosen):")
    for fname, meta in RML_LOCAL_CHECKSUMS.items():
        fpath = data_dir / fname
        if not fpath.exists():
            print(f"  [BELUM DIUNDUH/DIEKSTRAK] {fname} di {data_dir}")
            continue
        actual_size = fpath.stat().st_size
        actual_sha = sha256_file(fpath)
        size_ok = actual_size == meta["size_bytes"]
        sha_ok = actual_sha.lower() == meta["sha256"].lower()
        status = "COCOK LOKAL" if (size_ok and sha_ok) else "TIDAK COCOK"
        print(
            f"  [{status}] {fname} | size={format_id_int(actual_size)} B "
            f"(ref {format_id_int(meta['size_bytes'])} B) | sha256={actual_sha}"
        )
        if not (size_ok and sha_ok):
            raise SystemExit(
                f"Error: Integritas lokal {fname} tidak cocok dengan referensi."
            )

    if deep_validasi:
        import numpy as np
        import pickle

        npz_path = data_dir / "frames_sintetis_N2x128.npz"
        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as d:
                print(f"- [NPZ] keys={d.files}")
                if "X" in d.files:
                    arr = d["X"]
                    print(f"  X shape={arr.shape}, dtype={arr.dtype}")

        pkl_path = data_dir / "RML2016.10a_dict.pkl"
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                data = pickle.load(f, encoding="latin1")
            keys = sorted(data.keys())
            total_frames = sum(len(data[k]) for k in keys)
            print(
                f"- [RML PKL] keys={len(keys)}, total_frames={format_id_int(total_frames)}"
            )

    for label, path in (
        ("CSV utama CPU", results_dir / "raw" / "cpu_results.csv"),
        ("CSV utama GPU", results_dir / "raw" / "gpu_results.csv"),
        ("Validasi kebenaran CPU", results_dir / "cpu_correctness_validation.csv"),
        ("Validasi kebenaran GPU", results_dir / "gpu_correctness_validation.csv"),
        ("Log cross-test", results_dir / "cross_test_log.txt"),
        ("CSV batch RML GPU", results_dir / "raw" / "rml_gpu_results.csv"),
    ):
        state = "ADA" if path.exists() else "BELUM ADA"
        print(f"- [{state}] {label}: {path}")

    print("[SELESAI] Validasi selesai.")


def _configure_ieee_rcparams() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
    })


def _compute_and_save_rml_artifacts(
    raw_dir: Path,
    results_dir: Path,
    plots_dir: Path,
) -> list[dict[str, object]]:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    be_rows: list[dict[str, object]] = []
    rml_df, loaded_paths = _load_rml_batch_frames(raw_dir)
    if rml_df.empty:
        print("- [LEWAT] CSV batch 2x128 RadioML belum ditemukan (Fig. 5 & TABLE IX menunggu data).")
        return be_rows

    print("- Sumber CSV batch 2x128:", ", ".join(str(p) for p in loaded_paths))
    rml_df["group"] = rml_df["implementasi"].apply(_classify_rml_impl)
    rml_df["_ds_group"] = rml_df["dataset"].apply(
        lambda v: "radioml2016_10a" if v == "unspecified" else v
    )

    table_rows = []
    for ds_grp in sorted(rml_df["_ds_group"].unique()):
        sub_ds = rml_df[rml_df["_ds_group"] == ds_grp]
        for k_val in sorted(sub_ds["K"].dropna().unique()):
            sub_k = sub_ds[sub_ds["K"] == k_val].copy()

            seq_sub = sub_k[sub_k["group"] == "seq"]
            t_seq = (
                float(seq_sub["median_total_s"].min())
                if not seq_sub.empty and seq_sub["median_total_s"].notna().any()
                else np.nan
            )
            cpu_sub = sub_k[sub_k["group"] == "cpu"].copy()
            cpu_sub["p_num"] = pd.to_numeric(cpu_sub["p_key"], errors="coerce")
            p1_sub = cpu_sub[cpu_sub["p_num"] == 1]
            t_p1 = (
                float(p1_sub["median_total_s"].iloc[0])
                if not p1_sub.empty and p1_sub["median_total_s"].notna().any()
                else np.nan
            )

            for _, row in sub_k.iterrows():
                tp = float(row["median_total_s"]) if pd.notna(row["median_total_s"]) else np.nan
                p_num = pd.to_numeric(row["p_key"], errors="coerce")
                p_valid = int(p_num) if (pd.notna(p_num) and float(p_num) > 0) else None
                s_abs = (
                    t_seq / tp
                    if (pd.notna(t_seq) and t_seq > 0 and pd.notna(tp) and tp > 0)
                    else np.nan
                )
                if row["group"] == "cpu" and p_valid is not None:
                    s_rel = (
                        t_p1 / tp
                        if (pd.notna(t_p1) and t_p1 > 0 and pd.notna(tp) and tp > 0)
                        else np.nan
                    )
                    e_rel = (s_rel / p_valid) if pd.notna(s_rel) else np.nan
                    kf_rel = (
                        ((1.0 / s_rel) - (1.0 / p_valid)) / (1.0 - (1.0 / p_valid))
                        if (p_valid > 1 and pd.notna(s_rel) and s_rel > 0)
                        else np.nan
                    )
                else:
                    s_rel, e_rel, kf_rel = np.nan, np.nan, np.nan

                table_rows.append({
                    "dataset": row["dataset"],
                    "K": clean_int_or_val(k_val),
                    "implementasi": row["implementasi"],
                    "p": "" if row["p_key"] == "gpu" else row["p_key"],
                    "median_total_s": tp,
                    "mean_total_s": row["mean_total_s"],
                    "std_total_s": row["std_total_s"],
                    "median_h2d_s": row["median_h2d_s"],
                    "median_kernel_s": row["median_kernel_s"],
                    "median_d2h_s": row["median_d2h_s"],
                    "rel_l2_c128": row.get("rel_l2_c128", np.nan),
                    "S_abs": s_abs,
                    "S_rel": s_rel,
                    "E_rel": e_rel,
                    "KF_rel": kf_rel,
                })

    table_ix = pd.DataFrame(table_rows)
    table_ix_path = results_dir / "table_ix_rml_metrics.csv"
    table_ix.to_csv(table_ix_path, index=False)
    print(f"- Ringkasan TABLE IX batch 2x128: {table_ix_path}")

    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    main_df = rml_df[rml_df["_ds_group"] != "sintetis_npz"].copy()
    npz_df = rml_df[rml_df["_ds_group"] == "sintetis_npz"].copy()

    seq_df = main_df[main_df["group"] == "seq"].sort_values("K")
    cpu_best = _select_best_cpu_per_size(main_df[main_df["group"] == "cpu"], size_col="K")
    gpu_df = main_df[main_df["group"] == "gpu"].sort_values("K")

    if not seq_df.empty:
        ax.loglog(seq_df["K"], seq_df["median_total_s"], "o-", label="CPU Sequential (RML)")
    if not cpu_best.empty:
        ax.loglog(cpu_best["K"], cpu_best["median_total_s"], "s-", label="CPU Parallel terbaik (RML)")
    if not gpu_df.empty:
        ax.loglog(gpu_df["K"], gpu_df["median_total_s"], "^-", label="GPU Total (RML)")
        ker = gpu_df.dropna(subset=["median_kernel_s"])
        ker = ker[ker["median_kernel_s"] > 0]
        if not ker.empty:
            ax.loglog(ker["K"], ker["median_kernel_s"], "v--", label="GPU Kernel (RML)")

    if not npz_df.empty:
        npz_seq = npz_df[npz_df["group"] == "seq"]
        if not npz_seq.empty:
            ax.loglog(npz_seq["K"], npz_seq["median_total_s"], "*", markersize=7, linestyle="None", label="NPZ seq")
        npz_cpu = _select_best_cpu_per_size(npz_df[npz_df["group"] == "cpu"], size_col="K")
        if not npz_cpu.empty:
            ax.loglog(npz_cpu["K"], npz_cpu["median_total_s"], "P", markersize=6, linestyle="None", label="NPZ CPU terbaik")
        npz_gpu = npz_df[npz_df["group"] == "gpu"]
        if not npz_gpu.empty:
            ax.loglog(npz_gpu["K"], npz_gpu["median_total_s"], "X", markersize=6, linestyle="None", label="NPZ GPU total")

    if not cpu_best.empty and not gpu_df.empty:
        be_rml = _interpolate_breakeven_loglog(
            cpu_best.set_index("K")["median_total_s"],
            gpu_df.groupby("K")["median_total_s"].median(),
        )
        be_rows.append({"operasi": "rml_batch_2x128", "pembanding_cpu": "cpu_terbaik_per_K", **be_rml})
        if be_rml["status"] == "crossed":
            k_star, t_star = float(be_rml["x_star"]), float(be_rml["t_star_s"])
            ax.scatter(
                [k_star], [t_star], marker="D", s=26, color="#D62728",
                edgecolor="white", linewidth=0.5, zorder=6, label="Break-even K*",
            )
            note = (
                f"K* ≈ {format_id_int(k_star)}\n"
                f"t* ≈ {format_id_float(t_star * 1000.0, 3)} ms\n"
                "interpolasi log-linear\n(bukan titik ukur langsung)"
            )
            ax.annotate(
                note,
                xy=(k_star, t_star),
                xytext=(8, -28),
                textcoords="offset points",
                fontsize=5.9,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.45", alpha=0.92),
                arrowprops=dict(arrowstyle="->", lw=0.6, color="0.3"),
            )
        elif be_rml["status"] == "below_min":
            ax.text(
                0.04, 0.06,
                f"break-even < {_format_power10_tex(float(be_rml['x_min']))}",
                transform=ax.transAxes, fontsize=6.8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.45", alpha=0.92),
            )
        elif be_rml["status"] == "above_max":
            ax.text(
                0.04, 0.06,
                f"break-even > {_format_power10_tex(float(be_rml['x_max']))}",
                transform=ax.transAxes, fontsize=6.8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.45", alpha=0.92),
            )

    ax.set_xlabel("Jumlah frame K (frame)", fontsize=8)
    ax.set_ylabel("Waktu eksekusi median (s)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.6)
    ax.legend(loc="best", frameon=True, fontsize=6.0)
    fig.tight_layout()

    out_fig5 = plots_dir / "fig5_rml_batch.png"
    fig.savefig(out_fig5, bbox_inches="tight")
    plt.close(fig)
    print(f"- Grafik tersimpan: {out_fig5}")
    return be_rows


def run_analyze(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    raw_dir: Path | None = None,
    protect_existing: bool = False,
) -> None:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    source_raw_dir = raw_dir if raw_dir is not None else (results_dir / "raw")
    target_dir = results_dir
    if protect_existing and (results_dir / "summary_stats.csv").exists():
        target_dir = results_dir / "check_all"
        print(
            f"[AMAN] {results_dir / 'summary_stats.csv'} sudah ada. "
            f"Output analisis --mode all diarahkan ke {target_dir} agar CSV utama tidak tertimpa."
        )

    plots_dir = target_dir / "plots"
    target_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("[MODE ANALYZE] Menggabungkan CSV dan menghitung metrik...")

    cpu_csv = source_raw_dir / "cpu_results.csv"
    gpu_csv = source_raw_dir / "gpu_results.csv"
    existing_summary = results_dir / "summary_stats.csv"

    dfs = []
    for path in (cpu_csv, gpu_csv):
        if path.exists() and path.stat().st_size > 0:
            dfs.append(pd.read_csv(path))
            print(f"- Membaca {path}")
        else:
            print(f"- [LEWAT] {path} belum ditemukan")

    if dfs:
        df = pd.concat(dfs, ignore_index=True)

        missing_columns = [col for col in CSV_COLUMNS if col not in df.columns]
        if missing_columns:
            raise SystemExit(f"Error: Kolom CSV tidak lengkap: {missing_columns}")

        for str_col in ("operasi", "implementasi", "fase", "mesin"):
            df[str_col] = df[str_col].astype(str).str.strip()

        _warn_unexpected_values(df)

        df_ukur = df[df["fase"] == "ukur"].copy()
        if df_ukur.empty:
            raise SystemExit("Error: Tidak ada baris dengan fase == 'ukur'.")

        numeric_columns = ["N", "p", "t_total_s", "t_h2d_s", "t_kernel_s", "t_d2h_s"]
        for col in numeric_columns:
            df_ukur[col] = pd.to_numeric(df_ukur[col], errors="coerce")

        df_ukur = df_ukur.dropna(subset=["N", "t_total_s"]).copy()
        if (df_ukur["N"] % 1 == 0).all():
            df_ukur["N"] = df_ukur["N"].astype(int)

        df_ukur["p_key"] = [
            format_p_key(pv, iv)
            for pv, iv in zip(df_ukur["p"], df_ukur["implementasi"])
        ]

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

        stats_path = target_dir / "summary_stats.csv"
        stats.to_csv(stats_path, index=False)
        print(f"- Ringkasan statistik: {stats_path}")
    elif existing_summary.exists() and existing_summary.stat().st_size > 0:
        print(f"- Membaca langsung ringkasan yang sudah ada: {existing_summary}")
        stats = pd.read_csv(existing_summary)
        stats["operasi"] = stats["operasi"].astype(str).str.strip()
        stats["implementasi"] = stats["implementasi"].astype(str).str.strip()
        stats["N"] = pd.to_numeric(stats["N"], errors="coerce")
        stats = stats.dropna(subset=["N"]).copy()
        if (stats["N"] % 1 == 0).all():
            stats["N"] = stats["N"].astype(int)
        stats["p_key"] = [
            format_p_key(pv, iv)
            for pv, iv in zip(stats["p_key"], stats["implementasi"])
        ]
    else:
        raise SystemExit(
            "Error: Tidak ada file CSV mentah maupun summary_stats.csv untuk dianalisis."
        )

    scaling_rows = []
    for op, (seq_impl, par_impl) in MAPPING_SEQ.items():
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

            t_seq = float(sub_seq["median_total_s"].iloc[0])
            p_numeric = pd.to_numeric(sub_par["p_key"], errors="coerce")
            p1_row = sub_par[p_numeric == 1]
            t_p1 = float(p1_row["median_total_s"].iloc[0]) if not p1_row.empty else np.nan
            if pd.isna(t_p1):
                print(f"[PERINGATAN] Baseline p=1 tidak ditemukan: {op}, N={n_val}")

            for _, row in sub_par.iterrows():
                p_num = pd.to_numeric(row["p_key"], errors="coerce")
                if pd.isna(p_num) or float(p_num) <= 0:
                    continue
                p = int(p_num)
                tp = float(row["median_total_s"])
                if tp <= 0 or pd.isna(tp):
                    continue

                s_abs = (t_seq / tp) if (pd.notna(t_seq) and t_seq > 0) else np.nan
                s_rel = (t_p1 / tp) if (pd.notna(t_p1) and t_p1 > 0) else np.nan
                e_abs = (s_abs / p) if pd.notna(s_abs) else np.nan
                e_rel = (s_rel / p) if pd.notna(s_rel) else np.nan
                kf_rel = (
                    ((1.0 / s_rel) - (1.0 / p)) / (1.0 - (1.0 / p))
                    if (p > 1 and pd.notna(s_rel) and s_rel > 0)
                    else np.nan
                )

                scaling_rows.append({
                    "operasi": op,
                    "N": clean_int_or_val(n_val),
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
    scaling_path = target_dir / "scaling_metrics.csv"
    scaling_df.to_csv(scaling_path, index=False)
    print(f"- Metrik scaling: {scaling_path}")

    _configure_ieee_rcparams()

    be_rows: list[dict[str, object]] = []

    for op, (seq_impl, par_impl) in MAPPING_SEQ.items():
        fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
        sub_op = stats[stats["operasi"] == op].copy()

        s_seq = sub_op[sub_op["implementasi"] == seq_impl].sort_values("N")
        if not s_seq.empty:
            ax.loglog(s_seq["N"], s_seq["median_total_s"], "o-", label="CPU Sequential")

        s_cpu = sub_op[sub_op["implementasi"] == par_impl].copy()
        cpu_best = _select_best_cpu_per_size(s_cpu, size_col="N")
        if not cpu_best.empty:
            ax.loglog(
                cpu_best["N"],
                cpu_best["median_total_s"],
                "s-",
                label="CPU Parallel (terbaik per N)",
            )
            for _, r in cpu_best.iterrows():
                ax.annotate(
                    f"p={r['p_key']}",
                    xy=(r["N"], r["median_total_s"]),
                    xytext=(0, -9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=5.8,
                    color="#1F77B4",
                )

        s_gpu = sub_op[sub_op["implementasi"] == GPU_MAP[op]].sort_values("N")
        if not s_gpu.empty:
            ax.loglog(
                s_gpu["N"],
                s_gpu["median_total_s"],
                "^-",
                label="GPU Total (H2D+Kernel+D2H)",
            )
            kernel = s_gpu.dropna(subset=["median_kernel_s"])
            kernel = kernel[kernel["median_kernel_s"] > 0]
            if not kernel.empty:
                ax.loglog(
                    kernel["N"],
                    kernel["median_kernel_s"],
                    "v--",
                    label="GPU Kernel",
                )

        if not s_gpu.empty:
            gpu_series = s_gpu.groupby("N")["median_total_s"].median()

            if not cpu_best.empty:
                be_best = _interpolate_breakeven_loglog(
                    cpu_best.set_index("N")["median_total_s"],
                    gpu_series,
                )
                be_rows.append({
                    "operasi": op,
                    "pembanding_cpu": "cpu_terbaik_per_N",
                    **be_best,
                })

                if be_best["status"] == "crossed":
                    n_star = float(be_best["x_star"])
                    t_star = float(be_best["t_star_s"])
                    print(
                        f"[BREAK-EVEN] {op} | vs CPU terbaik per N: "
                        f"N* = {format_id_int(n_star)}, "
                        f"t* = {format_id_float(t_star * 1000.0, 4)} ms "
                        f"({be_best['method']})"
                    )
                    ax.scatter(
                        [n_star],
                        [t_star],
                        marker="D",
                        s=28,
                        color="#D62728",
                        edgecolor="white",
                        linewidth=0.5,
                        zorder=6,
                        label="Break-even N*",
                    )
                    note = (
                        f"N* ≈ {format_id_int(n_star)}\n"
                        f"t* ≈ {format_id_float(t_star * 1000.0, 3)} ms\n"
                        "interpolasi log-linear\n"
                        "(bukan titik ukur langsung)"
                    )
                    ax.annotate(
                        note,
                        xy=(n_star, t_star),
                        xytext=(10, -34),
                        textcoords="offset points",
                        fontsize=5.9,
                        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.45", alpha=0.92),
                        arrowprops=dict(arrowstyle="->", lw=0.6, color="0.3"),
                    )
                elif be_best["status"] == "below_min":
                    n_min_tex = _format_power10_tex(float(be_best["x_min"]))
                    print(
                        f"[BREAK-EVEN] {op} | vs CPU terbaik per N: "
                        f"break-even < {format_id_int(be_best['x_min'])}"
                    )
                    ax.text(
                        0.04,
                        0.06,
                        f"break-even < {n_min_tex}",
                        transform=ax.transAxes,
                        fontsize=6.8,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.45", alpha=0.92),
                    )
                elif be_best["status"] == "above_max":
                    n_max_tex = _format_power10_tex(float(be_best["x_max"]))
                    ax.text(
                        0.04,
                        0.06,
                        f"break-even > {n_max_tex}",
                        transform=ax.transAxes,
                        fontsize=6.8,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.45", alpha=0.92),
                    )

            if not s_cpu.empty:
                s_cpu_p = s_cpu.copy()
                s_cpu_p["p_num"] = pd.to_numeric(s_cpu_p["p_key"], errors="coerce")
                s_p8 = s_cpu_p[s_cpu_p["p_num"] == 8].sort_values("N")
                if not s_p8.empty:
                    be_p8 = _interpolate_breakeven_loglog(
                        s_p8.set_index("N")["median_total_s"],
                        gpu_series,
                    )
                    be_rows.append({
                        "operasi": op,
                        "pembanding_cpu": "cpu_p8",
                        **be_p8,
                    })
                    if be_p8["status"] == "crossed":
                        print(
                            f"[BREAK-EVEN] {op} | vs CPU p=8          : "
                            f"N* = {format_id_int(be_p8['x_star'])}, "
                            f"t* = {format_id_float(float(be_p8['t_star_s']) * 1000.0, 4)} ms "
                            f"({be_p8['method']})"
                        )
                    elif be_p8["status"] == "below_min":
                        print(
                            f"[BREAK-EVEN] {op} | vs CPU p=8          : "
                            f"break-even < {format_id_int(be_p8['x_min'])}"
                        )

        ax.set_xlabel("Ukuran sinyal N (sampel)", fontsize=8)
        ax.set_ylabel("Waktu eksekusi median (s)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.6)
        ax.legend(loc="best", frameon=True, fontsize=6.4)
        fig.tight_layout()

        out_fig = plots_dir / f"loglog_{op}.png"
        fig.savefig(out_fig, bbox_inches="tight")
        plt.close(fig)
        print(f"- Grafik tersimpan: {out_fig}")

    if not scaling_df.empty:
        max_n = scaling_df["N"].max()
        max_n_label = clean_int_or_val(max_n)
        sub_n = scaling_df[scaling_df["N"] == max_n]

        for op in sub_n["operasi"].unique():
            d_op = sub_n[sub_n["operasi"] == op].sort_values("p")
            fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), dpi=300)

            axes[0].plot(d_op["p"], d_op["S_rel"], "s--", label="Relative Speedup")
            axes[0].plot(d_op["p"], d_op["p"], "k:", linewidth=0.8, label="Ideal Speedup")
            axes[0].set_xlabel("Jumlah thread p (thread)", fontsize=8)
            axes[0].set_ylabel("Relative speedup S(p) (rasio)", fontsize=8)
            axes[0].tick_params(labelsize=8)
            axes[0].legend(fontsize=6.5)
            axes[0].grid(True, linestyle="--", linewidth=0.4)

            axes[1].plot(d_op["p"], d_op["E_rel"], "s--", label="Relative Efficiency")
            axes[1].axhline(1.0, color="gray", linestyle=":")
            axes[1].set_xlabel("Jumlah thread p (thread)", fontsize=8)
            axes[1].set_ylabel("Relative efficiency E(p) (rasio)", fontsize=8)
            axes[1].tick_params(labelsize=8)
            axes[1].legend(fontsize=6.5)
            axes[1].grid(True, linestyle="--", linewidth=0.4)

            d_kf = d_op[d_op["p"] > 1]
            if not d_kf.empty:
                axes[2].plot(d_kf["p"], d_kf["KF_rel"], "s--", label="Relative Karp-Flatt")
                axes[2].legend(fontsize=6.5)
            axes[2].set_xlabel("Jumlah thread p (thread)", fontsize=8)
            axes[2].set_ylabel("Karp-Flatt e (fraksi)", fontsize=8)
            axes[2].tick_params(labelsize=8)
            axes[2].grid(True, linestyle="--", linewidth=0.4)

            fig.tight_layout()
            out_fig = plots_dir / f"scaling_{op}_N{max_n_label}.png"
            fig.savefig(out_fig, bbox_inches="tight")
            plt.close(fig)
            print(f"- Grafik tersimpan: {out_fig}")

    be_rml_rows = _compute_and_save_rml_artifacts(source_raw_dir, target_dir, plots_dir)
    be_rows.extend(be_rml_rows)

    if be_rows:
        be_path = target_dir / "breakeven_summary.csv"
        pd.DataFrame(be_rows).to_csv(be_path, index=False)
        print(f"- Ringkasan break-even: {be_path}")

    print("[SELESAI] Analisis CSV dan grafik berhasil dibuat.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Harness Topik A (CPU Multi-Core vs GPU + Batch 2x128 RadioML)"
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
        help=f"Direktori dataset lokal (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Direktori hasil CSV & grafik (default: {DEFAULT_RESULTS_DIR}).",
    )
    parser.add_argument(
        "--out-base",
        type=Path,
        default=DEFAULT_OUT_BASE,
        help="Direktori induk untuk `verify --topik A --out ...` (default: verified/).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Izinkan menimpa CSV benchmark yang sudah ada.",
    )
    parser.add_argument(
        "--deep-validasi",
        action="store_true",
        help="Baca isi kunci & jumlah frame NPZ/PKL pada mode validasi.",
    )

    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    results_dir = args.results_dir.resolve()
    out_base = args.out_base.resolve()

    if args.mode == "cpu":
        run_cpu(data_dir=data_dir, results_dir=results_dir, overwrite=args.overwrite)
    elif args.mode == "gpu":
        run_gpu(data_dir=data_dir, results_dir=results_dir, overwrite=args.overwrite)
    elif args.mode == "rml":
        run_rml(data_dir=data_dir, results_dir=results_dir, overwrite=args.overwrite)
    elif args.mode == "validasi":
        run_validasi(
            data_dir=data_dir,
            results_dir=results_dir,
            out_base=out_base,
            deep_validasi=args.deep_validasi,
        )
    elif args.mode == "analyze":
        run_analyze(results_dir=results_dir, protect_existing=False)
    elif args.mode == "all":
        print("[MODE ALL] Menjalankan alur terpadu: validasi -> cpu -> gpu -> rml -> analyze")
        run_validasi(
            data_dir=data_dir,
            results_dir=results_dir,
            out_base=out_base,
            deep_validasi=args.deep_validasi,
        )
        run_cpu(
            data_dir=data_dir,
            results_dir=results_dir,
            overwrite=args.overwrite,
            skip_existing=not args.overwrite,
        )
        run_gpu(
            data_dir=data_dir,
            results_dir=results_dir,
            overwrite=args.overwrite,
            skip_existing=not args.overwrite,
        )
        run_rml(
            data_dir=data_dir,
            results_dir=results_dir,
            overwrite=args.overwrite,
            skip_existing=not args.overwrite,
        )
        run_analyze(
            results_dir=results_dir,
            raw_dir=results_dir / "raw",
            protect_existing=not args.overwrite,
        )
        print("[SELESAI] Mode ALL selesai.")


if __name__ == "__main__":
    main()
