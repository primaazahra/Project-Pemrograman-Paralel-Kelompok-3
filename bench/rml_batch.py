
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import csv
import hashlib
import pickle
import time
from pathlib import Path

import numpy as np


PKL_SHA256_EXPECTED = (
    "b29ccc25b00d0718cd3b70ffa9158662ec83f6d9b63ffd845c7bcbe3b3096e8c"
)

BATCH_SIZES: tuple[int, ...] = (1_000, 10_000, 100_000)

RML_SUMMARY_COLUMNS = [
    "dataset",
    "K",
    "implementasi",
    "p",
    "run_id",
    "fase",
    "median_total_s",
    "mean_total_s",
    "std_total_s",
    "median_h2d_s",
    "median_kernel_s",
    "median_d2h_s",
    "t_cold_start_s",
    "rel_l2_c128",
    "idx_template",
    "y_template_abs",
    "max_y_abs",
    "argmax_idx",
    "is_template_max",
]


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()

    with open(Path(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)

    return h.hexdigest()


def load_radioml_frames(
    pkl_path: Path | str,
    verify_hash: bool = True,
):
    p = Path(pkl_path)

    if verify_hash:
        got = sha256_file(p)

        if got != PKL_SHA256_EXPECTED:
            raise ValueError(
                f"SHA-256 mismatch: {got} != {PKL_SHA256_EXPECTED}"
            )

    with open(p, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    keys = sorted(data.keys())
    arrays = []
    idx_template = None
    offset = 0

    for key in keys:
        arr = np.asarray(data[key])

        if key == ("QPSK", 18) and idx_template is None:
            idx_template = offset

        arrays.append(arr)
        offset += int(arr.shape[0])

    if not arrays:
        raise ValueError("Dataset RadioML tidak memiliki frame.")

    frames = np.concatenate(arrays, axis=0)

    z = (
        frames[:, 0, :] + 1j * frames[:, 1, :]
    ).astype(np.complex64, copy=False)

    if idx_template is None:
        raise ValueError("Template QPSK SNR 18 dB tidak ditemukan.")

    t = z[idx_template].copy()

    return z, t, idx_template, keys


def load_synth_frames(npz_path: Path | str) -> np.ndarray:
    with np.load(Path(npz_path), allow_pickle=False) as npz:
        X = np.asarray(npz["X"])

    return (
        X[:, 0, :] + 1j * X[:, 1, :]
    ).astype(np.complex64, copy=False)


def rel_l2_complex128(
    z_batch: np.ndarray,
    t_c64: np.ndarray,
    y_test: np.ndarray,
) -> float:
    ref = np.einsum(
        "kj,j->k",
        z_batch.astype(np.complex128),
        np.conj(t_c64.astype(np.complex128)),
    )

    denom = float(np.linalg.norm(ref))
    test_128 = y_test.astype(np.complex128)

    if denom == 0.0:
        return (
            0.0
            if float(np.linalg.norm(test_128)) == 0.0
            else float("inf")
        )

    return float(np.linalg.norm(ref - test_128) / denom)


def corr_seq_batch(
    z_batch: np.ndarray,
    t_c64: np.ndarray,
) -> np.ndarray:
    return np.einsum(
        "kj,j->k",
        z_batch,
        np.conj(t_c64),
    ).astype(np.complex64, copy=False)


def summarize_runs(times_s) -> tuple[float, float, float]:
    arr = np.asarray(times_s, dtype=np.float64)

    ddof = 1 if arr.size > 1 else 0

    return (
        float(np.median(arr)),
        float(np.mean(arr)),
        float(np.std(arr, ddof=ddof)),
    )


def _build_numba_batch_corr():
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

                acc_re += (
                    zv.real * tv.real - zv.imag * tv.imag
                )

                acc_im += (
                    zv.real * tv.imag + zv.imag * tv.real
                )

            out[k] = np.complex64(acc_re + 1j * acc_im)

        return out

    return _corr_batch_numba


def _template_info(
    y_arr: np.ndarray,
    idx_tpl: int | None,
    k_val: int,
) -> dict:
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


def _base_row(
    dataset: str,
    k_val: int,
    implementation: str,
    p_value: object,
    phase: str,
    run_id: str,
) -> dict:
    return {
        "dataset": dataset,
        "K": k_val,
        "implementasi": implementation,
        "p": p_value,
        "run_id": run_id,
        "fase": phase,
        "median_total_s": "",
        "mean_total_s": "",
        "std_total_s": "",
        "median_h2d_s": "",
        "median_kernel_s": "",
        "median_d2h_s": "",
        "t_cold_start_s": "",
        "rel_l2_c128": "",
        "idx_template": "",
        "y_template_abs": "",
        "max_y_abs": "",
        "argmax_idx": "",
        "is_template_max": "",
    }


def _write_rows_safe(
    out_csv: Path,
    rows: list[dict],
    overwrite: bool = False,
) -> bool:
    if not rows:
        return False

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if out_csv.exists() and out_csv.stat().st_size > 0:
        if not overwrite:
            print(
                f"[AMAN] CSV sudah ada, tidak ditimpa: {out_csv}"
            )
            return False

    mode = "w"

    with open(
        out_csv,
        mode,
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=RML_SUMMARY_COLUMNS,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in rows:
            writer.writerow({
                col: row.get(col, "")
                for col in RML_SUMMARY_COLUMNS
            })

    return True


def run_rml_benchmark(
    data_dir: Path,
    out_dir: Path,
    summary_dir: Path | None = None,
    overwrite: bool = False,
    n_warmup: int = 2,
    n_runs: int = 5,
    verify_hash: bool = True,
) -> str:
    if n_warmup < 1:
        raise ValueError("Jumlah warm-up minimal satu kali.")

    if n_runs < 5:
        raise ValueError("Jumlah pengukuran minimal lima kali.")

    data_dir = Path(data_dir)
    out_dir = Path(out_dir)

    cpu_out_csv = out_dir / "rml_cpu_results.csv"
    gpu_out_csv = out_dir / "rml_gpu_results.csv"

    pkl_path = data_dir / "RML2016.10a_dict.pkl"
    npz_path = data_dir / "frames_sintetis_N2x128.npz"

    print(
        "[MODE RML] Menyiapkan benchmark korelasi batch 2x128 "
        "(RadioML / NPZ)..."
    )

    datasets = []
    rml_template = None

    if pkl_path.exists():
        z_rml, t_rml, idx_tpl, keys = load_radioml_frames(
            pkl_path,
            verify_hash=verify_hash,
        )

        rml_template = t_rml.copy()

        k_rml = sorted(
            {
                int(k)
                for k in BATCH_SIZES
                if int(k) <= len(z_rml)
            }
            | {len(z_rml)}
        )

        print(
            f"- [ADA] RadioML2016.10a: {len(keys)} kunci, "
            f"{len(z_rml):,} frame, "
            f"idx_template={idx_tpl}, K={k_rml}"
        )

        datasets.append((
            "radioml_2016_10a",
            z_rml,
            rml_template,
            idx_tpl,
            k_rml,
        ))

    else:
        print(f"- [TIDAK ADA] RadioML pkl: {pkl_path}")

    if npz_path.exists():
        z_npz = load_synth_frames(npz_path)

        if rml_template is None:
            print(
                "[LEWAT] NPZ tidak dijalankan karena template "
                "QPSK SNR 18 dB dari RadioML belum tersedia."
            )

        else:
            k_npz = [
                k
                for k in (1_000, 10_000, 15_000)
                if k <= len(z_npz)
            ]

            if k_npz:
                print(
                    f"- [ADA] NPZ sintetis: {len(z_npz):,} frame, "
                    f"K={k_npz}, "
                    "template=RadioML QPSK SNR 18 dB"
                )

                datasets.append((
                    "frames_sintetis_npz",
                    z_npz,
                    rml_template.copy(),
                    None,
                    k_npz,
                ))

            else:
                print(
                    "[LEWAT] Jumlah frame NPZ kurang dari "
                    "ukuran batch minimum 1.000."
                )

    else:
        print(f"- [TIDAK ADA] NPZ sintetis: {npz_path}")

    if not datasets:
        raise RuntimeError(
            "Tidak ada dataset RML yang dapat dijalankan."
        )

    # ---------------------------------------------------------
    # CPU BENCHMARK
    # ---------------------------------------------------------

    cpu_rows = []

    if cpu_out_csv.exists() and cpu_out_csv.stat().st_size > 0:
        if not overwrite:
            print(
                f"[AMAN] RML CPU dilewati karena CSV sudah ada: "
                f"{cpu_out_csv}"
            )
        else:
            cpu_out_csv.unlink()

    if not cpu_out_csv.exists() or cpu_out_csv.stat().st_size == 0:
        nb_kernel = None
        nb_threads_available = []

        try:
            import numba

            nb_kernel = _build_numba_batch_corr()

            max_nb = int(numba.config.NUMBA_NUM_THREADS)

            nb_threads_available = [
                p for p in (1, 2, 4, 8)
                if p <= max_nb
            ]

            if not nb_threads_available:
                print(
                    "[PERINGATAN] Tidak ada konfigurasi "
                    "thread Numba yang tersedia."
                )

            elif max_nb < 8:
                print(
                    f"[PERINGATAN] NUMBA_NUM_THREADS={max_nb}; "
                    f"thread yang dijalankan: {nb_threads_available}"
                )

        except ImportError:
            print(
                "[PERINGATAN] Numba tidak tersedia; "
                "hanya menjalankan NumPy."
            )

        cold_start_recorded = False

        for ds_name, z_all, t_vec, idx_tpl, k_list in datasets:
            t_conj = np.ascontiguousarray(
                np.conj(t_vec).astype(np.complex64)
            )

            for k_val in k_list:
                z_batch = np.ascontiguousarray(z_all[:k_val])

                # Cold-start JIT, dicatat satu kali.
                if (
                    nb_kernel is not None
                    and not cold_start_recorded
                    and 1 in nb_threads_available
                ):
                    import numba

                    numba.set_num_threads(1)

                    t0 = time.perf_counter()
                    y_cold = nb_kernel(z_batch, t_conj)
                    cold_elapsed = time.perf_counter() - t0

                    cold_row = _base_row(
                        ds_name,
                        k_val,
                        "numba_prange",
                        1,
                        "cold_start_jit",
                        "jit",
                    )

                    cold_row["t_cold_start_s"] = cold_elapsed
                    cold_row["rel_l2_c128"] = rel_l2_complex128(
                        z_batch,
                        t_vec,
                        y_cold,
                    )

                    cpu_rows.append(cold_row)
                    cold_start_recorded = True

                # NumPy warm-up.
                for warm_idx in range(n_warmup):
                    t0 = time.perf_counter()
                    corr_seq_batch(z_batch, t_vec)
                    elapsed = time.perf_counter() - t0

                    row = _base_row(
                        ds_name,
                        k_val,
                        "numpy_seq",
                        1,
                        "warmup",
                        f"warmup_{warm_idx + 1}",
                    )

                    row["median_total_s"] = elapsed
                    row["median_kernel_s"] = elapsed

                    cpu_rows.append(row)

                # NumPy measurement.
                times_seq = []
                y_seq = None

                for _ in range(n_runs):
                    t0 = time.perf_counter()
                    y_seq = corr_seq_batch(z_batch, t_vec)
                    times_seq.append(time.perf_counter() - t0)

                med_s, mean_s, std_s = summarize_runs(times_seq)

                err_seq = rel_l2_complex128(
                    z_batch,
                    t_vec,
                    y_seq,
                )

                tpl_info = _template_info(
                    y_seq,
                    idx_tpl,
                    k_val,
                )

                row = _base_row(
                    ds_name,
                    k_val,
                    "numpy_seq",
                    1,
                    "ukur",
                    "summary",
                )

                row.update({
                    "median_total_s": med_s,
                    "mean_total_s": mean_s,
                    "std_total_s": std_s,
                    "median_h2d_s": 0.0,
                    "median_kernel_s": med_s,
                    "median_d2h_s": 0.0,
                    "rel_l2_c128": err_seq,
                    **tpl_info,
                })

                cpu_rows.append(row)

                if (
                    ds_name == "radioml_2016_10a"
                    and tpl_info["y_template_abs"] != ""
                ):
                    print(
                        f"  [CEK TEMPLATE] K={k_val:,} | "
                        f"|y[{idx_tpl}]|="
                        f"{tpl_info['y_template_abs']:.6g} | "
                        f"max|y|={tpl_info['max_y_abs']:.6g} | "
                        f"argmax={tpl_info['argmax_idx']} | "
                        f"is_max={tpl_info['is_template_max']}"
                    )

                if nb_kernel is None:
                    continue

                import numba

                for p_val in nb_threads_available:
                    numba.set_num_threads(p_val)

                    # Numba warm-up.
                    for warm_idx in range(n_warmup):
                        t0 = time.perf_counter()
                        nb_kernel(z_batch, t_conj)
                        elapsed = time.perf_counter() - t0

                        warm_row = _base_row(
                            ds_name,
                            k_val,
                            "numba_prange",
                            p_val,
                            "warmup",
                            f"warmup_{warm_idx + 1}",
                        )

                        warm_row["median_total_s"] = elapsed
                        warm_row["median_kernel_s"] = elapsed

                        cpu_rows.append(warm_row)

                    # Numba measurement.
                    times_nb = []
                    y_nb = None

                    for _ in range(n_runs):
                        t0 = time.perf_counter()
                        y_nb = nb_kernel(z_batch, t_conj)
                        times_nb.append(time.perf_counter() - t0)

                    med_p, mean_p, std_p = summarize_runs(times_nb)

                    err_nb = rel_l2_complex128(
                        z_batch,
                        t_vec,
                        y_nb,
                    )

                    tpl_nb = _template_info(
                        y_nb,
                        idx_tpl,
                        k_val,
                    )

                    row = _base_row(
                        ds_name,
                        k_val,
                        "numba_prange",
                        p_val,
                        "ukur",
                        "summary",
                    )

                    row.update({
                        "median_total_s": med_p,
                        "mean_total_s": mean_p,
                        "std_total_s": std_p,
                        "median_h2d_s": 0.0,
                        "median_kernel_s": med_p,
                        "median_d2h_s": 0.0,
                        "rel_l2_c128": err_nb,
                        **tpl_nb,
                    })

                    cpu_rows.append(row)

        if cpu_rows:
            _write_rows_safe(
                cpu_out_csv,
                cpu_rows,
                overwrite=overwrite,
            )

            print(
                f"[SELESAI] RML CPU tersimpan: {cpu_out_csv} "
                f"({len(cpu_rows)} baris)"
            )

    # ---------------------------------------------------------
    # GPU BENCHMARK
    # ---------------------------------------------------------

    if gpu_out_csv.exists() and gpu_out_csv.stat().st_size > 0:
        if not overwrite:
            print(
                f"[AMAN] RML GPU dilewati karena CSV sudah ada: "
                f"{gpu_out_csv}"
            )

            return str(cpu_out_csv)

        gpu_out_csv.unlink()

    try:
        import cupy as cp

        device_count = int(cp.cuda.runtime.getDeviceCount())

        if device_count < 1:
            print(
                "[LEWAT] Tidak ada perangkat CUDA. "
                "RML GPU dilewati."
            )
            return str(cpu_out_csv)

        cp.cuda.Device(0).use()

    except Exception as exc:
        print(
            "[LEWAT] CuPy/CUDA tidak siap. "
            "RML GPU dilewati. "
            f"Detail: {exc}"
        )

        return str(cpu_out_csv)

    gpu_rows = []

    for ds_name, z_all, t_vec, idx_tpl, k_list in datasets:
        t_conj_h = np.ascontiguousarray(
            np.conj(t_vec).astype(np.complex64)
        )

        for k_val in k_list:
            z_batch = np.ascontiguousarray(z_all[:k_val])

            # GPU warm-up.
            for warm_idx in range(n_warmup):
                t0 = time.perf_counter()

                z_d = cp.asarray(z_batch)
                t_d = cp.asarray(t_conj_h)

                y_d = z_d @ t_d
                cp.asnumpy(y_d)

                cp.cuda.Stream.null.synchronize()

                elapsed = time.perf_counter() - t0

                warm_row = _base_row(
                    ds_name,
                    k_val,
                    "cupy_korelasi",
                    "",
                    "warmup",
                    f"warmup_{warm_idx + 1}",
                )

                warm_row["median_total_s"] = elapsed
                gpu_rows.append(warm_row)

            totals = []
            h2ds = []
            kernels = []
            d2hs = []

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

                h2ds.append(
                    cp.cuda.get_elapsed_time(e0, e1) / 1000.0
                )

                kernels.append(
                    cp.cuda.get_elapsed_time(e1, e2) / 1000.0
                )

                d2hs.append(
                    cp.cuda.get_elapsed_time(e2, e3) / 1000.0
                )

                totals.append(
                    cp.cuda.get_elapsed_time(e0, e3) / 1000.0
                )

            med_t, mean_t, std_t = summarize_runs(totals)
            med_h2d, _, _ = summarize_runs(h2ds)
            med_kernel, _, _ = summarize_runs(kernels)
            med_d2h, _, _ = summarize_runs(d2hs)

            err_gpu = rel_l2_complex128(
                z_batch,
                t_vec,
                y_gpu,
            )

            tpl_gpu = _template_info(
                y_gpu,
                idx_tpl,
                k_val,
            )

            row = _base_row(
                ds_name,
                k_val,
                "cupy_korelasi",
                "",
                "ukur",
                "summary",
            )

            row.update({
                "median_total_s": med_t,
                "mean_total_s": mean_t,
                "std_total_s": std_t,
                "median_h2d_s": med_h2d,
                "median_kernel_s": med_kernel,
                "median_d2h_s": med_d2h,
                "rel_l2_c128": err_gpu,
                **tpl_gpu,
            })

            gpu_rows.append(row)

    if gpu_rows:
        _write_rows_safe(
            gpu_out_csv,
            gpu_rows,
            overwrite=overwrite,
        )

        print(
            f"[SELESAI] RML GPU tersimpan: {gpu_out_csv} "
            f"({len(gpu_rows)} baris)"
        )

    return str(cpu_out_csv)
