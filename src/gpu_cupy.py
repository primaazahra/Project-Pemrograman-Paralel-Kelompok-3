from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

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


@dataclass
class GpuTiming:
    t_h2d_s: float
    t_kernel_s: float
    t_d2h_s: float

    @property
    def t_total_s(self) -> float:
        return self.t_h2d_s + self.t_kernel_s + self.t_d2h_s


def import_cupy():
    try:
        import cupy as cp
        return cp
    except ImportError as exc:
        raise RuntimeError("CuPy tidak tersedia di lingkungan ini.") from exc


def cp_ms_to_s(ms: float) -> float:
    return float(ms) / 1000.0


def make_events(cp) -> tuple:
    return (
        (cp.cuda.Event(), cp.cuda.Event()),
        (cp.cuda.Event(), cp.cuda.Event()),
        (cp.cuda.Event(), cp.cuda.Event()),
    )


def elapsed_s(start_ev, end_ev) -> float:
    return cp_ms_to_s(import_cupy().cuda.get_elapsed_time(start_ev, end_ev))


def cold_start_init(cp) -> float:
    t0 = time.perf_counter()
    _ = cp.zeros(1, dtype=cp.complex64)
    cp.cuda.Stream.null.synchronize()
    return time.perf_counter() - t0


def cold_start_plan(cp, n: int) -> float:
    x = cp.zeros(n, dtype=cp.complex64)
    t0 = time.perf_counter()
    _ = cp.fft.fft(x)
    cp.cuda.Stream.null.synchronize()
    return time.perf_counter() - t0


def run_fft_gpu(x_host: np.ndarray) -> tuple[np.ndarray, GpuTiming]:
    cp = import_cupy()
    x_c64 = np.ascontiguousarray(x_host, dtype=np.complex64)
    (h2d_s, h2d_e), (k_s, k_e), (d2h_s, d2h_e) = make_events(cp)

    h2d_s.record()
    x_gpu = cp.asarray(x_c64)
    h2d_e.record()
    h2d_e.synchronize()

    k_s.record()
    y_gpu = cp.fft.fft(x_gpu)
    k_e.record()
    k_e.synchronize()

    d2h_s.record()
    y_host = cp.asnumpy(y_gpu)
    d2h_e.record()
    d2h_e.synchronize()

    timing = GpuTiming(
        t_h2d_s=elapsed_s(h2d_s, h2d_e),
        t_kernel_s=elapsed_s(k_s, k_e),
        t_d2h_s=elapsed_s(d2h_s, d2h_e),
    )
    return y_host.astype(np.complex64, copy=False), timing


def build_valid_corr_kernel(cp, m: int):
    # Cross-correlation mode="valid": y[i] = sum_j x[i + j] * conj(t[j])
    # Sesuaikan kembali bila nilai M atau definisi konjugasi diubah tim.
    code = r"""
    extern "C" __global__
    void corr_valid_c64(const float2* x, const float2* t, float2* y, int n_out, int m) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n_out) return;
        float acc_r = 0.0f;
        float acc_i = 0.0f;
        for (int j = 0; j < m; ++j) {
            float2 xv = x[i + j];
            float2 tv = t[j];
            acc_r += xv.x * tv.x + xv.y * tv.y;
            acc_i += xv.y * tv.x - xv.x * tv.y;
        }
        y[i].x = acc_r;
        y[i].y = acc_i;
    }
    """
    _ = m
    return cp.RawKernel(code, "corr_valid_c64")


def run_corr_valid_gpu(
    x_host: np.ndarray,
    template_host: np.ndarray,
    kernel=None,
) -> tuple[np.ndarray, GpuTiming]:
    cp = import_cupy()
    x_c64 = np.ascontiguousarray(x_host, dtype=np.complex64)
    t_c64 = np.ascontiguousarray(template_host, dtype=np.complex64)
    m = int(t_c64.size)
    n_out = int(x_c64.size) - m + 1
    if n_out <= 0:
        raise ValueError("Panjang sinyal harus >= panjang template.")

    kernel = kernel or build_valid_corr_kernel(cp, m)
    y_gpu = cp.empty(n_out, dtype=cp.complex64)
    (h2d_s, h2d_e), (k_s, k_e), (d2h_s, d2h_e) = make_events(cp)

    h2d_s.record()
    x_gpu = cp.asarray(x_c64)
    t_gpu = cp.asarray(t_c64)
    h2d_e.record()
    h2d_e.synchronize()

    threads = 256
    blocks = (n_out + threads - 1) // threads

    k_s.record()
    kernel((blocks,), (threads,), (x_gpu, t_gpu, y_gpu, np.int32(n_out), np.int32(m)))
    k_e.record()
    k_e.synchronize()

    d2h_s.record()
    y_host = cp.asnumpy(y_gpu)
    d2h_e.record()
    d2h_e.synchronize()

    timing = GpuTiming(
        t_h2d_s=elapsed_s(h2d_s, h2d_e),
        t_kernel_s=elapsed_s(k_s, k_e),
        t_d2h_s=elapsed_s(d2h_s, d2h_e),
    )
    return y_host.astype(np.complex64, copy=False), timing


def relative_l2_error(y_ref: np.ndarray, y_test: np.ndarray) -> float:
    ref = np.asarray(y_ref, dtype=np.complex128)
    test = np.asarray(y_test, dtype=np.complex128)
    denom = float(np.linalg.norm(ref))
    if denom == 0.0:
        return 0.0 if float(np.linalg.norm(test)) == 0.0 else float("inf")
    return float(np.linalg.norm(ref - test) / denom)


def is_valid_output(y_ref: np.ndarray, y_test: np.ndarray, tol: float = 1e-4) -> bool:
    return relative_l2_error(y_ref, y_test) < tol


def run_measured_loops(
    fn: Callable[[], tuple[np.ndarray, GpuTiming]],
    warmup_runs: int = 1,
    measure_runs: int = 5,
) -> dict[str, list[tuple[str, GpuTiming]]]:
    records: dict[str, list[tuple[str, GpuTiming]]] = {"warmup": [], "ukur": []}
    for i in range(warmup_runs):
        _, timing = fn()
        records["warmup"].append((f"w{i}", timing))
    for i in range(measure_runs):
        _, timing = fn()
        records["ukur"].append((f"r{i}", timing))
    return records


def load_verified_stream(
    verified_dir: Path | str = Path("verified/topik_a"),
) -> np.ndarray:
    stream_path = Path(verified_dir) / "iq_stream_10M_complex64.npy"
    if not stream_path.exists():
        raise FileNotFoundError(f"Dataset belum ada: {stream_path}")
    return np.load(stream_path, mmap_mode="r")


def _append_rows(out_csv: Path, rows: list[dict]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not out_csv.exists()) or (out_csv.stat().st_size == 0)
    with open(out_csv, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def run_gpu_benchmark(
    data_dir: Path | str = Path("verified/topik_a"),
    out_csv: Path | str = Path("results/raw/gpu_results.csv"),
    mesin: str = "nailacolab_t4",
    sizes: tuple[int, ...] = (10_000, 100_000, 1_000_000, 10_000_000),
    template_len: int = 128,
    warmup_runs: int = 1,
    measure_runs: int = 5,
) -> Path:
    cp = import_cupy()
    out_path = Path(out_csv)
    stream = load_verified_stream(data_dir)
    template = np.ascontiguousarray(stream[:template_len], dtype=np.complex64)

    rows: list[dict] = []

    t_init = cold_start_init(cp)
    for op, impl in (("fft", "cupy_fft"), ("korelasi", "cupy_korelasi")):
        rows.append({
            "operasi": op,
            "implementasi": impl,
            "N": "",
            "p": "",
            "run_id": "init",
            "fase": "cold_start_init",
            "t_total_s": "",
            "t_h2d_s": "",
            "t_kernel_s": "",
            "t_d2h_s": "",
            "t_cold_start_s": t_init,
            "mesin": mesin,
        })

    kernel = build_valid_corr_kernel(cp, template_len)

    for n in sizes:
        x = np.ascontiguousarray(stream[:n], dtype=np.complex64)

        t_plan = cold_start_plan(cp, n)
        rows.append({
            "operasi": "fft",
            "implementasi": "cupy_fft",
            "N": n,
            "p": "",
            "run_id": "plan",
            "fase": "cold_start_plan",
            "t_total_s": "",
            "t_h2d_s": "",
            "t_kernel_s": "",
            "t_d2h_s": "",
            "t_cold_start_s": t_plan,
            "mesin": mesin,
        })

        fft_runs = run_measured_loops(
            lambda x_in=x: run_fft_gpu(x_in),
            warmup_runs=warmup_runs,
            measure_runs=measure_runs,
        )
        for fase, items in fft_runs.items():
            for run_id, timing in items:
                rows.append({
                    "operasi": "fft",
                    "implementasi": "cupy_fft",
                    "N": n,
                    "p": "",
                    "run_id": run_id,
                    "fase": fase,
                    "t_total_s": timing.t_total_s,
                    "t_h2d_s": timing.t_h2d_s,
                    "t_kernel_s": timing.t_kernel_s,
                    "t_d2h_s": timing.t_d2h_s,
                    "t_cold_start_s": "",
                    "mesin": mesin,
                })

        corr_runs = run_measured_loops(
            lambda x_in=x, t_in=template, k=kernel: run_corr_valid_gpu(x_in, t_in, k),
            warmup_runs=warmup_runs,
            measure_runs=measure_runs,
        )
        for fase, items in corr_runs.items():
            for run_id, timing in items:
                rows.append({
                    "operasi": "korelasi",
                    "implementasi": "cupy_korelasi",
                    "N": n,
                    "p": "",
                    "run_id": run_id,
                    "fase": fase,
                    "t_total_s": timing.t_total_s,
                    "t_h2d_s": timing.t_h2d_s,
                    "t_kernel_s": timing.t_kernel_s,
                    "t_d2h_s": timing.t_d2h_s,
                    "t_cold_start_s": "",
                    "mesin": mesin,
                })

    _append_rows(out_path, rows)
    return out_path
