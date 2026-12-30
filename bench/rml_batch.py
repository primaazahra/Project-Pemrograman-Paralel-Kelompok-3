from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import csv
import hashlib
import pickle
from pathlib import Path
import numpy as np

PKL_SHA256_EXPECTED = "b29ccc25b00d0718cd3b70ffa9158662ec83f6d9b63ffd845c7bcbe3b3096e8c"
BATCH_SIZES: tuple[int, ...] = (1_000, 10_000, 100_000)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_radioml_frames(pkl_path: Path | str, verify_hash: bool = True):
    p = Path(pkl_path)
    if verify_hash:
        got = sha256_file(p)
        if got != PKL_SHA256_EXPECTED:
            raise ValueError(f"SHA-256 mismatch: {got} != {PKL_SHA256_EXPECTED}")
    with open(p, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    keys = sorted(data.keys())
    arrays, idx_template, offset = [], None, 0
    for k in keys:
        arr = np.asarray(data[k])
        if k == ("QPSK", 18) and idx_template is None:
            idx_template = offset
        arrays.append(arr)
        offset += int(arr.shape[0])
    frames = np.concatenate(arrays, axis=0)
    z = (frames[:, 0, :] + 1j * frames[:, 1, :]).astype(np.complex64, copy=False)
    t = z[idx_template].copy() if idx_template is not None else z[0].copy()
    return z, t, idx_template, keys


def load_synth_frames(npz_path: Path | str) -> np.ndarray:
    npz = np.load(Path(npz_path), allow_pickle=False)
    X = np.asarray(npz["X"])
    return (X[:, 0, :] + 1j * X[:, 1, :]).astype(np.complex64, copy=False)


def rel_l2_complex128(z_batch: np.ndarray, t_c64: np.ndarray, y_test: np.ndarray) -> float:
    ref = np.einsum(
        "kj,j->k",
        z_batch.astype(np.complex128),
        np.conj(t_c64.astype(np.complex128)),
    )
    denom = float(np.linalg.norm(ref))
    test_128 = y_test.astype(np.complex128)
    if denom == 0.0:
        return 0.0 if float(np.linalg.norm(test_128)) == 0.0 else float("inf")
    return float(np.linalg.norm(ref - test_128) / denom)


def corr_seq_batch(z_batch: np.ndarray, t_c64: np.ndarray) -> np.ndarray:
    return np.einsum("kj,j->k", z_batch, np.conj(t_c64)).astype(np.complex64, copy=False)


def summarize_runs(times_s) -> tuple[float, float, float]:
    arr = np.asarray(times_s, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return float(np.median(arr)), float(np.mean(arr)), float(np.std(arr, ddof=ddof))


def append_csv(out_csv: Path | str, rows: list[dict]) -> None:
    if not rows:
        return
    p = Path(out_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not p.exists()) or (p.stat().st_size == 0)
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            w.writeheader()
        w.writerows(rows)
