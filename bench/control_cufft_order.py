"""Uji kontrol pembalikan urutan pemanggilan plan cuFFT (Google Colab T4).

Jalankan pada sesi CUDA/Colab baru (setelah Restart session) agar konteks
dan cache plan cuFFT masih bersih.
"""

import time

import cupy as cp

# 1. Pancing inisialisasi GPU (sama seperti cold_start_init)
_ = cp.zeros(1)
cp.cuda.Stream.null.synchronize()

# 2. Uji plan cuFFT dengan urutan dibalik (100 ribu dulu, baru 10 ribu)
for n in [100_000, 10_000, 1_000_000, 10_000_000]:
    x = cp.zeros(n, dtype=cp.complex64)
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    _ = cp.fft.fft(x)
    cp.cuda.Stream.null.synchronize()
    print(f"N={n:>10} -> {(time.perf_counter() - t0) * 1000:.2f} ms")
