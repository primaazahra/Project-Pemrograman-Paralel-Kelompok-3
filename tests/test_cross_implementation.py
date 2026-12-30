
import unittest
from pathlib import Path

import numpy as np
import scipy.fft

from src.sequential import fft_seq, korelasi_seq
from src.cpu_parallel import (
    korelasi_parallel,
    relative_l2_error,
    set_num_threads,
    get_num_threads,
)

# GPU bersifat opsional di laptop.
try:
    from src.gpu_cupy import (
        import_cupy,
        run_fft_gpu,
        run_corr_valid_gpu,
        build_valid_corr_kernel,
    )

    cp = import_cupy()
    GPU_AVAILABLE = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    cp = None
    GPU_AVAILABLE = False


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "verified" / "topik_a" / "iq_stream_10M_complex64.npy"

TOLERANCE = 1e-4
TEMPLATE_LEN = 128


class CrossImplementationCPUTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not DATASET.exists():
            raise FileNotFoundError(
                f"Dataset tidak ditemukan: {DATASET}"
            )

        cls.stream = np.load(DATASET, mmap_mode="r")

    def test_fft_numpy_vs_scipy(self):
        for n in (10_000, 100_000, 1_000_000):
            with self.subTest(N=n):
                x = np.ascontiguousarray(
                    self.stream[:n],
                    dtype=np.complex64,
                )

                reference = fft_seq(x)
                result = scipy.fft.fft(x, workers=4)

                self.assertEqual(reference.shape, result.shape)
                self.assertEqual(result.dtype, np.complex64)

                error = relative_l2_error(reference, result)

                print(f"FFT CPU N={n}: error={error:.8e}")
                self.assertLess(error, TOLERANCE)

    def test_correlation_sequential_vs_numba(self):
        original_threads = get_num_threads()
        test_threads = min(4, original_threads)

        try:
            set_num_threads(test_threads)
            print(
                f"Jumlah thread pengujian CPU: "
                f"{get_num_threads()}"
            )

            for n in (10_000, 100_000):
                with self.subTest(N=n):
                    x = np.ascontiguousarray(
                        self.stream[:n],
                        dtype=np.complex64,
                    )

                    template = x[:TEMPLATE_LEN].copy()

                    reference = korelasi_seq(x, template)
                    result = korelasi_parallel(x, template)

                    self.assertEqual(
                        reference.shape,
                        result.shape,
                    )
                    self.assertEqual(
                        result.dtype,
                        np.complex64,
                    )

                    error = relative_l2_error(
                        reference,
                        result,
                    )

                    print(
                        f"Korelasi CPU N={n}: "
                        f"error={error:.8e}"
                    )

                    self.assertLess(error, TOLERANCE)

        finally:
            set_num_threads(original_threads)


@unittest.skipUnless(
    GPU_AVAILABLE,
    "GPU NVIDIA/CuPy tidak tersedia. Jalankan di Colab T4.",
)
class CrossImplementationGPUTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not DATASET.exists():
            raise FileNotFoundError(
                f"Dataset tidak ditemukan: {DATASET}"
            )

        cls.stream = np.load(DATASET, mmap_mode="r")

    def test_fft_three_implementations(self):
        for n in (10_000, 100_000, 1_000_000):
            with self.subTest(N=n):
                x = np.ascontiguousarray(
                    self.stream[:n],
                    dtype=np.complex64,
                )

                reference = fft_seq(x)
                cpu_result = scipy.fft.fft(x, workers=4)
                gpu_result, _ = run_fft_gpu(x)

                self.assertEqual(
                    reference.shape,
                    gpu_result.shape,
                )
                self.assertEqual(
                    gpu_result.dtype,
                    np.complex64,
                )

                cpu_error = relative_l2_error(
                    reference,
                    cpu_result,
                )
                gpu_error = relative_l2_error(
                    reference,
                    gpu_result,
                )

                print(
                    f"FFT N={n}: "
                    f"CPU={cpu_error:.8e}, "
                    f"GPU={gpu_error:.8e}"
                )

                self.assertLess(cpu_error, TOLERANCE)
                self.assertLess(gpu_error, TOLERANCE)

    def test_correlation_three_implementations(self):
        kernel = build_valid_corr_kernel(cp, TEMPLATE_LEN)

        for n in (10_000, 100_000):
            with self.subTest(N=n):
                x = np.ascontiguousarray(
                    self.stream[:n],
                    dtype=np.complex64,
                )

                template = x[:TEMPLATE_LEN].copy()

                reference = korelasi_seq(x, template)
                cpu_result = korelasi_parallel(x, template)

                gpu_result, _ = run_corr_valid_gpu(
                    x,
                    template,
                    kernel=kernel,
                )

                self.assertEqual(
                    reference.shape,
                    gpu_result.shape,
                )
                self.assertEqual(
                    gpu_result.dtype,
                    np.complex64,
                )

                cpu_error = relative_l2_error(
                    reference,
                    cpu_result,
                )
                gpu_error = relative_l2_error(
                    reference,
                    gpu_result,
                )

                print(
                    f"Korelasi N={n}: "
                    f"CPU={cpu_error:.8e}, "
                    f"GPU={gpu_error:.8e}"
                )

                self.assertLess(cpu_error, TOLERANCE)
                self.assertLess(gpu_error, TOLERANCE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
