
import numpy as np

from src.sequential import (
    fft_seq,
    korelasi_seq,
)


def relative_l2_error(reference, result):
    reference = np.asarray(reference, dtype=np.complex128)
    result = np.asarray(result, dtype=np.complex128)

    if reference.shape != result.shape:
        raise ValueError("Bentuk output tidak sama.")

    denominator = np.linalg.norm(reference)

    if denominator == 0:
        return 0.0 if np.linalg.norm(result) == 0 else float("inf")

    return float(np.linalg.norm(reference - result) / denominator)


def test_fft():
    x = np.array([1, 2, 3, 4], dtype=np.complex64)

    result = fft_seq(x)
    reference = np.fft.fft(x)

    error = relative_l2_error(reference, result)

    assert result.shape == reference.shape
    assert result.dtype == np.complex64
    assert error < 1e-4

    print("PASS: FFT correctness")


def test_correlation():
    x = np.array([1, 2, 3, 4], dtype=np.complex64)
    template = np.array([1, 2], dtype=np.complex64)

    result = korelasi_seq(x, template)

    # Referensi dihitung langsung menggunakan rumus cross-correlation.
    reference = np.array([
        sum(
            x[i + j] * np.conj(template[j])
            for j in range(len(template))
        )
        for i in range(len(x) - len(template) + 1)
    ], dtype=np.complex64)

    error = relative_l2_error(reference, result)

    assert result.shape == reference.shape
    assert result.dtype == np.complex64
    assert error < 1e-4

    print("PASS: Correlation correctness")


if __name__ == "__main__":
    test_fft()
    test_correlation()

    print("Semua pengujian berhasil.")
