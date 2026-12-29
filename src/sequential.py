
import numpy as np


def fft_seq(x: np.ndarray) -> np.ndarray:
    """
    Menghitung FFT secara sequential menggunakan NumPy.
    Implementasi: numpy_seq.
    
    Input:
        x: array 1D bertipe complex64.

    Output:
        Array hasil FFT bertipe complex64.
    """
    x = np.asarray(x, dtype=np.complex64)

    if x.ndim != 1:
        raise ValueError("Input FFT harus berupa array 1 dimensi.")

    if len(x) == 0:
        raise ValueError("Input FFT tidak boleh kosong.")

    result = np.fft.fft(x)

    return result.astype(np.complex64)


def korelasi_seq(x: np.ndarray, template: np.ndarray) -> np.ndarray:
    """
    Menghitung cross-correlation kompleks secara sequential
    menggunakan perulangan satu thread.
    Implementasi: loop_seq.

    Input:
        x: array 1D bertipe complex64.
        template: array 1D bertipe complex64.

    Output:
        Array hasil korelasi bertipe complex64.
    """
    x = np.asarray(x, dtype=np.complex64)
    template = np.asarray(template, dtype=np.complex64)

    if x.ndim != 1 or template.ndim != 1:
        raise ValueError("Input dan template harus berupa array 1 dimensi.")

    if len(x) == 0:
        raise ValueError("Input tidak boleh kosong.")

    if len(template) == 0:
        raise ValueError("Template tidak boleh kosong.")

    if len(template) > len(x):
        raise ValueError("Panjang template tidak boleh melebihi input.")

    result_length = len(x) - len(template) + 1
    result = np.zeros(result_length, dtype=np.complex64)

    for i in range(result_length):
        total = 0j

        for j in range(len(template)):
            total += x[i + j] * np.conj(template[j])

        result[i] = total

    return result


if __name__ == "__main__":
    # Contoh pengujian FFT
    signal = np.array([1, 2, 3, 4], dtype=np.complex64)

    fft_result = fft_seq(signal)

    print("FFT Result:")
    print(fft_result)
    print("FFT dtype:", fft_result.dtype)

    # Contoh pengujian korelasi
    template = np.array([1, 2], dtype=np.complex64)

    correlation_result = korelasi_seq(signal, template)

    print("\nCorrelation Result:")
    print(correlation_result)
    print("Correlation dtype:", correlation_result.dtype)
