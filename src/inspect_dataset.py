
import json
from pathlib import Path

import numpy as np

# Lokasi dataset
DATA_DIR = Path("verified/topik_a")

print("=== DATASET MANIFEST ===")

manifest_path = DATA_DIR / "dataset_manifest.json"

with open(manifest_path, "r", encoding="utf-8") as file:
    manifest = json.load(file)

print(json.dumps(manifest, indent=4, ensure_ascii=False))

print("\n=== FFT DATASET ===")

fft_path = DATA_DIR / "iq_stream_10M_complex64.npy"
fft_data = np.load(fft_path, allow_pickle=False)

print("Shape:", fft_data.shape)
print("Dtype:", fft_data.dtype)
print("Jumlah sampel:", fft_data.size)
print("Contoh data:", fft_data[:5])

print("\n=== CORRELATION DATASET ===")

correlation_path = DATA_DIR / "frames_sintetis_N2x128.npz"

with np.load(correlation_path, allow_pickle=False) as dataset:
    print("Isi file NPZ:")

    for key in dataset.files:
        array = dataset[key]

        print(f"\nNama array: {key}")
        print("Shape:", array.shape)
        print("Dtype:", array.dtype)
        print("Contoh data:", array.reshape(-1)[:5])

print("\n=== PEMERIKSAAN SELESAI ===")
