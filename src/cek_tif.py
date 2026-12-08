import rasterio
import numpy as np

# Ganti path sesuai file Anda
FILE_PATH = "data/0_raw/sawit1.tif" 

with rasterio.open(FILE_PATH) as src:
    print(f"--- INFO FILE: {FILE_PATH} ---")
    print(f"Jumlah Bands (Layer): {src.count}")
    print(f"Tipe Data (Dtype): {src.dtypes}")
    print(f"Ukuran: {src.width} x {src.height}")
    
    # Cek nilai pixel (apakah 0-255 atau ribuan?)
    data = src.read(1) # Baca band pertama
    print(f"Nilai Pixel Min: {data.min()}")
    print(f"Nilai Pixel Max: {data.max()}")
    
    if src.count > 3:
        print("PERINGATAN: File memiliki lebih dari 3 layer (mungkin ada Alpha/NIR).")
    
    if 'uint16' in src.dtypes or data.max() > 255:
        print("MASALAH TERDETEKSI: File format 16-bit!")
        print("YOLO hanya bisa membaca 8-bit (0-255).")
        print("Solusi: Convert file TIF ini ke JPG/PNG biasa atau rescale ke 8-bit.")
    else:
        print("AMAN: Format file tampaknya standar 8-bit.")