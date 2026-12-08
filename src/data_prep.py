import os
import rasterio
from rasterio.windows import Window
import cv2
import numpy as np
from tqdm import tqdm

# KONFIGURASI
INPUT_PATH = "data/0_raw/"          # Folder citra satelit mentah (.tif)
OUTPUT_PATH = "data/1_interim/images_all/" # Folder output potongan gambar
TILE_SIZE = 640                     # Ukuran potongan (640x640)
OVERLAP = 0.2                       # Overlap 20% agar tidak ada pohon terpotong

def slice_image(image_path, out_dir):
    filename = os.path.splitext(os.path.basename(image_path))[0]
    
    with rasterio.open(image_path) as src:
        width = src.width
        height = src.height
        
        # Hitung step dengan overlap
        step = int(TILE_SIZE * (1 - OVERLAP))
        
        # Loop untuk memotong (Slicing)
        for i in range(0, width, step):
            for j in range(0, height, step):
                # Tentukan window
                w = min(TILE_SIZE, width - i)
                h = min(TILE_SIZE, height - j)
                
                # Baca window
                window = Window(i, j, w, h)
                transform = src.window_transform(window)
                img_array = src.read(window=window)
                
                # Convert Rasterio (C, H, W) ke OpenCV (H, W, C)
                img_array = np.moveaxis(img_array, 0, -1)
                
                # Convert ke RGB jika formatnya aneh (misal RGBA atau BGR)
                if img_array.shape[2] == 4:
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
                else:
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR) # OpenCV pakai BGR

                # Padding jika potongan di pinggir ukurannya < 640
                if w < TILE_SIZE or h < TILE_SIZE:
                    pad_img = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
                    pad_img[:h, :w, :] = img_array
                    img_array = pad_img

                # Simpan gambar
                save_name = f"{filename}_{i}_{j}.jpg"
                cv2.imwrite(os.path.join(out_dir, save_name), img_array)

if __name__ == "__main__":
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    raw_images = [f for f in os.listdir(INPUT_PATH) if f.endswith(('.tif', '.tiff'))]
    
    print(f"Ditemukan {len(raw_images)} citra satelit mentah.")
    for img in tqdm(raw_images):
        full_path = os.path.join(INPUT_PATH, img)
        slice_image(full_path, OUTPUT_PATH)
    
    print("Slicing selesai! Silakan lakukan labeling pada folder data/1_interim/images_all/")