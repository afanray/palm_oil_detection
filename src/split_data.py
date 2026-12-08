import os
import shutil
import random
from tqdm import tqdm

# KONFIGURASI PATH
SOURCE_IMAGES = "data/1_interim/images_all/"
SOURCE_LABELS = "data/1_interim/labels_all/" # Folder hasil export LabelImg/CVAT
DEST_BASE = "data/2_final/"

# RATIO
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
# Test sisanya (0.1)

VALID_IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

def setup_dirs():
    for split in ['train', 'valid', 'test']:
        for kind in ['images', 'labels']:
            os.makedirs(os.path.join(DEST_BASE, split, kind), exist_ok=True)

def move_files(pairs, split_name):
    print(f"Memindahkan {len(pairs)} data ke {split_name}...")
    for stem, (img_filename, lbl_filename) in tqdm(pairs):
        # Pindahkan Image (pertahankan ekstensi asli)
        src_img = os.path.join(SOURCE_IMAGES, img_filename)
        dst_img = os.path.join(DEST_BASE, split_name, "images", img_filename)
        
        # Pindahkan Label
        src_txt = os.path.join(SOURCE_LABELS, lbl_filename)
        dst_txt = os.path.join(DEST_BASE, split_name, "labels", lbl_filename)
        
        # Copy file (bukan cut, agar backup aman)
        if os.path.exists(src_img) and os.path.exists(src_txt):
            shutil.copy(src_img, dst_img)
            shutil.copy(src_txt, dst_txt)

if __name__ == "__main__":
    setup_dirs()
    
    # Ambilsemua file yang punya pasangan (gambar ada, label ada) dengan penanganan ekstensi case-insensitive (.JPG, .png, dll)
    image_dict = {
        os.path.splitext(f)[0]: f
        for f in os.listdir(SOURCE_IMAGES)
        if f.lower().endswith(VALID_IMAGE_EXTENSIONS)
    }
    label_dict = {
        os.path.splitext(f)[0]: f
        for f in os.listdir(SOURCE_LABELS)
        if f.lower().endswith('.txt')
    }
    
    common_stems = list(set(image_dict.keys()) & set(label_dict.keys()))
    random.shuffle(common_stems)
    
    data_pairs = [(stem, (image_dict[stem], label_dict[stem])) for stem in common_stems]
    
    total = len(data_pairs)
    print(f"Ditemukan {total} pasangan gambar & label yang cocok dari total {len(image_dict)} gambar.")
    
    train_count = int(total * TRAIN_RATIO)
    val_count = int(total * VAL_RATIO)
    
    train_pairs = data_pairs[:train_count]
    val_pairs = data_pairs[train_count:train_count+val_count]
    test_pairs = data_pairs[train_count+val_count:]
    
    move_files(train_pairs, 'train')
    move_files(val_pairs, 'valid')
    move_files(test_pairs, 'test')
    
    print("[OK] Dataset splitting selesai!")