import os
import glob
from tqdm import tqdm

# Path ke root dataset (Gunakan Absolute Path biar aman)
DATASET_ROOT = r"C:\Users\Hanan\Documents\DATA\projek26\palm-oil-detection\data\2_final"

def fix_class_id(folder_path):
    # Cari semua file .txt
    label_files = glob.glob(os.path.join(folder_path, "*.txt"))
    
    print(f"Memproses {len(label_files)} file di {folder_path}...")
    
    fixed_count = 0
    for file_path in label_files:
        with open(file_path, 'r') as f:
            lines = f.readlines()
            
        new_lines = []
        modified = False
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) > 0:
                class_id = parts[0]
                
                # UBAH DISINI: Paksa semua class_id jadi '0'
                # Karena kita cuma punya 1 kelas (sawit)
                if class_id != '0': 
                    parts[0] = '0'
                    modified = True
                
                new_lines.append(" ".join(parts) + "\n")
        
        # Tulis ulang file jika ada perubahan
        if modified:
            with open(file_path, 'w') as f:
                f.writelines(new_lines)
            fixed_count += 1

    print(f"Selesai! {fixed_count} file telah diperbaiki (ID diubah ke 0).")

def delete_cache():
    # Hapus file labels.cache agar YOLO membaca ulang data
    print("\nMenghapus file cache lama...")
    for split in ['train', 'valid', 'test']:
        cache_file = os.path.join(DATASET_ROOT, split, "labels.cache")
        if os.path.exists(cache_file):
            os.remove(cache_file)
            print(f"Dihapus: {cache_file}")

if __name__ == "__main__":
    # Lakukan untuk train, valid, dan test
    for split in ['train', 'valid', 'test']:
        folder = os.path.join(DATASET_ROOT, split, "labels")
        if os.path.exists(folder):
            fix_class_id(folder)
        else:
            print(f"Folder tidak ditemukan: {folder}")
            
    delete_cache()
    print("\nSIAP! Silakan jalankan training ulang.")