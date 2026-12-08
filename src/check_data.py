import os
import glob

# Sesuaikan path ini dengan absolute path folder 2_final Anda
BASE_DIR = r"C:\Users\Hanan\Documents\DATA\projek26\palm-oil-detection\data\2_final\train"

def check_dataset():
    img_dir = os.path.join(BASE_DIR, "images")
    lbl_dir = os.path.join(BASE_DIR, "labels")
    
    # Cari gambar & label
    images = glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.png"))
    labels = glob.glob(os.path.join(lbl_dir, "*.txt"))
    
    print(f"--- DIAGNOSA DATASET ({BASE_DIR}) ---")
    print(f"Jumlah Gambar ditemukan: {len(images)}")
    print(f"Jumlah Label ditemukan : {len(labels)}")
    
    if len(images) == 0:
        print("ERROR FATAL: Folder images kosong! Cek script split_data.py atau folder source.")
        return

    # Cek pasangan
    img_names = {os.path.basename(x).split('.')[0] for x in images}
    lbl_names = {os.path.basename(x).split('.')[0] for x in labels}
    
    missing_labels = img_names - lbl_names
    
    if len(missing_labels) > 0:
        print(f"PERINGATAN: Ada {len(missing_labels)} gambar tanpa label .txt!")
        print(f"Contoh gambar tanpa label: {list(missing_labels)[:5]}")
    else:
        print("OK: Semua gambar memiliki pasangan label.")

    # Cek isi label
    if len(labels) > 0:
        with open(labels[0], 'r') as f:
            content = f.read()
            print(f"Contoh isi label pertama ({labels[0]}):")
            print(f"Content: '{content}'")
            if content.strip() == "":
                print("ERROR: File label kosong! LabelImg mungkin belum di-save dengan benar.")
            elif not content[0].isdigit():
                print("ERROR: Format label salah! Harus diawali angka class_id (misal: 0 ...)")

if __name__ == "__main__":
    check_dataset()