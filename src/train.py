from ultralytics import YOLO
import os

def train_model():
    # 1. Load Pretrained Model (Transfer Learning)
    # Gunakan 'yolov8m.pt' (medium) untuk balance speed/accuracy
    # model = YOLO('yolov8s.pt') 
    model = YOLO("runs/detect/palm_detect/yolov8s_exp4/weights/best.pt")

    # 2. Mulai Training
    # Perhatikan path config. Karena script di src/, kita naik satu folder (../)
    # atau gunakan path absolut.

  

    results = model.train(
    data='configs/data.yaml',
    model='yolov8s.pt',  # Pakai Small untuk hasil lebih baik dari Nano
    epochs=150,          # Naikkan epoch
    patience=70,         # Naikkan patience (jangan stop di 20)
    # batch=16,
    imgsz=640,
    dropout=0.1,         # Tambah dropout biar tidak cepat overfitting

    batch=-1,        # 🔥 auto
    amp=True,        # 🔥 hemat VRAM

    project      = "palm_detect",
    name         = "yolov8s_exp4_1",
    exist_ok      = False,
    save_period   = 10,

    workers=4,       # jangan terlalu besar
    
    # Augmentasi Agresif (Penting untuk data sedikit)
    degrees=180,        # Rotasi +/- 180 derajat (sangat penting untuk aerial view)
    flipud=0.5,         # Flip atas-bawah
    fliplr=0.5,         # Flip kiri-kanan
    mosaic=1.0,         # Mosaic augmentation (penting untuk objek kecil)
    mixup=0.1,          # Mencampur 2 gambar
    copy_paste=0.3,

    # Mencegah Overfitting
    weight_decay=0.0005
    )

    # 3. Validasi
    metrics = model.val()
    print(f"mAP50: {metrics.box.map50}")

    # 4. Export ke ONNX (Opsional, untuk deployment ringan)
    # model.export(format='onnx')

if __name__ == '__main__':
    # Fix untuk Windows multiprocessing issue
    import multiprocessing
    multiprocessing.freeze_support()
    
    train_model()


# from ultralytics import YOLO
# import multiprocessing

# def train_model():

#     # 🔥 Load YOLO26 (bukan v8 lagi)
#     model = YOLO("yolo26n.pt")  # bisa upgrade ke yolo26s.pt / m.pt

#     # 🚀 Training
#     results = model.train(
#         data="configs/data.yaml",

#         # Training setup
#         epochs=200,
#         patience=80,
#         batch=16,
#         imgsz=640,   # 🔥 penting untuk small object

#         device=0,     # gunakan GPU kalau ada

#         # 🔥 Augmentasi aerial (tetap relevan di YOLO26)
#         degrees=180,
#         translate=0.2,
#         scale=0.5,
#         shear=10,

#         flipud=0.5,
#         fliplr=0.5,

#         mosaic=1.0,
#         mixup=0.2,
#         copy_paste=0.3,

#         # Regularisasi
#         dropout=0.1,
#         weight_decay=0.0007,
#     )

#     # 📊 Validasi
#     metrics = model.val()
#     print(f"mAP50: {metrics.box.map50}")

#     # 🧠 Inference test
#     # results = model("test.jpg")
#     # results[0].show()

#     # 📦 Export
#     model.export(format="onnx")


# if __name__ == "__main__":
#     multiprocessing.freeze_support()
#     train_model()

# from ultralytics import YOLO
# import os
# import torch
# import multiprocessing
# from pathlib import Path
# import yaml

# CONFIG = {
#     "model"         : "yolov8s.pt",
#     "data"          : "configs/data.yaml",
#     "epochs"        : 100,
#     "patience"      : 50,           # ✅ Naikkan — beri ruang lebih
#     "imgsz"         : 640,
#     "batch"         : 1,
#     "workers"       : 4,

#     # ✅ FIX: Hilangkan subfolder "runs/train" karena YOLO sudah otomatis
#     # tambah "detect/" di depan. Cukup pakai nama project saja.
#     "project"       : "palm_detect",
#     "name"          : "yolov8s_exp3",
#     "exist_ok"      : False,
#     "save_period"   : 10,
# }

# OPTIMIZER_CONFIG = {
#     "optimizer"     : "AdamW",
    
#     # ✅ KUNCI UTAMA: Naikkan LR — 0.001 terlalu kecil untuk yolov8m
#     # "lr0"           : 0.005,        # Naik dari 0.001 → 0.005
#     # "lrf"           : 0.05,         # Final LR = 0.005 * 0.05 = 0.00025
    
#     # "momentum"      : 0.937,
#     "weight_decay"  : 0.0005,

#     # # ✅ Turunkan warmup — konvergensi awal tidak perlu terlalu lambat
#     # "warmup_epochs" : 3.0,
#     # "warmup_momentum": 0.8,
#     # "warmup_bias_lr": 0.1,

#     "dropout"       : 0.0,          # ✅ Matikan dropout dulu — model belum overfit
#     # "label_smoothing": 0.05,        # ✅ Turunkan dari 0.1 → lebih konservatif
# }

# AUGMENTATION_CONFIG = {
#     "degrees"       : 180,          # Aerial view — tetap agresif
#     # "translate"     : 0.1,
#     # "scale"         : 0.5,
#     # "shear"         : 2.0,
#     # "perspective"   : 0.0001,

#     "flipud"        : 0.5,
#     "fliplr"        : 0.5,

#     # "hsv_h"         : 0.015,
#     # "hsv_s"         : 0.7,
#     # "hsv_v"         : 0.4,

#     "mosaic"        : 1.0,
#     "mixup"         : 0.1,
#     "copy_paste"    : 0.3,
#     # "copy_paste_mode": "flip",

#     # ✅ Turunkan close_mosaic — jangan matikan terlalu awal
#     # "close_mosaic"  : 10,
# }

# LOSS_CONFIG = {
#     # "box"           : 8.0,
#     # "cls"           : 0.5,
#     # "dfl"           : 1.5,
# }


# def check_environment():
#     print("=" * 50)
#     print(f"PyTorch  : {torch.__version__}")
#     print(f"CUDA     : {torch.cuda.is_available()}")
#     if torch.cuda.is_available():
#         print(f"GPU      : {torch.cuda.get_device_name(0)}")
#         vram = torch.cuda.get_device_properties(0).total_memory / 1e9
#         print(f"VRAM     : {vram:.1f} GB")
#         if vram < 8:
#             print("⚠️  VRAM < 8GB — cache='ram' dimatikan otomatis")
#     print("=" * 50)


# def validate_data_config(data_path: str):
#     path = Path(data_path)
#     if not path.exists():
#         raise FileNotFoundError(f"data.yaml tidak ditemukan: {data_path}")
#     with open(path) as f:
#         cfg = yaml.safe_load(f)
#     for key in ["train", "val", "nc", "names"]:
#         if key not in cfg:
#             raise ValueError(f"Key '{key}' tidak ada di data.yaml")
#     print(f"✅ Data config: {cfg['nc']} class — {cfg['names']}")
#     return cfg


# def get_best_model_path() -> Path:
#     """Cari best.pt secara dinamis — handle path YOLO yang kadang nested"""
#     project = CONFIG["project"]
#     name    = CONFIG["name"]

#     # Kandidat path yang mungkin dibuat YOLO
#     candidates = [
#         Path(project) / name / "weights" / "best.pt",
#         Path(project) / "detect" / name / "weights" / "best.pt",
#         Path("runs") / "detect" / project / name / "weights" / "best.pt",
#     ]
#     for p in candidates:
#         if p.exists():
#             return p

#     # Fallback: glob search
#     for found in Path(".").rglob(f"{name}/weights/best.pt"):
#         return found

#     return None


# def train_model():
#     check_environment()
#     cfg = validate_data_config(CONFIG["data"])

#     # Gunakan cache hanya jika VRAM cukup
#     vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 \
#               if torch.cuda.is_available() else 0
#     cache = "ram" if vram_gb >= 8 else False   # RTX 4050 6GB → False

#     model = YOLO(CONFIG["model"])
#     print(f"✅ Model: {CONFIG['model']}")

#     train_args = {
#         **CONFIG,
#         **OPTIMIZER_CONFIG,
#         **AUGMENTATION_CONFIG,
#         **LOSS_CONFIG,
#         "amp"       : True,
#         "cache"     : cache,
#         "plots"     : True,
#         "verbose"   : True,
#     }

#     print("\n🚀 Memulai training...\n")
#     results = model.train(**train_args)

#     # ✅ Evaluasi dengan path finder yang robust
#     best_path = get_best_model_path()

#     if best_path:
#         print(f"\n📊 Evaluasi: {best_path}")
#         best_model = YOLO(str(best_path))
#         metrics = best_model.val(data=CONFIG["data"])

#         print("\n" + "=" * 50)
#         print("📈 HASIL EVALUASI MODEL TERBAIK")
#         print("=" * 50)
#         print(f"  Precision  : {metrics.box.mp:.4f}")
#         print(f"  Recall     : {metrics.box.mr:.4f}")
#         print(f"  mAP@50     : {metrics.box.map50:.4f}")
#         print(f"  mAP@50-95  : {metrics.box.map:.4f}")
#         print(f"  Best epoch : {results.best_epoch if hasattr(results, 'best_epoch') else 'N/A'}")
#         print("=" * 50)
#         print(f"\n✅ Best model tersimpan di: {best_path}")
#     else:
#         print("❌ best.pt tidak ditemukan. Cek folder output secara manual.")
#         print("   Kemungkinan path:", list(Path(".").rglob("*/weights/best.pt")))

#     return results


# if __name__ == "__main__":
#     multiprocessing.freeze_support()
#     train_model()