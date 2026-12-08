import os
# pyrefly: ignore [missing-import]
from ultralytics import YOLO

# Path ke model terbaik hasil training
MODEL_PATH = "runs/detect/palm_detect/yolov8s_exp5/weights/best.pt"
# C:\Users\Hanan\Documents\DATA\projek26\palm-oil-detection\runs\detect\palm_detect\yolov8s_exp5
DATA_CONFIG = "configs/data.yaml"

def evaluate_model():
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model tidak ditemukan di {MODEL_PATH}")
        print("Silakan jalankan training terlebih dahulu (src/train.py) atau perbaiki path model.")
        return

    print("=" * 60)
    print("🚀 MEMULAI EVALUASI MODEL PALM OIL DETECTION")
    print("=" * 60)
    print(f"Model Path  : {MODEL_PATH}")
    print(f"Data Config : {DATA_CONFIG}")

    # Load model trained
    model = YOLO(MODEL_PATH)

    # 1. Evaluasi pada Validation Split
    print("\n📊 --- 1. Evaluasi pada Validation Set ---")
    val_metrics = model.val(data=DATA_CONFIG, split="val", imgsz=640)

    print("\n📈 HASIL METRIK VALIDASI:")
    print(f"  Precision (P)    : {val_metrics.box.mp:.4f} ({val_metrics.box.mp * 100:.2f}%)")
    print(f"  Recall (R)       : {val_metrics.box.mr:.4f} ({val_metrics.box.mr * 100:.2f}%)")
    print(f"  mAP@50           : {val_metrics.box.map50:.4f} ({val_metrics.box.map50 * 100:.2f}%)")
    print(f"  mAP@50-95        : {val_metrics.box.map:.4f} ({val_metrics.box.map * 100:.2f}%)")

    # 2. Evaluasi pada Test Split (Unseen Data)
    print("\n🧪 --- 2. Evaluasi pada Test Set (Unseen Data) ---")
    test_metrics = model.val(data=DATA_CONFIG, split="test", imgsz=640)

    print("\n📈 HASIL METRIK TEST SET:")
    print(f"  Precision (P)    : {test_metrics.box.mp:.4f} ({test_metrics.box.mp * 100:.2f}%)")
    print(f"  Recall (R)       : {test_metrics.box.mr:.4f} ({test_metrics.box.mr * 100:.2f}%)")
    print(f"  mAP@50           : {test_metrics.box.map50:.4f} ({test_metrics.box.map50 * 100:.2f}%)")
    print(f"  mAP@50-95        : {test_metrics.box.map:.4f} ({test_metrics.box.map * 100:.2f}%)")

    print("\n" + "=" * 60)
    print("✅ EVALUASI SELESAI")
    print("Plot visualisasi (Confusion Matrix, PR Curve, F1 Curve) tersimpan di folder run validasi YOLO.")
    print("=" * 60)

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    evaluate_model()
