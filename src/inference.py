# import os
# import json
# import rasterio
# from shapely.geometry import box, mapping
# from sahi import AutoDetectionModel
# from sahi.predict import get_sliced_prediction

# # --- KONFIGURASI ---
# # Pastikan path ini mengarah ke model terbaik hasil training terakhir Anda
# # Contoh: runs/detect/train10/weights/best.pt (Sesuaikan folder trainX-nya)
# MODEL_PATH = "runs/detect/palm_detect/yolov8s_exp4_1/weights/best.pt" 

# INPUT_TIFF = "data/0_raw/Tile01.tif" # Ganti dengan nama file peta yang mau dihitung
# OUTPUT_DIR = "outputs/"

# def pixel_to_geo(transform, bbox):
#     """
#     Mengubah bounding box pixel (xmin, ymin, xmax, ymax) 
#     menjadi koordinat geografis (Longitude, Latitude).
#     """
#     xmin, ymin, xmax, ymax = bbox
    
#     # Rasterio transform: (col, row) -> (x_geo, y_geo)
#     top_left = transform * (xmin, ymin)
#     bottom_right = transform * (xmax, ymax)
    
#     # Return (min_lon, min_lat, max_lon, max_lat)
#     return box(top_left[0], bottom_right[1], bottom_right[0], top_left[1])

# def run_inference():
#     # Cek apakah model ada
#     if not os.path.exists(MODEL_PATH):
#         print(f"ERROR: File model tidak ditemukan di: {MODEL_PATH}")
#         print("Pastikan Anda sudah mengganti MODEL_PATH ke folder runs/detect/train... yang benar.")
#         return

#     # Cek apakah gambar input ada
#     if not os.path.exists(INPUT_TIFF):
#         print(f"ERROR: File input tidak ditemukan di: {INPUT_TIFF}")
#         return

#     # 1. Load Model dengan SAHI (FIXED: Pakai .from_pretrained)
#     print(f"Loading model dari {MODEL_PATH}...")
#     try:
#         detection_model = AutoDetectionModel.from_pretrained(
#             model_type='yolov8',
#             model_path=MODEL_PATH,
#             confidence_threshold=0.2, # Ambang batas keyakinan (0.50 = 50%)
#             device="cuda:0" # Gunakan GPU
#         )
#     except Exception as e:
#         print(f"Gagal load model: {e}")
#         return

#     # 2. Load Citra Satelit (hanya untuk ambil info GeoTransform)
#     with rasterio.open(INPUT_TIFF) as src:
#         geo_transform = src.transform
#         crs = src.crs

#     # 3. Lakukan Prediksi (Slicing Otomatis)
#     print(f"Sedang memproses {INPUT_TIFF} ... (Ini mungkin memakan waktu)")
#     result = get_sliced_prediction(
#         INPUT_TIFF,
#         detection_model,
#         slice_height=640,
#         slice_width=640,
#         overlap_height_ratio=0.3,
#         overlap_width_ratio=0.3,
#         postprocess_type="NMS",
#         postprocess_match_metric="IOS",
#         postprocess_match_threshold=0.4
#     )

#     # 4. Konversi Hasil ke GeoJSON
#     features = []
#     object_prediction_list = result.object_prediction_list
    
#     count_sawit = len(object_prediction_list)
#     print(f"SUKSES! Terdeteksi {count_sawit} pohon sawit.")

#     for pred in object_prediction_list:
#         # Ambil Bbox dalam pixel
#         bbox = pred.bbox.to_xyxy() # [minx, miny, maxx, maxy]
#         score = pred.score.value
        
#         # Konversi ke Geografis
#         geo_shape = pixel_to_geo(geo_transform, bbox)
        
#         # Buat Feature GeoJSON
#         feature = {
#             "type": "Feature",
#             "properties": {
#                 "class": "oil_palm",
#                 "confidence": round(score, 3)
#             },
#             "geometry": mapping(geo_shape)
#         }
#         features.append(feature)

#     # 5. Simpan File GeoJSON
#     geojson_data = {
#         "type": "FeatureCollection",
#         "crs": { "type": "name", "properties": { "name": str(crs) } },
#         "features": features
#     }

#     os.makedirs(OUTPUT_DIR, exist_ok=True)
#     out_file = os.path.join(OUTPUT_DIR, "yolov8s_exp4_1_03_sawt3.geojson")
    
#     with open(out_file, 'w') as f:
#         json.dump(geojson_data, f)

#     # 6. Simpan Visualisasi Gambar (Optional)
#     # Hati-hati: Jika gambar input sangat besar (GB), export visuals bisa bikin memory error
#     # Sebaiknya dimatikan jika peta sangat besar, atau uncomment jika peta kecil
    
#     print("Menyimpan visualisasi gambar...")
#     result.export_visuals(export_dir=OUTPUT_DIR, file_name="visualisasi_deteksi")
    
#     print(f"Selesai! Hasil disimpan di {out_file}")

# if __name__ == "__main__":
#     # Fix multiprocessing di Windows
#     from multiprocessing import freeze_support
#     freeze_support()
    
#     run_inference()


# # import os
# # import json
# # import rasterio
# # from shapely.geometry import box, mapping
# # from sahi import AutoDetectionModel
# # from sahi.predict import get_sliced_prediction
# # from pathlib import Path
# # import torch
# # from datetime import datetime

# # # ============================================================
# # # KONFIGURASI — Sesuaikan bagian ini saja
# # # ============================================================
# # # Path model exp3 (hasil terbaik)
# # MODEL_PATH = "runs/detect/palm_detect/yolov8s_exp3/weights/best.pt"

# # INPUT_TIFF  = "data/0_raw/sawit1.tif"
# # OUTPUT_DIR  = "outputs/"

# # # ============================================================
# # # INFERENSI CONFIG — Disesuaikan dengan karakteristik exp2
# # # ============================================================
# # INFER_CONFIG = {
# #     # Confidence threshold:
# #     # Exp2 recall=0.938 artinya model sudah sensitif
# #     # Naikkan conf dari 0.06 → 0.25 untuk kurangi false positive
# #     # tanpa kehilangan banyak true positive
# #     "confidence_threshold" : 0.25,

# #     # Slice size = sama dengan tile training (640px)
# #     # WAJIB sama agar distribusi objek konsisten
# #     "slice_height"         : 640,
# #     "slice_width"          : 640,

# #     # Overlap ratio:
# #     # Naikkan dari 0.2 → 0.3 untuk aerial dense objects (pohon sawit rapat)
# #     # Mencegah pohon di tepi tile tidak terdeteksi
# #     "overlap_height_ratio" : 0.3,
# #     "overlap_width_ratio"  : 0.3,

# #     # NMS Config:
# #     # IOS lebih baik dari IoU untuk objek yang saling overlap (pohon rapat)
# #     "postprocess_type"            : "NMS",
# #     "postprocess_match_metric"    : "IOS",

# #     # Turunkan threshold dari 0.5 → 0.4
# #     # Pohon sawit aerial view sering overlap bbox-nya
# #     "postprocess_match_threshold" : 0.4,
# # }

# # # ============================================================
# # # HELPER FUNCTIONS
# # # ============================================================
# # def check_environment():
# #     """Cek GPU dan ketersediaan model sebelum inferensi"""
# #     print("=" * 55)
# #     print("  PALM OIL DETECTION — Inference")
# #     print("  Model: YOLOv8m Exp2 (mAP50: 0.837, Recall: 0.938)")
# #     print("=" * 55)
# #     print(f"PyTorch  : {torch.__version__}")
# #     print(f"CUDA     : {torch.cuda.is_available()}")
# #     if torch.cuda.is_available():
# #         print(f"GPU      : {torch.cuda.get_device_name(0)}")
# #         print(f"VRAM     : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# #     if not Path(MODEL_PATH).exists():
# #         raise FileNotFoundError(
# #             f"\n❌ Model tidak ditemukan: {MODEL_PATH}"
# #             f"\n   Pastikan path sudah benar."
# #         )
# #     print(f"Model    : ✅ {MODEL_PATH}")

# #     if not Path(INPUT_TIFF).exists():
# #         raise FileNotFoundError(
# #             f"\n❌ File TIFF tidak ditemukan: {INPUT_TIFF}"
# #         )
# #     print(f"Input    : ✅ {INPUT_TIFF}")
# #     print("=" * 55)


# # def get_raster_info(tiff_path: str) -> dict:
# #     """Ambil informasi raster sebelum inferensi"""
# #     with rasterio.open(tiff_path) as src:
# #         width_m  = src.width  * abs(src.transform.a)
# #         height_m = src.height * abs(src.transform.e)
        
# #         info = {
# #             "transform" : src.transform,
# #             "crs"       : src.crs,
# #             "width_px"  : src.width,
# #             "height_px" : src.height,
# #             "bands"     : src.count,
# #             "dtype"     : src.dtypes[0],
# #             "area_ha"   : (width_m * height_m) / 10000,
# #         }

# #     print(f"\n📍 Info Raster:")
# #     print(f"   Resolusi  : {info['width_px']} x {info['height_px']} px")
# #     print(f"   Bands     : {info['bands']}")
# #     print(f"   CRS       : {info['crs']}")
# #     print(f"   Luas area : {info['area_ha']:.2f} ha")

# #     # Estimasi jumlah slice
# #     n_slice_w = info['width_px']  // (INFER_CONFIG['slice_width']  * (1 - INFER_CONFIG['overlap_width_ratio']))
# #     n_slice_h = info['height_px'] // (INFER_CONFIG['slice_height'] * (1 - INFER_CONFIG['overlap_height_ratio']))
# #     print(f"   Est. slice: ~{int(n_slice_w * n_slice_h)} tiles\n")

# #     return info


# # def pixel_to_geo(transform, bbox):
# #     """Konversi bounding box pixel → koordinat geografis"""
# #     xmin, ymin, xmax, ymax = bbox
# #     top_left     = transform * (xmin, ymin)
# #     bottom_right = transform * (xmax, ymax)
# #     return box(top_left[0], bottom_right[1], bottom_right[0], top_left[1])


# # def build_geojson(predictions: list, geo_transform, crs) -> dict:
# #     """Bangun struktur GeoJSON dari hasil prediksi"""
# #     features = []

# #     for pred in predictions:
# #         bbox  = pred.bbox.to_xyxy()
# #         score = pred.score.value
# #         geo_shape = pixel_to_geo(geo_transform, bbox)

# #         features.append({
# #             "type"       : "Feature",
# #             "properties" : {
# #                 "class"      : "oil_palm",
# #                 "confidence" : round(score, 4),

# #                 # Tambahan properti — berguna untuk analisis di QGIS/ArcGIS
# #                 "conf_pct"   : f"{score * 100:.1f}%",
# #                 "bbox_px"    : [round(x, 2) for x in bbox],
# #             },
# #             "geometry" : mapping(geo_shape)
# #         })

# #     return {
# #         "type"     : "FeatureCollection",
# #         "crs"      : {"type": "name", "properties": {"name": str(crs)}},
# #         "features" : features,

# #         # Metadata run — berguna untuk tracking eksperimen
# #         "metadata" : {
# #             "model"                : MODEL_PATH,
# #             "confidence_threshold" : INFER_CONFIG["confidence_threshold"],
# #             "slice_size"           : f"{INFER_CONFIG['slice_height']}x{INFER_CONFIG['slice_width']}",
# #             "overlap"              : INFER_CONFIG["overlap_height_ratio"],
# #             "nms_threshold"        : INFER_CONFIG["postprocess_match_threshold"],
# #             "total_detections"     : len(features),
# #             "timestamp"            : datetime.now().isoformat(),
# #         }
# #     }


# # # ============================================================
# # # MAIN INFERENCE
# # # ============================================================
# # def run_inference():
# #     check_environment()
# #     raster_info = get_raster_info(INPUT_TIFF)

# #     # 1. Load Model
# #     print("🔄 Loading model...")
# #     device = "cuda:0" if torch.cuda.is_available() else "cpu"

# #     detection_model = AutoDetectionModel.from_pretrained(
# #         model_type          = 'yolov8',
# #         model_path          = MODEL_PATH,
# #         confidence_threshold= INFER_CONFIG["confidence_threshold"],
# #         device              = device,
# #     )
# #     print(f"✅ Model loaded di {device.upper()}\n")

# #     # 2. Sliced Prediction
# #     print(f"🚀 Memulai deteksi dengan SAHI slicing...")
# #     print(f"   Slice    : {INFER_CONFIG['slice_height']}x{INFER_CONFIG['slice_width']} px")
# #     print(f"   Overlap  : {INFER_CONFIG['overlap_height_ratio']*100:.0f}%")
# #     print(f"   Conf     : {INFER_CONFIG['confidence_threshold']}")
# #     print(f"   NMS IOS  : {INFER_CONFIG['postprocess_match_threshold']}\n")

# #     result = get_sliced_prediction(
# #         INPUT_TIFF,
# #         detection_model,
# #         slice_height                = INFER_CONFIG["slice_height"],
# #         slice_width                 = INFER_CONFIG["slice_width"],
# #         overlap_height_ratio        = INFER_CONFIG["overlap_height_ratio"],
# #         overlap_width_ratio         = INFER_CONFIG["overlap_width_ratio"],
# #         postprocess_type            = INFER_CONFIG["postprocess_type"],
# #         postprocess_match_metric    = INFER_CONFIG["postprocess_match_metric"],
# #         postprocess_match_threshold = INFER_CONFIG["postprocess_match_threshold"],
# #         verbose                     = 1,
# #     )

# #     # 3. Build & Save GeoJSON
# #     predictions  = result.object_prediction_list
# #     total        = len(predictions)
# #     avg_conf     = sum(p.score.value for p in predictions) / total if total > 0 else 0

# #     print(f"\n{'='*55}")
# #     print(f"  ✅ DETEKSI SELESAI")
# #     print(f"{'='*55}")
# #     print(f"  Total pohon terdeteksi : {total:,}")
# #     print(f"  Rata-rata confidence   : {avg_conf:.4f} ({avg_conf*100:.1f}%)")
# #     if raster_info["area_ha"] > 0:
# #         print(f"  Estimasi densitas      : {total / raster_info['area_ha']:.1f} pohon/ha")
# #     print(f"{'='*55}\n")

# #     geojson_data = build_geojson(predictions, raster_info["transform"], raster_info["crs"])

# #     # 4. Simpan Output
# #     os.makedirs(OUTPUT_DIR, exist_ok=True)
# #     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# #     # GeoJSON
# #     out_geojson = os.path.join(OUTPUT_DIR, f"deteksi_sawit_{timestamp}.geojson")
# #     with open(out_geojson, 'w') as f:
# #         json.dump(geojson_data, f, indent=2)
# #     print(f"💾 GeoJSON  : {out_geojson}")

# #     # Visualisasi — hanya jika gambar tidak terlalu besar (< 5000px)
# #     max_dim = max(raster_info["width_px"], raster_info["height_px"])
# #     if max_dim <= 5000:
# #         out_vis = os.path.join(OUTPUT_DIR, f"visualisasi_{timestamp}")
# #         result.export_visuals(export_dir=OUTPUT_DIR, file_name=f"visualisasi_{timestamp}")
# #         print(f"🖼️  Visualisasi: {out_vis}.png")
# #     else:
# #         print(f"⚠️  Visualisasi dilewati — gambar terlalu besar ({max_dim}px)")
# #         print(f"   Buka GeoJSON di QGIS untuk melihat hasil deteksi.")

# #     print(f"\n✅ Selesai! Semua output tersimpan di: {OUTPUT_DIR}")
# #     return geojson_data


# # if __name__ == "__main__":
# #     from multiprocessing import freeze_support
# #     freeze_support()
# #     run_inference()



# kode pembaharan dengan pendekatan windowing manual (bukan slicing otomatis SAHI) untuk mengatasi masalah memory error pada gambar besar (> 5000px). Pendekatan ini membaca citra dalam potongan-potongan kecil (window) dan melakukan inferensi pada setiap potongan, kemudian menggabungkan hasilnya menjadi satu GeoJSON.
# import os
# import json
# import rasterio
# import numpy as np
# from rasterio.windows import Window
# from shapely.geometry import box, mapping
# from sahi import AutoDetectionModel
# from sahi.predict import get_prediction
# from PIL import Image

# MODEL_PATH = "runs/detect/palm_detect/yolov8s_exp4_1/weights/best.pt"
# INPUT_TIFF = "data/0_raw/Tile01.tif"
# OUTPUT_DIR = "outputs"
# OUTPUT_GEOJSON = "deteksi_sawit_windowed.geojson"

# SLICE_SIZE = 640
# OVERLAP = 0.30
# STEP = int(SLICE_SIZE * (1 - OVERLAP))

# CONFIDENCE_THRESHOLD = 0.2


# def pixel_to_geo(transform, bbox):
#     xmin, ymin, xmax, ymax = bbox

#     top_left = transform * (xmin, ymin)
#     bottom_right = transform * (xmax, ymax)

#     return box(
#         top_left[0],
#         bottom_right[1],
#         bottom_right[0],
#         top_left[1],
#     )


# def normalize_to_uint8(arr):
#     """
#     arr shape: band, height, width
#     output: height, width, 3
#     """

#     # Ambil maksimal 3 band pertama
#     arr = arr[:3, :, :]

#     # band, h, w -> h, w, band
#     arr = np.transpose(arr, (1, 2, 0))

#     if arr.dtype != np.uint8:
#         arr = arr.astype(np.float32)

#         p2 = np.percentile(arr, 2)
#         p98 = np.percentile(arr, 98)

#         arr = np.clip((arr - p2) / (p98 - p2 + 1e-6), 0, 1)
#         arr = (arr * 255).astype(np.uint8)

#     # Jika hanya 1 band, jadikan RGB
#     if arr.shape[2] == 1:
#         arr = np.repeat(arr, 3, axis=2)

#     return arr


# def run_inference_windowed():
#     os.makedirs(OUTPUT_DIR, exist_ok=True)

#     if not os.path.exists(MODEL_PATH):
#         print(f"ERROR: Model tidak ditemukan: {MODEL_PATH}")
#         return

#     if not os.path.exists(INPUT_TIFF):
#         print(f"ERROR: File TIFF tidak ditemukan: {INPUT_TIFF}")
#         return

#     print("Loading model...")
#     detection_model = AutoDetectionModel.from_pretrained(
#         model_type="yolov8",
#         model_path=MODEL_PATH,
#         confidence_threshold=CONFIDENCE_THRESHOLD,
#         device="cuda:0",
#     )

#     features = []

#     with rasterio.open(INPUT_TIFF) as src:
#         print("Info raster:")
#         print(f"  Width  : {src.width}")
#         print(f"  Height : {src.height}")
#         print(f"  Bands  : {src.count}")
#         print(f"  CRS    : {src.crs}")
#         print(f"  DType  : {src.dtypes}")

#         crs = src.crs

#         total_windows = 0
#         processed_windows = 0

#         for y in range(0, src.height, STEP):
#             for x in range(0, src.width, STEP):
#                 total_windows += 1

#         print(f"Total estimasi window: {total_windows}")

#         for y in range(0, src.height, STEP):
#             for x in range(0, src.width, STEP):
#                 w = min(SLICE_SIZE, src.width - x)
#                 h = min(SLICE_SIZE, src.height - y)

#                 if w <= 0 or h <= 0:
#                     continue

#                 window = Window(x, y, w, h)

#                 try:
#                     arr = src.read(window=window)
#                 except Exception as e:
#                     print(f"Gagal baca window x={x}, y={y}: {e}")
#                     continue

#                 img_arr = normalize_to_uint8(arr)

#                 # Skip tile kosong / hitam
#                 if img_arr.max() == 0:
#                     continue

#                 image_pil = Image.fromarray(img_arr).convert("RGB")

#                 try:
#                     result = get_prediction(
#                         image_pil,
#                         detection_model,
#                     )
#                 except Exception as e:
#                     print(f"Gagal prediksi window x={x}, y={y}: {e}")
#                     continue

#                 window_transform = src.window_transform(window)

#                 for pred in result.object_prediction_list:
#                     bbox = pred.bbox.to_xyxy()
#                     score = pred.score.value

#                     geo_shape = pixel_to_geo(window_transform, bbox)

#                     feature = {
#                         "type": "Feature",
#                         "properties": {
#                             "class": "oil_palm",
#                             "confidence": round(score, 4),
#                             "tile_x": x,
#                             "tile_y": y,
#                         },
#                         "geometry": mapping(geo_shape),
#                     }

#                     features.append(feature)

#                 processed_windows += 1

#                 if processed_windows % 100 == 0:
#                     print(
#                         f"Processed {processed_windows}/{total_windows} windows | "
#                         f"Deteksi sementara: {len(features)}"
#                     )

#     geojson_data = {
#         "type": "FeatureCollection",
#         "crs": {
#             "type": "name",
#             "properties": {
#                 "name": str(crs),
#             },
#         },
#         "features": features,
#     }

#     out_path = os.path.join(OUTPUT_DIR, OUTPUT_GEOJSON)

#     with open(out_path, "w", encoding="utf-8") as f:
#         json.dump(geojson_data, f)

#     print("=" * 60)
#     print("SELESAI")
#     print(f"Total deteksi: {len(features)}")
#     print(f"Output: {out_path}")
#     print("=" * 60)


# if __name__ == "__main__":
#     from multiprocessing import freeze_support
#     freeze_support()

#     run_inference_windowed()


# kode di atas menggunakan pendekatan windowing manual untuk mengatasi masalah memory error pada gambar besar. Dengan membaca citra dalam potongan-potongan kecil (window) dan melakukan inferensi pada setiap potongan, kita dapat menghindari kelebihan beban memori yang sering terjadi saat memproses gambar besar secara keseluruhan. Hasil deteksi dari setiap window kemudian digabungkan menjadi satu GeoJSON yang berisi semua pohon sawit yang terdeteksi beserta koordinat geografisnya.

# kode dibawah diperbaharui dengan tambahan global NMS untuk menghapus bbox dobel antar tile, serta filter tambahan berbasis jarak pusat bbox untuk memastikan bahwa dua bbox yang sangat dekat dianggap sebagai objek yang sama. Pendekatan ini akan membantu mengurangi duplikasi deteksi yang sering terjadi pada objek yang berada di tepi tile dan meningkatkan kualitas hasil deteksi secara keseluruhan.

# import os
# import json
# import rasterio
# import numpy as np
# from rasterio.windows import Window
# from shapely.geometry import box, mapping
# from sahi import AutoDetectionModel
# from sahi.predict import get_prediction
# from PIL import Image

# MODEL_PATH = "runs/detect/palm_detect/yolov8s_exp4_1/weights/best.pt"
# INPUT_TIFF = "data/0_raw/Tile01.tif"
# OUTPUT_DIR = "outputs"
# OUTPUT_GEOJSON = "deteksi_sawit_windowed_nms.geojson"

# SLICE_SIZE = 640
# OVERLAP = 0.30
# STEP = int(SLICE_SIZE * (1 - OVERLAP))

# CONFIDENCE_THRESHOLD = 0.2

# # Untuk menghapus bbox dobel antar tile
# NMS_IOU_THRESHOLD = 0.35

# # Tambahan filter berbasis jarak pusat bbox
# # Jika dua bbox pusatnya sangat dekat, dianggap objek yang sama
# CENTER_DISTANCE_THRESHOLD = 20  # pixel, bisa disesuaikan 15-30


# def pixel_to_geo(transform, bbox):
#     xmin, ymin, xmax, ymax = bbox

#     top_left = transform * (xmin, ymin)
#     bottom_right = transform * (xmax, ymax)

#     return box(
#         top_left[0],
#         bottom_right[1],
#         bottom_right[0],
#         top_left[1],
#     )


# def normalize_to_uint8(arr):
#     """
#     arr shape: band, height, width
#     output: height, width, 3
#     """
#     arr = arr[:3, :, :]
#     arr = np.transpose(arr, (1, 2, 0))

#     if arr.dtype != np.uint8:
#         arr = arr.astype(np.float32)

#         p2 = np.percentile(arr, 2)
#         p98 = np.percentile(arr, 98)

#         arr = np.clip((arr - p2) / (p98 - p2 + 1e-6), 0, 1)
#         arr = (arr * 255).astype(np.uint8)

#     if arr.shape[2] == 1:
#         arr = np.repeat(arr, 3, axis=2)

#     return arr


# def calculate_iou(box1, box2):
#     """
#     box format: [xmin, ymin, xmax, ymax]
#     """
#     x1 = max(box1[0], box2[0])
#     y1 = max(box1[1], box2[1])
#     x2 = min(box1[2], box2[2])
#     y2 = min(box1[3], box2[3])

#     inter_w = max(0, x2 - x1)
#     inter_h = max(0, y2 - y1)
#     inter_area = inter_w * inter_h

#     area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
#     area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

#     union_area = area1 + area2 - inter_area

#     if union_area == 0:
#         return 0

#     return inter_area / union_area


# def center_distance(box1, box2):
#     cx1 = (box1[0] + box1[2]) / 2
#     cy1 = (box1[1] + box1[3]) / 2

#     cx2 = (box2[0] + box2[2]) / 2
#     cy2 = (box2[1] + box2[3]) / 2

#     return np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)


# def global_nms(detections):
#     """
#     Menghapus bbox dobel antar tile.

#     detections format:
#     [
#         {
#             "bbox": [xmin, ymin, xmax, ymax],
#             "score": 0.91,
#             "tile_x": x,
#             "tile_y": y
#         }
#     ]
#     """
#     if len(detections) == 0:
#         return []

#     detections = sorted(detections, key=lambda d: d["score"], reverse=True)

#     kept = []

#     while detections:
#         best = detections.pop(0)
#         kept.append(best)

#         remaining = []

#         for det in detections:
#             iou = calculate_iou(best["bbox"], det["bbox"])
#             dist = center_distance(best["bbox"], det["bbox"])

#             is_duplicate = (
#                 iou >= NMS_IOU_THRESHOLD
#                 or dist <= CENTER_DISTANCE_THRESHOLD
#             )

#             if not is_duplicate:
#                 remaining.append(det)

#         detections = remaining

#     return kept


# def run_inference_windowed():
#     os.makedirs(OUTPUT_DIR, exist_ok=True)

#     if not os.path.exists(MODEL_PATH):
#         print(f"ERROR: Model tidak ditemukan: {MODEL_PATH}")
#         return

#     if not os.path.exists(INPUT_TIFF):
#         print(f"ERROR: File TIFF tidak ditemukan: {INPUT_TIFF}")
#         return

#     print("Loading model...")
#     detection_model = AutoDetectionModel.from_pretrained(
#         model_type="yolov8",
#         model_path=MODEL_PATH,
#         confidence_threshold=CONFIDENCE_THRESHOLD,
#         device="cuda:0",
#     )

#     detections = []

#     with rasterio.open(INPUT_TIFF) as src:
#         print("Info raster:")
#         print(f"  Width  : {src.width}")
#         print(f"  Height : {src.height}")
#         print(f"  Bands  : {src.count}")
#         print(f"  CRS    : {src.crs}")
#         print(f"  DType  : {src.dtypes}")

#         crs = src.crs
#         transform = src.transform

#         total_windows = 0
#         processed_windows = 0

#         for y in range(0, src.height, STEP):
#             for x in range(0, src.width, STEP):
#                 total_windows += 1

#         print(f"Total estimasi window: {total_windows}")

#         for y in range(0, src.height, STEP):
#             for x in range(0, src.width, STEP):
#                 w = min(SLICE_SIZE, src.width - x)
#                 h = min(SLICE_SIZE, src.height - y)

#                 if w <= 0 or h <= 0:
#                     continue

#                 window = Window(x, y, w, h)

#                 try:
#                     arr = src.read(window=window)
#                 except Exception as e:
#                     print(f"Gagal baca window x={x}, y={y}: {e}")
#                     continue

#                 img_arr = normalize_to_uint8(arr)

#                 if img_arr.max() == 0:
#                     continue

#                 image_pil = Image.fromarray(img_arr).convert("RGB")

#                 try:
#                     result = get_prediction(
#                         image_pil,
#                         detection_model,
#                     )
#                 except Exception as e:
#                     print(f"Gagal prediksi window x={x}, y={y}: {e}")
#                     continue

#                 for pred in result.object_prediction_list:
#                     local_bbox = pred.bbox.to_xyxy()
#                     score = pred.score.value

#                     # Konversi bbox lokal tile menjadi bbox global raster
#                     global_bbox = [
#                         local_bbox[0] + x,
#                         local_bbox[1] + y,
#                         local_bbox[2] + x,
#                         local_bbox[3] + y,
#                     ]

#                     detections.append({
#                         "bbox": global_bbox,
#                         "score": score,
#                         "tile_x": x,
#                         "tile_y": y,
#                     })

#                 processed_windows += 1

#                 if processed_windows % 100 == 0:
#                     print(
#                         f"Processed {processed_windows}/{total_windows} windows | "
#                         f"Deteksi sementara sebelum NMS: {len(detections)}"
#                     )

#     print("=" * 60)
#     print("Melakukan Global NMS / deduplikasi antar tile...")
#     print(f"Jumlah deteksi sebelum NMS: {len(detections)}")

#     detections_nms = global_nms(detections)

#     print(f"Jumlah deteksi setelah NMS : {len(detections_nms)}")
#     print(f"Duplikat terhapus         : {len(detections) - len(detections_nms)}")
#     print("=" * 60)

#     features = []

#     for det in detections_nms:
#         bbox = det["bbox"]
#         score = det["score"]

#         geo_shape = pixel_to_geo(transform, bbox)

#         feature = {
#             "type": "Feature",
#             "properties": {
#                 "class": "oil_palm",
#                 "confidence": round(score, 4),
#                 "tile_x": det["tile_x"],
#                 "tile_y": det["tile_y"],
#                 "bbox_px": [round(v, 2) for v in bbox],
#             },
#             "geometry": mapping(geo_shape),
#         }

#         features.append(feature)

#     geojson_data = {
#         "type": "FeatureCollection",
#         "crs": {
#             "type": "name",
#             "properties": {
#                 "name": str(crs),
#             },
#         },
#         "features": features,
#     }

#     out_path = os.path.join(OUTPUT_DIR, OUTPUT_GEOJSON)

#     with open(out_path, "w", encoding="utf-8") as f:
#         json.dump(geojson_data, f)

#     print("=" * 60)
#     print("SELESAI")
#     print(f"Total deteksi final: {len(features)}")
#     print(f"Output: {out_path}")
#     print("=" * 60)


# if __name__ == "__main__":
#     from multiprocessing import freeze_support
#     freeze_support()

#     run_inference_windowed()


import os
import json
import rasterio
import numpy as np
from collections import defaultdict
from rasterio.windows import Window
from shapely.geometry import box, mapping
from sahi import AutoDetectionModel
from sahi.predict import get_prediction
from PIL import Image

MODEL_PATH = "runs/detect/palm_detect/yolov8s_exp4_1/weights/best.pt"
INPUT_TIFF = "data/0_raw/kebunsawit-cwe-subang.tif"
OUTPUT_DIR = "outputs"
OUTPUT_GEOJSON = "deteksi_sawit_windowed_nms_kebunsawit-cwe-subang.geojson"

SLICE_SIZE = 640
OVERLAP = 0.30
STEP = int(SLICE_SIZE * (1 - OVERLAP))

CONFIDENCE_THRESHOLD = 0.2

# Untuk menghapus bbox dobel antar tile
NMS_IOU_THRESHOLD = 0.30

# Jika dua bbox pusatnya sangat dekat, dianggap objek yang sama
CENTER_DISTANCE_THRESHOLD = 20  # pixel, bisa disesuaikan 12-30

# Grid untuk mempercepat global NMS
GRID_SIZE = 128  # pixel, bisa dinaikkan ke 256 jika masih lambat


def pixel_to_geo(transform, bbox):
    xmin, ymin, xmax, ymax = bbox

    top_left = transform * (xmin, ymin)
    bottom_right = transform * (xmax, ymax)

    return box(
        top_left[0],
        bottom_right[1],
        bottom_right[0],
        top_left[1],
    )


def normalize_to_uint8(arr):
    """
    arr shape: band, height, width
    output: height, width, 3
    """
    arr = arr[:3, :, :]
    arr = np.transpose(arr, (1, 2, 0))

    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)

        p2 = np.percentile(arr, 2)
        p98 = np.percentile(arr, 98)

        arr = np.clip((arr - p2) / (p98 - p2 + 1e-6), 0, 1)
        arr = (arr * 255).astype(np.uint8)

    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)

    return arr


def calculate_iou(box1, box2):
    """
    box format: [xmin, ymin, xmax, ymax]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union_area = area1 + area2 - inter_area

    if union_area == 0:
        return 0

    return inter_area / union_area


def center_distance(box1, box2):
    cx1 = (box1[0] + box1[2]) / 2
    cy1 = (box1[1] + box1[3]) / 2

    cx2 = (box2[0] + box2[2]) / 2
    cy2 = (box2[1] + box2[3]) / 2

    return np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)


def get_grid_cells(bbox, grid_size=GRID_SIZE):
    """
    Mengambil indeks grid yang ditempati bbox.
    Bbox yang jauh tidak perlu dibandingkan, sehingga NMS lebih cepat.
    """
    xmin, ymin, xmax, ymax = bbox

    gx_min = int(xmin // grid_size)
    gy_min = int(ymin // grid_size)
    gx_max = int(xmax // grid_size)
    gy_max = int(ymax // grid_size)

    cells = []

    for gx in range(gx_min, gx_max + 1):
        for gy in range(gy_min, gy_max + 1):
            cells.append((gx, gy))

    return cells


def global_nms_fast(detections):
    """
    Global NMS cepat untuk menghapus bbox dobel antar tile.

    detections format:
    [
        {
            "bbox": [xmin, ymin, xmax, ymax],
            "score": 0.91,
            "tile_x": x,
            "tile_y": y
        }
    ]
    """
    if len(detections) == 0:
        return []

    # Prioritaskan bbox dengan confidence tertinggi
    detections = sorted(detections, key=lambda d: d["score"], reverse=True)

    kept = []
    spatial_index = defaultdict(list)

    total = len(detections)

    for idx, det in enumerate(detections):
        bbox = det["bbox"]

        candidate_kept_indices = set()

        # Ambil kandidat pembanding hanya dari grid yang berdekatan
        for cell in get_grid_cells(bbox):
            candidate_kept_indices.update(spatial_index[cell])

        is_duplicate = False

        for kept_idx in candidate_kept_indices:
            kept_det = kept[kept_idx]
            kept_bbox = kept_det["bbox"]

            iou = calculate_iou(bbox, kept_bbox)
            dist = center_distance(bbox, kept_bbox)

            if iou >= NMS_IOU_THRESHOLD or dist <= CENTER_DISTANCE_THRESHOLD:
                is_duplicate = True
                break

        if not is_duplicate:
            new_kept_idx = len(kept)
            kept.append(det)

            for cell in get_grid_cells(bbox):
                spatial_index[cell].append(new_kept_idx)

        if idx > 0 and idx % 5000 == 0:
            print(
                f"NMS progress: {idx}/{total} | "
                f"kept: {len(kept)}"
            )

    return kept


def run_inference_windowed():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model tidak ditemukan: {MODEL_PATH}")
        return

    if not os.path.exists(INPUT_TIFF):
        print(f"ERROR: File TIFF tidak ditemukan: {INPUT_TIFF}")
        return

    print("Loading model...")
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="yolov8",
        model_path=MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device="cuda:0",
    )

    detections = []

    with rasterio.open(INPUT_TIFF) as src:
        print("Info raster:")
        print(f"  Width  : {src.width}")
        print(f"  Height : {src.height}")
        print(f"  Bands  : {src.count}")
        print(f"  CRS    : {src.crs}")
        print(f"  DType  : {src.dtypes}")

        crs = src.crs
        transform = src.transform

        total_windows = 0
        processed_windows = 0

        for y in range(0, src.height, STEP):
            for x in range(0, src.width, STEP):
                total_windows += 1

        print(f"Total estimasi window: {total_windows}")

        for y in range(0, src.height, STEP):
            for x in range(0, src.width, STEP):
                w = min(SLICE_SIZE, src.width - x)
                h = min(SLICE_SIZE, src.height - y)

                if w <= 0 or h <= 0:
                    continue

                window = Window(x, y, w, h)

                try:
                    arr = src.read(window=window)
                except Exception as e:
                    print(f"Gagal baca window x={x}, y={y}: {e}")
                    continue

                img_arr = normalize_to_uint8(arr)

                if img_arr.max() == 0:
                    continue

                image_pil = Image.fromarray(img_arr).convert("RGB")

                try:
                    result = get_prediction(
                        image_pil,
                        detection_model,
                    )
                except Exception as e:
                    print(f"Gagal prediksi window x={x}, y={y}: {e}")
                    continue

                for pred in result.object_prediction_list:
                    local_bbox = pred.bbox.to_xyxy()
                    score = pred.score.value

                    # Konversi bbox lokal tile menjadi bbox global raster
                    global_bbox = [
                        local_bbox[0] + x,
                        local_bbox[1] + y,
                        local_bbox[2] + x,
                        local_bbox[3] + y,
                    ]

                    detections.append({
                        "bbox": global_bbox,
                        "score": score,
                        "tile_x": x,
                        "tile_y": y,
                    })

                processed_windows += 1

                if processed_windows % 100 == 0:
                    print(
                        f"Processed {processed_windows}/{total_windows} windows | "
                        f"Deteksi sementara sebelum NMS: {len(detections)}"
                    )

    print("=" * 60)
    print("Melakukan Global NMS cepat / deduplikasi antar tile...")
    print(f"Jumlah deteksi sebelum NMS: {len(detections)}")

    detections_nms = global_nms_fast(detections)

    print(f"Jumlah deteksi setelah NMS : {len(detections_nms)}")
    print(f"Duplikat terhapus         : {len(detections) - len(detections_nms)}")
    print("=" * 60)

    features = []

    for det in detections_nms:
        bbox = det["bbox"]
        score = det["score"]

        geo_shape = pixel_to_geo(transform, bbox)

        feature = {
            "type": "Feature",
            "properties": {
                "class": "oil_palm",
                "confidence": round(score, 4),
                "tile_x": det["tile_x"],
                "tile_y": det["tile_y"],
                "bbox_px": [round(v, 2) for v in bbox],
            },
            "geometry": mapping(geo_shape),
        }

        features.append(feature)

    geojson_data = {
        "type": "FeatureCollection",
        "crs": {
            "type": "name",
            "properties": {
                "name": str(crs),
            },
        },
        "features": features,
    }

    out_path = os.path.join(OUTPUT_DIR, OUTPUT_GEOJSON)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(geojson_data, f)

    print("=" * 60)
    print("SELESAI")
    print(f"Total deteksi final: {len(features)}")
    print(f"Output: {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()

    run_inference_windowed()


# kode di atas menggunakan pendekatan windowing manual untuk mengatasi masalah memory error pada gambar besar, dengan tambahan global NMS cepat berbasis grid untuk menghapus bbox dobel antar tile. Pendekatan ini memungkinkan kita memproses gambar besar dengan lebih efisien dan menghasilkan deteksi yang lebih bersih tanpa duplikasi.
