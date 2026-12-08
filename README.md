# Palm Oil Detection (`palm_oil_detection`)

Sistem deteksi dan penghitungan otomatis pohon kelapa sawit (*oil palm*) pada citra satelit/drone resolusi tinggi (**GeoTIFF**) menggunakan **YOLOv8**, **SAHI**, dan pemrosesan geospasial (**Rasterio** & **Shapely**). Hasil deteksi diekspor langsung menjadi file vektor **GeoJSON** berkoordinat geografis (CRS asli raster) sehingga siap dibuka dan dianalisis di **QGIS**, **ArcGIS**, atau **Google Earth**.

---

## Fitur Utama

- **Tiling Citra Besar**: Memotong citra orthophoto/satelit GeoTIFF menjadi potongan `640×640` px dengan overlap agar kanopi pohon di tepi tidak terpotong.
- **Pipeline Dataset Terstruktur**: Pemisahan otomatis *train / valid / test* (70% / 20% / 10%), penyeragaman ID kelas (`0 = oil_palm`), dan diagnosa integritas pasangan gambar–label.
- **Training Berbasis YOLOv8 dengan Augmentasi Aerial**: Mendukung rotasi penuh (`±180°`), flip vertikal & horizontal, *mosaic*, *mixup*, dan *copy-paste* untuk karakteristik foto udara.
- **Inferensi Memory-Safe untuk Citra Multi-Gigabyte**: Membaca raster menggunakan *windowed slicing* (`rasterio.windows.Window`) sehingga tidak menyebabkan *Out-of-Memory (OOM)* pada citra berukuran gigabyte.
- **Fast Spatial Grid Global NMS**: Deduplikasi bounding box ganda antar-tile menggunakan indeks grid spasial (`IoU` + jarak titik pusat) sebelum dikonversi ke koordinat geografis.
- **Ekspor Geospasial (GeoJSON)**: Transformasi affine piksel → koordinat peta (CRS raster) lengkap dengan atribut `class`, `confidence`, koordinat tile, dan bounding box piksel.

---

## Arsitektur & Alur Proses (End-to-End Pipeline)

```mermaid
flowchart TD
    A["Citra Satelit / Drone Raw (.tif)<br/>data/0_raw/"] --> B["1. Validasi Raster<br/>src/cek_tif.py<br/>(Cek band, dimensi, 8-bit)"]
    B --> C["2. Tiling Citra<br/>src/data_prep.py<br/>(640x640 px, overlap 20%)"]
    C --> D["3. Anotasi Manual<br/>LabelImg / CVAT<br/>data/1_interim/labels_all/"]
    D --> E["4. Split Dataset<br/>src/split_data.py<br/>(70% Train / 20% Val / 10% Test)"]
    E --> F["5. Sanitasi & Validasi Label<br/>src/fix_labels.py & src/check_data.py<br/>(Class ID = 0: oil_palm)"]
    F --> G["6. Training Model YOLOv8<br/>src/train.py + configs/data.yaml<br/>(Aerial Augmentation, AMP)"]
    G --> H["7. Evaluasi & Grafik<br/>src/eval.py & src/plot_results.py<br/>(Precision, Recall, mAP@50, mAP@50-95)"]
    G --> I["Bobot Terbaik<br/>runs/.../weights/best.pt"]
    A --> J["8. Inferensi Windowed + SAHI<br/>src/inference.py<br/>(640x640 px, overlap 30%)"]
    I --> J
    J --> K["9. Fast Spatial Grid Global NMS<br/>(IoU >= 0.30 atau jarak pusat <= 20 px)"]
    K --> L["10. Affine GeoTransform<br/>(Piksel -> Koordinat CRS Asli)"]
    L --> M["Output Vektor GeoJSON<br/>outputs/*.geojson<br/>(Siap QGIS / ArcGIS)"]
```

---

## Struktur Direktori

```text
palm-oil-detection/
├── configs/
│   ├── data.yaml                  # Konfigurasi path dataset & kelas (nc: 1, ['oil_palm'])
│   └── hyperparameters.yaml       # Konfigurasi hyperparameter tambahan (opsional)
├── notebooks/
│   └── palm_oil_detection_pipeline.ipynb  # Notebook end-to-end (prep, train, eval, inferensi)
├── src/
│   ├── cek_tif.py                 # Cek metadata GeoTIFF (band, dtype 8-bit/16-bit, resolusi)
│   ├── data_prep.py               # Slicing citra .tif menjadi tile 640x640 (overlap 20%)
│   ├── split_data.py              # Split pasangan gambar & label (70/20/10) ke data/2_final/
│   ├── fix_labels.py              # Penyeragaman class_id -> 0 & hapus labels.cache
│   ├── check_data.py              # Diagnosa kecocokan jumlah gambar & label YOLO
│   ├── check_gpu.py               # Verifikasi PyTorch & ketersediaan GPU CUDA
│   ├── train.py                   # Pelatihan model YOLOv8 (transfer learning + aerial aug)
│   ├── eval.py                    # Evaluasi model pada Validation Set & Test Set
│   ├── plot_results.py            # Membuat grafik kurva loss, Precision, Recall, & mAP
│   ├── generate_diagram.py        # Membuat diagram arsitektur pipeline (PNG)
│   └── inference.py               # Inferensi windowed + Global NMS + ekspor GeoJSON
├── gis.qgz                        # File proyek QGIS untuk inspeksi hasil deteksi
├── requirements.txt               # Daftar dependensi Python
├── .gitignore                     # Mengabaikan file besar (data, bobot model, runs, outputs)
├── LICENSE                        # Lisensi Apache 2.0
└── README.md
```

> **Catatan Folder yang Diabaikan Git (`.gitignore`)**: Folder `data/`, `models/`, `runs/`, dan `outputs/` tidak disimpan di repositori karena berisi citra GeoTIFF, checkpoint model `.pt`, dan file vektor GeoJSON/Shapefile berukuran besar.

---

## Instalasi & Persiapan Lingkungan

1. **Clone repositori**
   ```bash
   git clone https://github.com/afanray/palm_oil_detection.git
   cd palm_oil_detection
   ```

2. **Buat dan aktifkan virtual environment** (disarankan Python 3.10+)
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. **Install dependensi**
   ```bash
   pip install -r requirements.txt
   ```
   > Jika menggunakan GPU NVIDIA, pastikan PyTorch dengan dukungan CUDA telah terpasang sesuai versi driver CUDA Anda.

4. **Verifikasi GPU / CUDA**
   ```bash
   python src/check_gpu.py
   ```

---

## Panduan Alur Kerja Lengkap

### Tahap 1: Persiapan & Pemotongan Dataset (Ingestion & Tiling)

1. Simpan citra satelit/drone mentah (`.tif` / `.tiff`) ke folder `data/0_raw/`.
2. Periksa spesifikasi citra (jumlah band, dimensi, dan tipe data 8-bit/16-bit):
   ```bash
   python src/cek_tif.py
   ```
   *(Sesuaikan `FILE_PATH` di dalam `src/cek_tif.py` sesuai nama file citra Anda.)*
3. Potong citra mentah menjadi tile `640×640` px dengan overlap `20%` (step `512` px) beserta padding otomatis untuk tepi gambar:
   ```bash
   python src/data_prep.py
   ```
   Hasil potongan tersimpan di `data/1_interim/images_all/`.

---

### Tahap 2: Anotasi, Pembagian & Validasi Dataset

1. Lakukan pelabelan bounding box kelas `oil_palm` pada gambar di `data/1_interim/images_all/` menggunakan **LabelImg**, **CVAT**, atau **Roboflow**, lalu ekspor label format YOLO (`.txt`) ke `data/1_interim/labels_all/`.
2. Bagi pasangan gambar dan label secara acak ke `data/2_final/` dengan rasio **70% Train, 20% Valid, 10% Test**:
   ```bash
   python src/split_data.py
   ```
   Struktur hasil akhir:
   ```text
   data/2_final/
   ├── train/{images,labels}/
   ├── valid/{images,labels}/
   └── test/{images,labels}/
   ```
3. Seragamkan seluruh `class_id` menjadi `0` (`oil_palm`) dan bersihkan cache label YOLO lama:
   ```bash
   python src/fix_labels.py
   ```
4. Validasi kelengkapan pasangan gambar dan format isi file label:
   ```bash
   python src/check_data.py
   ```
5. Pastikan path di `configs/data.yaml` mengarah ke folder `data/2_final` di mesin Anda:
   ```yaml
   path: /path/to/palm-oil-detection/data/2_final
   train: train/images
   val: valid/images
   test: test/images

   nc: 1
   names: ['oil_palm']
   ```

---

### Tahap 3: Pelatihan Model (Training)

Jalankan script pelatihan:
```bash
python src/train.py
```

Konfigurasi utama yang digunakan pada `src/train.py`:
- **Arsitektur**: YOLOv8 (`yolov8s.pt` atau transfer learning dari checkpoint `best.pt` sebelumnya)
- **Ukuran input**: `imgsz=640`, `epochs=150`, `patience=70`, `batch=-1` (auto-batch), `amp=True` (Mixed Precision)
- **Regularisasi**: `dropout=0.1`, `weight_decay=0.0005`
- **Augmentasi khusus citra udara (*aerial view*)**:
  - `degrees=180` (rotasi penuh karena sudut pandang dari atas)
  - `flipud=0.5`, `fliplr=0.5`
  - `mosaic=1.0`, `mixup=0.1`, `copy_paste=0.3`
- **Output**: Bobot model terbaik tersimpan di `runs/detect/palm_detect/<nama_eksperimen>/weights/best.pt` beserta log `results.csv`.

---

### Tahap 4: Evaluasi & Visualisasi Pelatihan

1. **Evaluasi metrik** (*Precision*, *Recall*, *mAP@50*, *mAP@50-95*) pada *Validation Set* dan *Test Set* (*unseen data*):
   ```bash
   python src/eval.py
   ```
   *(Sesuaikan `MODEL_PATH` pada `src/eval.py` ke file `best.pt` hasil eksperimen Anda.)*

2. **Buat grafik pelatihan** (Box Loss, Class Loss, Precision & Recall, mAP@50 & mAP@50-95):
   ```bash
   python src/plot_results.py
   ```
   Grafik resolusi tinggi (300 DPI) akan disimpan di `outputs/training_curves_exp5.png`.

3. **Buat diagram arsitektur pipeline** (opsional):
   ```bash
   python src/generate_diagram.py
   ```

---

### Tahap 5: Inferensi Geospasial & Ekspor GIS

Untuk mendeteksi dan menghitung pohon kelapa sawit pada peta GeoTIFF penuh:

1. Sesuaikan parameter di bagian atas `src/inference.py`:
   - `MODEL_PATH`: path ke bobot terbaik (`best.pt`)
   - `INPUT_TIFF`: path ke citra GeoTIFF target di `data/0_raw/`
   - `OUTPUT_GEOJSON`: nama file keluaran di folder `outputs/`
   - Parameter deteksi & deduplikasi:
     - `SLICE_SIZE = 640`, `OVERLAP = 0.30` (step `448` px)
     - `CONFIDENCE_THRESHOLD = 0.2`
     - `NMS_IOU_THRESHOLD = 0.30`, `CENTER_DISTANCE_THRESHOLD = 20` px, `GRID_SIZE = 128` px
2. Jalankan inferensi:
   ```bash
   python src/inference.py
   ```

**Alur internal `src/inference.py`**:
1. Membuka GeoTIFF menggunakan `rasterio` tanpa memuat keseluruhan gambar ke RAM.
2. Melakukan *windowed slicing* (`640×640`, overlap `30%`), normalisasi otomatis ke `uint8` (*percentile stretching* 2%–98% jika raster > 8-bit), dan melewati tile kosong/hitam.
3. Menjalankan deteksi objek per window menggunakan SAHI (`AutoDetectionModel` YOLOv8) di GPU (`cuda:0`).
4. Memetakan koordinat bounding box lokal tile ke koordinat piksel global raster.
5. Menjalankan **Fast Spatial Grid Global NMS** (`global_nms_fast`) untuk menghapus deteksi duplikat di area tumpang tindih antar-tile.
6. Mengonversi bounding box piksel ke geometri poligon geografis melalui *Affine GeoTransform* (`src.transform`) sesuai CRS raster.
7. Menyimpan hasil akhir dalam format **GeoJSON** (`FeatureCollection`) ke folder `outputs/`, siap dibuka di QGIS (misalnya bersama `gis.qgz`).

---

### Alternatif: Notebook End-to-End

Seluruh tahapan mulai dari pra-proses data, pelatihan, evaluasi, hingga inferensi geospasial juga tersedia secara interaktif di:
- `notebooks/palm_oil_detection_pipeline.ipynb`

---

## Lisensi

Proyek ini dilisensikan di bawah **Apache License 2.0** — lihat file [LICENSE](LICENSE) untuk detail selengkapnya.
