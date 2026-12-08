import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def create_pipeline_diagram():
    # Setup figure canvas
    fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
    fig.patch.set_facecolor('#0f172a') # Dark modern background (Slate 900)
    ax.set_facecolor('#0f172a')
    
    # Hide axes
    ax.axis('off')
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)

    # Title
    ax.text(8, 8.4, "ARSITEKTUR PIPELINE & MODUL KODE: PALM OIL DETECTION SYSTEM", 
            ha='center', va='center', fontsize=16, fontweight='bold', color='#f8fafc',
            family='sans-serif')
    ax.text(8, 8.05, "Sistem Deteksi Pohon Sawit Berbasis YOLOv8 & Computer Vision Geospasial", 
            ha='center', va='center', fontsize=11, color='#94a3b8', family='sans-serif')

    # Styles
    box_style = dict(boxstyle="round,pad=0.5", linewidth=1.5)

    # Subgraph Container Box Helper
    def draw_group(x, y, w, h, title, border_color='#334155'):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                                     linewidth=1.5, edgecolor=border_color,
                                     facecolor='#1e293b', zorder=1)
        ax.add_patch(rect)
        ax.text(x + 0.3, y + h - 0.3, title, fontsize=11, fontweight='bold', 
                color='#38bdf8', family='sans-serif', zorder=2)

    # Node Helper
    def draw_node(x, y, w, h, text, subtext="", bg='#0284c7', border='#38bdf8', text_color='#ffffff'):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                                     linewidth=1.5, edgecolor=border,
                                     facecolor=bg, zorder=3)
        ax.add_patch(rect)
        if subtext:
            ax.text(x + w/2, y + h/2 + 0.15, text, ha='center', va='center', 
                    fontsize=10, fontweight='bold', color=text_color, family='sans-serif', zorder=4)
            ax.text(x + w/2, y + h/2 - 0.18, subtext, ha='center', va='center', 
                    fontsize=8.5, color='#e2e8f0', family='sans-serif', zorder=4)
        else:
            ax.text(x + w/2, y + h/2, text, ha='center', va='center', 
                    fontsize=9.5, fontweight='bold', color=text_color, family='sans-serif', zorder=4)

    # Arrow Helper
    def draw_arrow(x1, y1, x2, y2, color='#38bdf8'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=color, lw=2, mutation_scale=15),
                    zorder=5)

    # --- STAGE 1: Data Ingestion & Preprocessing ---
    draw_group(0.5, 4.3, 3.4, 3.3, "1. INGESTION & TILING", '#0284c7')
    draw_node(0.7, 6.4, 3.0, 0.7, "Citra Satelit Raw (.tif)", "Satelit / Drone GeoTIFF", bg='#1e293b', border='#64748b')
    draw_node(0.7, 5.3, 3.0, 0.7, "src/cek_tif.py", "Validasi 8-bit & Band Check", bg='#0369a1', border='#38bdf8')
    draw_node(0.7, 4.5, 3.0, 0.7, "src/data_prep.py", "Tiling 640x640 (Overlap 20%)", bg='#0369a1', border='#38bdf8')
    
    draw_arrow(2.2, 6.4, 2.2, 6.0)
    draw_arrow(2.2, 5.3, 2.2, 5.2)

    # --- STAGE 2: Dataset Engineering ---
    draw_group(4.3, 4.3, 3.4, 3.3, "2. DATASET ENGINEERING", '#3b82f6')
    draw_node(4.5, 6.4, 3.0, 0.7, "1_interim/ & LabelImg", "Image tiles + Bbox XML/TXT", bg='#1e293b', border='#64748b')
    draw_node(4.5, 5.3, 3.0, 0.7, "src/split_data.py", "Split 70% Train, 20% Val, 10% Test", bg='#1d4ed8', border='#60a5fa')
    draw_node(4.5, 4.5, 3.0, 0.7, "fix_labels.py & check_data.py", "Sanitasi Class ID=0 (oil_palm)", bg='#1d4ed8', border='#60a5fa')

    draw_arrow(3.7, 4.85, 4.5, 4.85) # Connection Stage 1 to 2
    draw_arrow(6.0, 6.4, 6.0, 6.0)
    draw_arrow(6.0, 5.3, 6.0, 5.2)

    # --- STAGE 3: Deep Learning & Evaluation ---
    draw_group(8.1, 4.3, 3.4, 3.3, "3. TRAINING & EVALUASI", '#8b5cf6')
    draw_node(8.3, 6.4, 3.0, 0.7, "src/train.py", "YOLOv8 Aerial Augmentation", bg='#6d28d9', border='#a78bfa')
    draw_node(8.3, 5.3, 3.0, 0.7, "best.pt Model Weights", "Bobot Terlatih Terbaik", bg='#4c1d95', border='#c084fc')
    draw_node(8.3, 4.5, 3.0, 0.7, "src/eval.py", "Metrik: mAP50, P, R pada Test Set", bg='#6d28d9', border='#a78bfa')

    draw_arrow(7.5, 4.85, 8.3, 4.85) # Connection Stage 2 to 3
    draw_arrow(9.8, 6.4, 9.8, 6.0)
    draw_arrow(9.8, 5.3, 9.8, 5.2)

    # --- STAGE 4: Spatial Inference & GIS Export ---
    draw_group(11.9, 4.3, 3.6, 3.3, "4. SPATIAL INFERENCE & GIS", '#10b981')
    draw_node(12.2, 6.4, 3.0, 0.7, "src/inference.py", "Memory-Safe Windowed Slicing", bg='#047857', border='#34d399')
    draw_node(12.2, 5.3, 3.0, 0.7, "Fast Spatial Grid NMS", "Deduplikasi IoU 0.30 + Dist 20px", bg='#047857', border='#34d399')
    draw_node(12.2, 4.5, 3.0, 0.7, "Affine GeoTransform", "Piksel -> Lat/Lon Coordinates", bg='#047857', border='#34d399')

    draw_arrow(11.3, 4.85, 12.2, 4.85) # Connection Stage 3 to 4
    draw_arrow(13.7, 6.4, 13.7, 6.0)
    draw_arrow(13.7, 5.3, 13.7, 5.2)

    # --- OUTPUT BOX ---
    draw_node(6.0, 1.0, 4.0, 1.2, "OUTPUT AKHIR: GeoJSON Vector File (.geojson)", 
              "Dapat langsung di-import ke QGIS / ArcGIS / Google Earth", 
              bg='#059669', border='#6ee7b7', text_color='#ffffff')

    draw_arrow(13.7, 4.5, 13.7, 1.6, color='#10b981')
    draw_arrow(13.7, 1.6, 10.0, 1.6, color='#10b981')

    # Legend / Key Footer
    ax.text(8, 0.4, "Dikembangkan untuk Pemetaan & Penghitungan Otomatis Pohon Kelapa Sawit Berbasis AI", 
            ha='center', va='center', fontsize=9.5, color='#64748b', style='italic', family='sans-serif')

    plt.tight_layout()
    
    # Save output to outputs directory & artifacts directory
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "pipeline_architecture.png")
    plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')
    plt.close()

    print(f"SUCCESS: Gambar diagram arsitektur berhasil dibuat di: {out_path}")
    return out_path

if __name__ == "__main__":
    create_pipeline_diagram()
