import os
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "runs/detect/palm_detect/yolov8s_exp5/results.csv"
OUTPUT_DIR = "outputs"

def generate_training_plots():
    if not os.path.exists(CSV_PATH):
        print(f"ERROR: File {CSV_PATH} tidak ditemukan.")
        return

    # Load csv data
    df = pd.read_csv(CSV_PATH)
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()

    epochs = df['epoch']

    # Create 2x2 subplot layout with clean white theme
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    fig.suptitle('GRAFIK PELATIHAN MODEL YOLOv8 (yolov8s_exp5) - PALM OIL DETECTION', 
                 fontsize=16, fontweight='bold', color='#0f172a', y=0.98)

    # 1. Box Loss (Train vs Val)
    ax1 = axes[0, 0]
    ax1.set_facecolor('#ffffff')
    ax1.plot(epochs, df['train/box_loss'], label='Train Box Loss', color='#0284c7', linewidth=2)
    ax1.plot(epochs, df['val/box_loss'], label='Val Box Loss', color='#e11d48', linewidth=2, linestyle='--')
    ax1.set_title('1. Box Bounding Loss (Penurunan Error Lokasi)', fontsize=12, fontweight='bold', color='#1e293b')
    ax1.set_xlabel('Epoch', color='#334155')
    ax1.set_ylabel('Loss', color='#334155')
    ax1.legend(loc='upper right', facecolor='#f8fafc', edgecolor='#cbd5e1')
    ax1.grid(True, linestyle=':', alpha=0.6, color='#cbd5e1')

    # 2. Classification Loss (Train vs Val)
    ax2 = axes[0, 1]
    ax2.set_facecolor('#ffffff')
    ax2.plot(epochs, df['train/cls_loss'], label='Train Class Loss', color='#7c3aed', linewidth=2)
    ax2.plot(epochs, df['val/cls_loss'], label='Val Class Loss', color='#d97706', linewidth=2, linestyle='--')
    ax2.set_title('2. Classification Loss (Penurunan Error Kelas Sawit)', fontsize=12, fontweight='bold', color='#1e293b')
    ax2.set_xlabel('Epoch', color='#334155')
    ax2.set_ylabel('Loss', color='#334155')
    ax2.legend(loc='upper right', facecolor='#f8fafc', edgecolor='#cbd5e1')
    ax2.grid(True, linestyle=':', alpha=0.6, color='#cbd5e1')

    # 3. Precision & Recall Curves
    ax3 = axes[1, 0]
    ax3.set_facecolor('#ffffff')
    ax3.plot(epochs, df['metrics/precision(B)'], label='Precision (Presisi)', color='#059669', linewidth=2)
    ax3.plot(epochs, df['metrics/recall(B)'], label='Recall (Sensitivitas)', color='#0284c7', linewidth=2)
    ax3.set_title('3. Precision & Recall Progression', fontsize=12, fontweight='bold', color='#1e293b')
    ax3.set_xlabel('Epoch', color='#334155')
    ax3.set_ylabel('Score (0.0 - 1.0)', color='#334155')
    ax3.set_ylim(0, 1.05)
    ax3.legend(loc='lower right', facecolor='#f8fafc', edgecolor='#cbd5e1')
    ax3.grid(True, linestyle=':', alpha=0.6, color='#cbd5e1')

    # 4. mAP@50 & mAP@50-95 Curves
    ax4 = axes[1, 1]
    ax4.set_facecolor('#ffffff')
    ax4.plot(epochs, df['metrics/mAP50(B)'], label='mAP@50 (Target Utama)', color='#db2777', linewidth=2.5)
    ax4.plot(epochs, df['metrics/mAP50-95(B)'], label='mAP@50-95', color='#ca8a04', linewidth=2, linestyle='-.')
    
    # Highlight max mAP50 point
    max_map_idx = df['metrics/mAP50(B)'].idxmax()
    max_map_epoch = df.loc[max_map_idx, 'epoch']
    max_map_val = df.loc[max_map_idx, 'metrics/mAP50(B)']
    ax4.scatter(max_map_epoch, max_map_val, color='#0284c7', s=100, zorder=5)
    ax4.annotate(f'Peak: {max_map_val*100:.1f}% (Ep {max_map_epoch})', 
                 xy=(max_map_epoch, max_map_val), xytext=(max_map_epoch-35, max_map_val-0.1),
                 arrowprops=dict(facecolor='#0284c7', shrink=0.05, width=1.5, headwidth=8),
                 fontsize=10, fontweight='bold', color='#0369a1')

    ax4.set_title('4. Mean Average Precision (mAP@50 & mAP@50-95)', fontsize=12, fontweight='bold', color='#1e293b')
    ax4.set_xlabel('Epoch', color='#334155')
    ax4.set_ylabel('mAP Score', color='#334155')
    ax4.set_ylim(0, 1.05)
    ax4.legend(loc='lower right', facecolor='#f8fafc', edgecolor='#cbd5e1')
    ax4.grid(True, linestyle=':', alpha=0.6, color='#cbd5e1')

    plt.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "training_curves_exp5.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='#ffffff')
    plt.close()

    print(f"SUCCESS: Grafik pelatihan berhasil dibuat di: {out_path}")
    return out_path

if __name__ == "__main__":
    generate_training_plots()
