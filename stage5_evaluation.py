# ══════════════════════════════════════════════════════════════════════════════
# Arabic Sign Language Recognition — YOLOv8
# Stage 5: Evaluation on unseen Val/Test set
# ══════════════════════════════════════════════════════════════════════════════

import os
import glob
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from ultralytics import YOLO

BASE_DIR    = r'C:\Users\user\Desktop\cvdatalanguage\dat'
YAML_PATH   = os.path.join(BASE_DIR, 'data.yaml')
WEIGHTS     = os.path.join(BASE_DIR, 'runs', 'arsl_yolov8n', 'weights', 'best.pt')
RUNS_DIR    = os.path.join(BASE_DIR, 'runs')

# يستخدم valid لأن data.yaml ما عنده test path
VAL_IMG = os.path.join(BASE_DIR, 'valid', 'images')

CLASS_NAMES = [
    'ALIF','BAA','TA','THA','JEEM','HAA','KHAA','DELL','DHELL','RAA',
    'ZAY','SEEN','SHEEN','SAD','DAD','TAA','DHAA','AYN','GHAYN','FAA',
    'QAAF','KAAF','LAAM','MEEM','NOON','HA','WAW','YA'
]

if __name__ == '__main__':

    model = YOLO(WEIGHTS)
    print(f'Loaded: {WEIGHTS}')

    # ── Evaluate on val set (unseen during our analysis) ─────────────────────
    print('\n' + '='*60)
    print('STAGE 5 — EVALUATION')
    print('='*60)

    metrics = model.val(
        data     = YAML_PATH,
        split    = 'val',
        imgsz    = 640,
        batch    = 16,
        project  = RUNS_DIR,
        name     = 'arsl_eval',
        exist_ok = True,
        workers  = 0,
    )

    mp      = metrics.box.mp
    mr      = metrics.box.mr
    map50   = metrics.box.map50
    map5095 = metrics.box.map
    f1      = 2 * mp * mr / (mp + mr + 1e-9)

    print(f'\n{"Metric":<20} {"Value":>8}')
    print('-' * 30)
    print(f'{"Precision":<20} {mp:>8.4f}')
    print(f'{"Recall":<20} {mr:>8.4f}')
    print(f'{"F1":<20} {f1:>8.4f}')
    print(f'{"mAP@0.5":<20} {map50:>8.4f}')
    print(f'{"mAP@0.5:0.95":<20} {map5095:>8.4f}')

    # ── Per-class AP bar chart ────────────────────────────────────────────────
    per_class_ap = metrics.box.ap50
    nc = len(per_class_ap)
    names = CLASS_NAMES[:nc]

    fig, ax = plt.subplots(figsize=(16, 5))
    colors = ['#DD8452' if v < 0.9 else '#4C72B0' for v in per_class_ap]
    ax.bar(names, per_class_ap, color=colors, edgecolor='none')
    ax.axhline(map50, color='red', linestyle='--', linewidth=1,
               label=f'mAP@0.5 = {map50:.3f}')
    ax.set_title('Per-class AP@0.5 — Validation set', fontsize=13)
    ax.set_xlabel('Class')
    ax.set_ylabel('AP@0.5')
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis='x', rotation=45)
    ax.legend()
    plt.tight_layout()
    out1 = os.path.join(BASE_DIR, 'stage5_per_class_ap.png')
    plt.savefig(out1, dpi=150)
    plt.show()
    print(f'Saved → {out1}')

    # ── Sample predictions ────────────────────────────────────────────────────
    random.seed(42)
    all_imgs = (glob.glob(os.path.join(VAL_IMG, '*.jpg')) +
                glob.glob(os.path.join(VAL_IMG, '*.JPG')) +
                glob.glob(os.path.join(VAL_IMG, '*.png')))
    samples = random.sample(all_imgs, min(8, len(all_imgs)))

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Stage 5 — Sample predictions on validation images', fontsize=13)
    axes = axes.flatten()

    for ax, img_path in zip(axes, samples):
        result = model.predict(img_path, imgsz=640, conf=0.25, verbose=False)[0]
        img = Image.open(img_path).convert('RGB')
        ax.imshow(img)
        ax.axis('off')
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                      linewidth=2, edgecolor='lime', facecolor='none')
            ax.add_patch(rect)
            ax.text(x1, y1-5, f'{CLASS_NAMES[cls_id]} {conf:.2f}',
                    color='lime', fontsize=8,
                    bbox=dict(facecolor='black', alpha=0.5, pad=1))

    plt.tight_layout()
    out2 = os.path.join(BASE_DIR, 'stage5_predictions.png')
    plt.savefig(out2, dpi=150)
    plt.show()
    print(f'Saved → {out2}')

    # ── Confusion matrix ──────────────────────────────────────────────────────
    import shutil
    cm_src = os.path.join(RUNS_DIR, 'arsl_eval', 'confusion_matrix_normalized.png')
    if os.path.exists(cm_src):
        cm_dst = os.path.join(BASE_DIR, 'stage5_confusion_matrix.png')
        shutil.copy(cm_src, cm_dst)
        img_cm = plt.imread(cm_dst)
        plt.figure(figsize=(12, 10))
        plt.imshow(img_cm)
        plt.axis('off')
        plt.title('Confusion Matrix (normalized)', fontsize=13)
        plt.tight_layout()
        plt.show()
        print(f'Saved → {cm_dst}')

    print('\nStage 5 complete ✓')
