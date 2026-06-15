# ══════════════════════════════════════════════════════════════════════════════
# Arabic Sign Language Recognition — YOLOv8
# Stage 6: Analysis + Live Demo (webcam inference)
# ══════════════════════════════════════════════════════════════════════════════

import os
import cv2
import glob
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from ultralytics import YOLO

BASE_DIR = r'C:\Users\user\Desktop\cvdatalanguage\dat'
WEIGHTS  = os.path.join(BASE_DIR, 'runs', 'arsl_yolov8n', 'weights', 'best.pt')
VAL_IMG  = os.path.join(BASE_DIR, 'valid', 'images')
VAL_LBL  = os.path.join(BASE_DIR, 'valid', 'labels')

CLASS_NAMES = [
    'ALIF','BAA','TA','THA','JEEM','HAA','KHAA','DELL','DHELL','RAA',
    'ZAY','SEEN','SHEEN','SAD','DAD','TAA','DHAA','AYN','GHAYN','FAA',
    'QAAF','KAAF','LAAM','MEEM','NOON','HA','WAW','YA'
]

# ══════════════════════════════════════════════════════════════════════════════
# PART A — FAILURE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def run_analysis():
    model = YOLO(WEIGHTS)
    print('='*60)
    print('STAGE 6 — FAILURE ANALYSIS')
    print('='*60)

    # ── Find wrong predictions ────────────────────────────────────────────────
    failures = []
    all_imgs = (glob.glob(os.path.join(VAL_IMG, '*.jpg')) +
                glob.glob(os.path.join(VAL_IMG, '*.JPG')) +
                glob.glob(os.path.join(VAL_IMG, '*.png')))

    random.seed(42)
    sample = random.sample(all_imgs, min(200, len(all_imgs)))

    for img_path in sample:
        stem    = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(VAL_LBL, stem + '.txt')
        if not os.path.exists(lbl_path):
            continue

        with open(lbl_path) as f:
            lines = f.readlines()
        if not lines:
            continue

        gt_cls = int(lines[0].split()[0])
        result = model.predict(img_path, imgsz=640, conf=0.25, verbose=False)[0]

        if len(result.boxes) == 0:
            failures.append((img_path, CLASS_NAMES[gt_cls], 'NO DETECTION', 0.0))
        else:
            pred_cls  = int(result.boxes[0].cls[0])
            pred_conf = float(result.boxes[0].conf[0])
            if pred_cls != gt_cls:
                failures.append((img_path, CLASS_NAMES[gt_cls],
                                 CLASS_NAMES[pred_cls], pred_conf))

    print(f'Checked  : {len(sample)} images')
    print(f'Failures : {len(failures)}  ({len(failures)/len(sample)*100:.1f}%)')

    # ── Plot failure examples ─────────────────────────────────────────────────
    if failures:
        n = min(8, len(failures))
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle('Stage 6 — Failure cases (GT → Predicted)', fontsize=13)
        axes = axes.flatten()

        for ax, (img_path, gt, pred, conf) in zip(axes, failures[:n]):
            img = Image.open(img_path).convert('RGB')
            ax.imshow(img)
            ax.set_title(f'GT: {gt}\nPred: {pred} ({conf:.2f})',
                         fontsize=9, color='red')
            ax.axis('off')

        for ax in axes[n:]:
            ax.axis('off')

        plt.tight_layout()
        out = os.path.join(BASE_DIR, 'stage6_failures.png')
        plt.savefig(out, dpi=150)
        plt.show()
        print(f'Saved → {out}')
    else:
        print('No failures found in sample — model is very accurate!')

    # ── Limitations summary ───────────────────────────────────────────────────
    print('''
╔══════════════════════════════════════════════════════════════╗
║              Stage 6 — Analysis Summary                      ║
╠══════════════════════════════════════════════════════════════╣
║ STRENGTHS                                                    ║
║  • mAP@0.5 = 0.98 — near-perfect on 27/28 classes          ║
║  • Real-time inference: 0.5ms per image (RTX 5080)          ║
║  • Works on diverse backgrounds (home, outdoor)              ║
║                                                              ║
║ FAILURES & LIMITATIONS                                       ║
║  • QAAF: AP = 0.60 — visually similar to KAAF               ║
║  • Static signs only — no dynamic/motion signs               ║
║  • Single-hand only — no two-hand signs                      ║
║  • Performance may drop under poor lighting                  ║
║  • Dataset bias: mostly indoor, similar skin tones           ║
║                                                              ║
║ WHAT WE WOULD IMPROVE                                        ║
║  • Add more QAAF samples with varied angles                  ║
║  • Use YOLOv8m (medium) for better accuracy                  ║
║  • Add MediaPipe hand keypoints as extra features            ║
║  • Collect data under different lighting conditions          ║
║  • Extend to word-level recognition (video sequences)        ║
╚══════════════════════════════════════════════════════════════╝
''')

# ══════════════════════════════════════════════════════════════════════════════
# PART B — LIVE DEMO (webcam)
# Press Q to quit
# ══════════════════════════════════════════════════════════════════════════════

def run_demo():
    model = YOLO(WEIGHTS)
    print('='*60)
    print('LIVE DEMO — webcam  (press Q to quit)')
    flip = input('هل الكاميرا معكوسة؟ اكتب y او n: ').strip().lower() == 'y'
    print('='*60)

    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    if not cap.isOpened():
        print('ERROR: Cannot open webcam')
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if flip:
            frame = cv2.flip(frame, 1)

        results = model.predict(frame, imgsz=640, conf=0.40, verbose=False)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            label  = f'{CLASS_NAMES[cls_id]}  {conf:.2f}'

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(frame, (x1, y1-30), (x1+len(label)*11, y1), (0, 0, 0), -1)
            cv2.putText(frame, label, (x1+4, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(frame, 'Arabic Sign Language — YOLOv8n   [Q] quit',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow('Arabic Sign Language Demo', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print('Demo ended.')

# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    run_analysis()

    ans = input('\nRun live webcam demo? (y/n): ').strip().lower()
    if ans == 'y':
        run_demo()
