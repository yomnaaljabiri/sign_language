# ══════════════════════════════════════════════════════════════════════════════
# Arabic Sign Language Recognition — YOLOv8
# Stage 3: Model Definition  +  Stage 4: Training
# ══════════════════════════════════════════════════════════════════════════════

import os

BASE_DIR  = r'C:\Users\user\Desktop\cvdatalanguage\dat'
YAML_PATH = os.path.join(BASE_DIR, 'data.yaml')
RUNS_DIR  = os.path.join(BASE_DIR, 'runs')

if __name__ == '__main__':

    import matplotlib.pyplot as plt
    import pandas as pd
    from ultralytics import YOLO

    # ── STAGE 3 — MODEL ───────────────────────────────────────────────────────
    print('=' * 60)
    print('STAGE 3 — MODEL  (YOLOv8n pretrained on COCO)')
    print('=' * 60)
    # Architecture:
    #   Backbone : CSPDarknet  — multi-scale feature extraction
    #   Neck     : PANet       — feature pyramid fusion
    #   Head     : Decoupled   — separate bbox + class prediction
    # Why YOLOv8n?
    #   Transfer learning from COCO → fast convergence on 11k images
    #   Real-time inference for the demo (nano = lightest variant)

    model = YOLO('yolov8n.pt')
    print(model.info())

    # ── STAGE 4 — TRAINING ────────────────────────────────────────────────────
    print('\n' + '=' * 60)
    print('STAGE 4 — TRAINING')
    print('Optimizer : AdamW  |  LR: 0.01 → 0.0001 cosine  |  Epochs: 50')
    print('=' * 60)

    results = model.train(
        data         = YAML_PATH,
        epochs       = 50,
        imgsz        = 640,
        batch        = 16,
        optimizer    = 'AdamW',
        lr0          = 0.01,
        lrf          = 0.01,
        momentum     = 0.937,
        weight_decay = 0.0005,
        warmup_epochs= 3,
        patience     = 15,
        project      = RUNS_DIR,
        name         = 'arsl_yolov8n',
        exist_ok     = True,
        verbose      = True,
        workers      = 0,        # Windows fix — no multiprocessing workers
    )

    print('\nTraining complete ✓')
    print(f'Best weights: {results.save_dir}\\weights\\best.pt')

    # ── PLOT LOSS CURVES ──────────────────────────────────────────────────────
    results_csv = os.path.join(str(results.save_dir), 'results.csv')

    if os.path.exists(results_csv):
        df = pd.read_csv(results_csv)
        df.columns = df.columns.str.strip()

        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        fig.suptitle('Stage 4 — Training curves (YOLOv8n)', fontsize=13)

        axes[0].plot(df['epoch'], df['train/box_loss'], label='Train', color='#4C72B0')
        axes[0].plot(df['epoch'], df['val/box_loss'],   label='Val',   color='#DD8452')
        axes[0].set_title('Box Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].legend()

        axes[1].plot(df['epoch'], df['train/cls_loss'], label='Train', color='#4C72B0')
        axes[1].plot(df['epoch'], df['val/cls_loss'],   label='Val',   color='#DD8452')
        axes[1].set_title('Class Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].legend()

        axes[2].plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@50', color='#55A868')
        axes[2].set_title('mAP@0.5')
        axes[2].set_xlabel('Epoch')
        axes[2].legend()

        plt.tight_layout()
        out = os.path.join(BASE_DIR, 'stage4_loss_curves.png')
        plt.savefig(out, dpi=150)
        plt.show()
        print(f'Saved → {out}')
    else:
        print('results.csv not found — check runs folder')

    print('\nStage 3 + 4 complete ✓')
