# ══════════════════════════════════════════════════════════════════════════════
# Arabic Sign Language Recognition — YOLOv8
# Stage 1: Data Source, Loading & Visualization
# ══════════════════════════════════════════════════════════════════════════════

import os, glob, yaml
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from collections import Counter

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = r'C:\Users\user\Desktop\cvdatalanguage\dat'
YAML_PATH = os.path.join(BASE_DIR, 'data.yaml')

TRAIN_IMG = os.path.join(BASE_DIR, 'train', 'images')
TRAIN_LBL = os.path.join(BASE_DIR, 'train', 'labels')
VALID_IMG = os.path.join(BASE_DIR, 'valid', 'images')
TEST_IMG  = os.path.join(BASE_DIR, 'test',  'images')

# ── Load class names from yaml ────────────────────────────────────────────────
with open(YAML_PATH, 'r') as f:
    cfg = yaml.safe_load(f)

CLASS_NAMES = cfg['names']
NC          = cfg['nc']
print(f'Classes ({NC}): {CLASS_NAMES}')

# ── Count images per split ────────────────────────────────────────────────────
def count_images(folder):
    exts = ('*.jpg', '*.JPG', '*.jpeg', '*.png', '*.PNG')
    return sum(len(glob.glob(os.path.join(folder, e))) for e in exts)

n_train = count_images(TRAIN_IMG)
n_valid = count_images(VALID_IMG)
n_test  = count_images(TEST_IMG)
n_total = n_train + n_valid + n_test

print(f'\nTrain  : {n_train:,}  ({n_train/n_total*100:.1f}%)')
print(f'Valid  : {n_valid:,}  ({n_valid/n_total*100:.1f}%)')
print(f'Test   : {n_test:,}   ({n_test/n_total*100:.1f}%)')
print(f'Total  : {n_total:,}')

# ── Count annotations per class ───────────────────────────────────────────────
counter = Counter()
for txt in glob.glob(os.path.join(TRAIN_LBL, '*.txt')):
    with open(txt) as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                counter[CLASS_NAMES[int(parts[0])]] += 1

labels = [c for c, _ in counter.most_common()]
values = [v for _, v in counter.most_common()]

# ── Plot 1: Class distribution ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 5))
ax.bar(labels, values, color=plt.cm.tab20.colors[:len(labels)], edgecolor='none')
ax.axhline(np.mean(values), color='red', linestyle='--', linewidth=1,
           label=f'Mean: {np.mean(values):.0f}')
ax.set_title('Annotation count per class — Train set', fontsize=13, pad=10)
ax.set_xlabel('Class')
ax.set_ylabel('Annotations')
ax.tick_params(axis='x', rotation=45)
ax.legend()
plt.tight_layout()
out1 = os.path.join(BASE_DIR, 'stage1_class_distribution.png')
plt.savefig(out1, dpi=150)
plt.show()
print(f'\nSaved → {out1}')

# ── Plot 2: Sample images with bounding boxes (first 12 classes) ──────────────
samples = {}
for txt in glob.glob(os.path.join(TRAIN_LBL, '*.txt')):
    with open(txt) as f:
        lines = f.readlines()
    if not lines:
        continue
    cls_id   = int(lines[0].split()[0])
    cls_name = CLASS_NAMES[cls_id]
    if cls_name not in samples:
        stem = os.path.splitext(os.path.basename(txt))[0]
        for ext in ['.jpg', '.JPG', '.jpeg', '.png', '.PNG']:
            img_path = os.path.join(TRAIN_IMG, stem + ext)
            if os.path.exists(img_path):
                samples[cls_name] = (img_path, txt)
                break
    if len(samples) >= 12:
        break

fig, axes = plt.subplots(3, 4, figsize=(14, 10))
fig.suptitle('Sample images with ground-truth bounding boxes', fontsize=13)
axes = axes.flatten()

for ax, (cls_name, (img_path, lbl_path)) in zip(axes, samples.items()):
    img  = Image.open(img_path).convert('RGB')
    W, H = img.size
    ax.imshow(img)
    ax.set_title(cls_name, fontsize=10)
    ax.axis('off')
    with open(lbl_path) as f:
        for line in f:
            p = list(map(float, line.split()))
            cx, cy, bw, bh = p[1]*W, p[2]*H, p[3]*W, p[4]*H
            x1, y1 = cx - bw/2, cy - bh/2
            rect = patches.Rectangle((x1, y1), bw, bh,
                                      linewidth=2, edgecolor='lime', facecolor='none')
            ax.add_patch(rect)

for ax in axes[len(samples):]:
    ax.axis('off')

plt.tight_layout()
out2 = os.path.join(BASE_DIR, 'stage1_sample_images.png')
plt.savefig(out2, dpi=150)
plt.show()
print(f'Saved → {out2}')

# ── Plot 3: Split pie chart ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 6))
ax.pie([n_train, n_valid, n_test],
       labels=[f'Train\n{n_train:,}', f'Valid\n{n_valid:,}', f'Test\n{n_test:,}'],
       colors=['#4C72B0', '#DD8452', '#55A868'],
       autopct='%1.1f%%', startangle=140,
       wedgeprops={'edgecolor': 'white', 'linewidth': 2})
ax.set_title('Dataset split', fontsize=13)
plt.tight_layout()
out3 = os.path.join(BASE_DIR, 'stage1_split_pie.png')
plt.savefig(out3, dpi=150)
plt.show()
print(f'Saved → {out3}')

print('\nStage 1 complete ✓')
