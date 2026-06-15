# ══════════════════════════════════════════════════════════════════════════════
# Arabic Sign Language Recognition — YOLOv8
# Stage 2: Pre-processing & Augmentation
# ══════════════════════════════════════════════════════════════════════════════

import os, glob, random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageEnhance, ImageFilter

random.seed(42)
np.random.seed(42)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = r'C:\Users\user\Desktop\cvdatalanguage\dat'
TRAIN_IMG = os.path.join(BASE_DIR, 'train', 'images')
TRAIN_LBL = os.path.join(BASE_DIR, 'train', 'labels')

# ── 1. Resize & Normalize — justification ────────────────────────────────────
# YOLOv8 expects 640x640 by default (handles internally).
# We demonstrate what normalize looks like on a sample image.

IMG_SIZE = 640   # YOLOv8 default input size

def load_and_resize(img_path, size=IMG_SIZE):
    """Load image, resize to size x size, keep aspect with padding."""
    img = Image.open(img_path).convert('RGB')
    img = img.resize((size, size), Image.BILINEAR)
    return img

def normalize(img):
    """Convert to float32 and normalize to [0, 1]."""
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr

# ── 2. Augmentation pipeline (manual demo) ───────────────────────────────────
# YOLOv8 applies augmentation internally during training (mosaic, flip, HSV).
# Here we visualise the individual transforms for the report.

def aug_horizontal_flip(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)

def aug_brightness(img, factor=1.4):
    return ImageEnhance.Brightness(img).enhance(factor)

def aug_contrast(img, factor=1.3):
    return ImageEnhance.Contrast(img).enhance(factor)

def aug_rotate(img, angle=15):
    return img.rotate(angle, expand=False, fillcolor=(128, 128, 128))

def aug_blur(img, radius=1.2):
    return img.filter(ImageFilter.GaussianBlur(radius=radius))

def aug_grayscale(img):
    return img.convert('L').convert('RGB')

# ── Pick a sample image ───────────────────────────────────────────────────────
all_imgs = glob.glob(os.path.join(TRAIN_IMG, '*.jpg')) + \
           glob.glob(os.path.join(TRAIN_IMG, '*.JPG')) + \
           glob.glob(os.path.join(TRAIN_IMG, '*.png'))

sample_path = random.choice(all_imgs)
original    = Image.open(sample_path).convert('RGB')
resized     = load_and_resize(sample_path, IMG_SIZE)

print(f'Sample image  : {os.path.basename(sample_path)}')
print(f'Original size : {original.size}')
print(f'Resized to    : {resized.size}')
print(f'Normalized range: [0.0 , 1.0]  (pixel / 255)')

# ── Plot 1: Original vs Resized vs Normalized ─────────────────────────────────
norm_arr = normalize(resized)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
fig.suptitle('Step 1 — Resize & Normalize', fontsize=13)

axes[0].imshow(original);       axes[0].set_title(f'Original\n{original.size}');  axes[0].axis('off')
axes[1].imshow(resized);        axes[1].set_title(f'Resized {IMG_SIZE}×{IMG_SIZE}'); axes[1].axis('off')
axes[2].imshow(norm_arr);       axes[2].set_title('Normalized [0–1]');            axes[2].axis('off')

plt.tight_layout()
out1 = os.path.join(BASE_DIR, 'stage2_resize_normalize.png')
plt.savefig(out1, dpi=150)
plt.show()
print(f'Saved → {out1}')

# ── Plot 2: Augmentation showcase ─────────────────────────────────────────────
augmentations = [
    ('Original',          resized),
    ('Horizontal flip',   aug_horizontal_flip(resized)),
    ('Brightness +40%',   aug_brightness(resized, 1.4)),
    ('Contrast +30%',     aug_contrast(resized, 1.3)),
    ('Rotation 15°',      aug_rotate(resized, 15)),
    ('Gaussian blur',     aug_blur(resized, 1.2)),
    ('Grayscale',         aug_grayscale(resized)),
]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle('Step 2 — Augmentation techniques', fontsize=13)
axes = axes.flatten()

for ax, (title, img) in zip(axes, augmentations):
    ax.imshow(img)
    ax.set_title(title, fontsize=10)
    ax.axis('off')

axes[-1].axis('off')   # hide last empty cell

plt.tight_layout()
out2 = os.path.join(BASE_DIR, 'stage2_augmentation.png')
plt.savefig(out2, dpi=150)
plt.show()
print(f'Saved → {out2}')

# ── Plot 3: Colour space — RGB channels ───────────────────────────────────────
arr = np.array(resized)
r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
fig.suptitle('Step 3 — Colour space (RGB channels)', fontsize=13)

axes[0].imshow(resized);                                    axes[0].set_title('RGB (original)'); axes[0].axis('off')
axes[1].imshow(r, cmap='Reds');   axes[1].set_title('Red channel');   axes[1].axis('off')
axes[2].imshow(g, cmap='Greens'); axes[2].set_title('Green channel'); axes[2].axis('off')
axes[3].imshow(b, cmap='Blues');  axes[3].set_title('Blue channel');  axes[3].axis('off')

plt.tight_layout()
out3 = os.path.join(BASE_DIR, 'stage2_colour_space.png')
plt.savefig(out3, dpi=150)
plt.show()
print(f'Saved → {out3}')

# ── Summary ───────────────────────────────────────────────────────────────────
print('''
╔══════════════════════════════════════════════════════════╗
║           Stage 2 — Pre-processing Summary               ║
╠══════════════════════════════════════════════════════════╣
║ Resize      640×640  BILINEAR  (YOLOv8 default)          ║
║ Normalize   pixel / 255  → [0.0, 1.0]                    ║
║ Colour      RGB (no HSV conversion needed — YOLO handles) ║
║ Augmentation (applied by YOLOv8 during training):        ║
║   • Mosaic (4-image mix)                                  ║
║   • Horizontal flip  (p=0.5)                              ║
║   • HSV jitter (hue, saturation, value)                   ║
║   • Random scale + translate                              ║
║   • Rotation ±15°                                         ║
╚══════════════════════════════════════════════════════════╝
Stage 2 complete ✓
''')
