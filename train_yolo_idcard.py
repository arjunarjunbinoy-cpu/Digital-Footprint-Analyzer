"""
YOLOv8 ID Card Detector - Training Script

Approach:
1. Generate synthetic Indian ID card images (Aadhar, PAN, Voter ID style)
2. Auto-label bounding boxes (YOLO format)
3. Train YOLOv8n (nano - fastest) on the synthetic dataset
4. Output: best.pt model usable by image_module.py

Run:
    python train_yolo_idcard.py
"""

import cv2
import numpy as np
import os
import random
import yaml
import shutil
from pathlib import Path

# ─────────────────────────────────────────────────────────────────
# STEP 1: Generate Synthetic ID Card Images
# ─────────────────────────────────────────────────────────────────

BG_COLORS = [
    (245, 245, 245),   # white
    (230, 240, 255),   # light blue
    (240, 255, 240),   # light green
    (255, 245, 230),   # cream
    (220, 220, 230),   # silver
    (210, 230, 210),   # mint
    (255, 240, 245),   # lavender
]

CARD_COLORS = [
    (255, 255, 255),   # white card
    (30, 80, 200),     # blue (Aadhar/Voter)
    (10, 120, 60),     # green
    (180, 20, 20),     # red
    (240, 180, 10),    # gold
    (50, 50, 120),     # navy
    (200, 200, 200),   # silver
]

NOISE_TEXTS = [
    "GOVERNMENT OF INDIA", "AADHAAR", "UNIQUE IDENTIFICATION",
    "DATE OF BIRTH", "MALE", "FEMALE", "PAN CARD",
    "INCOME TAX DEPARTMENT", "VOTER ID", "ELECTION COMMISSION",
    "DRIVING LICENCE", "TRANSPORT DEPARTMENT", "VALID TILL",
    "REPUBLIC OF INDIA", "MINISTRY OF FINANCE",
]


def draw_text_safe(img, text, pos, font_scale=0.4, color=(0,0,0), thickness=1):
    """Draw text, catching any errors."""
    try:
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, thickness, cv2.LINE_AA)
    except Exception:
        pass


def generate_id_card_image(img_w=640, img_h=480):
    """
    Generates a synthetic scene with 1-2 ID cards placed on it.
    Returns (image_bgr, list_of_bboxes_normalized).
    """
    # Background scene
    bg_color = random.choice(BG_COLORS)
    scene = np.full((img_h, img_w, 3), bg_color, dtype=np.uint8)

    # Add subtle noise to background
    noise = np.random.randint(-15, 15, scene.shape, dtype=np.int16)
    scene = np.clip(scene.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    bboxes = []
    n_cards = random.randint(1, 2)

    for _ in range(n_cards):
        # Card size: credit card aspect ratio ≈ 85.6mm × 54mm ≈ 1.585:1
        card_w = random.randint(200, 360)
        card_h = int(card_w / 1.60) + random.randint(-10, 10)
        card_h = max(card_h, 100)

        # Random position (must fit in scene)
        if img_w - card_w < 10 or img_h - card_h < 10:
            continue
        x1 = random.randint(10, img_w - card_w - 10)
        y1 = random.randint(10, img_h - card_h - 10)
        x2 = x1 + card_w
        y2 = y1 + card_h

        # Draw card body
        card_color = random.choice(CARD_COLORS)
        cv2.rectangle(scene, (x1, y1), (x2, y2), card_color, -1)

        # Card border
        border_color = tuple(max(0, c - 60) for c in card_color)
        cv2.rectangle(scene, (x1, y1), (x2, y2), border_color, 2)

        # Card rounded-corner illusion (draw slightly lighter inner)
        inner_color = tuple(min(255, c + 30) for c in card_color)
        cv2.rectangle(scene, (x1+4, y1+4), (x2-4, y2-4), inner_color, 1)

        # Header stripe
        stripe_h = int(card_h * 0.25)
        header_color = tuple(max(0, c - 80) for c in card_color)
        cv2.rectangle(scene, (x1, y1), (x2, y1 + stripe_h), header_color, -1)

        # Text on card
        text_color = (255, 255, 255) if sum(card_color) < 400 else (30, 30, 30)

        # Header text
        header_text = random.choice(NOISE_TEXTS[:6])
        draw_text_safe(scene, header_text, (x1 + 6, y1 + stripe_h//2 + 5),
                       font_scale=0.35, color=text_color)

        # Simulate photo box (top-right of card)
        photo_x = x2 - int(card_w * 0.25) - 5
        photo_y = y1 + stripe_h + 5
        photo_w = int(card_w * 0.22)
        photo_h = int(card_h * 0.50)
        cv2.rectangle(scene, (photo_x, photo_y),
                      (photo_x + photo_w, photo_y + photo_h),
                      (180, 180, 200), -1)
        cv2.rectangle(scene, (photo_x, photo_y),
                      (photo_x + photo_w, photo_y + photo_h),
                      (120, 120, 140), 1)

        # Body text lines
        body_text_color = (30, 30, 30) if sum(card_color) > 400 else (240, 240, 240)
        line_y = y1 + stripe_h + 18
        for line_text in [
            "XXXXXXXX XXXX XXXX",
            "DOB: XX/XX/XXXX",
            "GENDER: MALE",
            random.choice(NOISE_TEXTS[6:]),
        ]:
            if line_y < y2 - 15:
                draw_text_safe(scene, line_text, (x1 + 6, line_y),
                               font_scale=0.28, color=body_text_color)
                line_y += 16

        # Hologram circle (bottom-left)
        holo_x = x1 + int(card_w * 0.1)
        holo_y = y2 - int(card_h * 0.15)
        holo_r = int(min(card_w, card_h) * 0.06)
        cv2.circle(scene, (holo_x, holo_y), holo_r, (200, 200, 50), -1)
        cv2.circle(scene, (holo_x, holo_y), holo_r, (150, 150, 0), 1)

        # MRZ-like strip at bottom (passport style, randomly)
        if random.random() < 0.3:
            mrz_y = y2 - 20
            mrz_color = (240, 240, 240) if sum(card_color) > 400 else (50, 50, 50)
            cv2.rectangle(scene, (x1 + 4, mrz_y), (x2 - 4, y2 - 4), mrz_color, -1)
            draw_text_safe(scene, "P<IND<<XXXXXX<<XXXXXXXXXXXX<<<<<<",
                           (x1 + 6, mrz_y + 10), font_scale=0.22, color=(80, 80, 80))

        # YOLO normalized bbox (cx, cy, w, h)
        cx = (x1 + x2) / 2.0 / img_w
        cy = (y1 + y2) / 2.0 / img_h
        bw = card_w / img_w
        bh = card_h / img_h
        bboxes.append((cx, cy, bw, bh))

    return scene, bboxes


def generate_negative_image(img_w=640, img_h=480):
    """
    Generate a scene WITHOUT any ID cards (negative example).
    """
    bg_color = random.choice(BG_COLORS)
    scene = np.full((img_h, img_w, 3), bg_color, dtype=np.uint8)

    # Add some random rectangles that are NOT card-shaped
    for _ in range(random.randint(0, 3)):
        x1 = random.randint(0, img_w // 2)
        y1 = random.randint(0, img_h // 2)
        x2 = x1 + random.randint(10, 80)
        y2 = y1 + random.randint(10, 80)
        color = (random.randint(100, 255), random.randint(100, 255), random.randint(100, 255))
        cv2.rectangle(scene, (x1, y1), (x2, y2), color, -1)

    # Add random noise
    noise = np.random.randint(-20, 20, scene.shape, dtype=np.int16)
    scene = np.clip(scene.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return scene


# ─────────────────────────────────────────────────────────────────
# STEP 2: Build Dataset Directory Structure
# ─────────────────────────────────────────────────────────────────

def build_dataset(base_dir="yolo_idcard_dataset", n_train=400, n_val=80, n_neg=100):
    """
    Generate synthetic dataset:
    - n_train positive images + n_neg//2 negative images for training
    - n_val positive images + n_neg//2 negative images for validation
    """
    base = Path(base_dir)
    for split in ["train", "val"]:
        (base / "images" / split).mkdir(parents=True, exist_ok=True)
        (base / "labels" / split).mkdir(parents=True, exist_ok=True)

    def save_sample(split, idx, img, bboxes):
        img_path = base / "images" / split / f"img_{idx:04d}.jpg"
        lbl_path = base / "labels" / split / f"img_{idx:04d}.txt"
        cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        with open(lbl_path, "w") as f:
            for (cx, cy, bw, bh) in bboxes:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

    print(f"  Generating {n_train} training images...")
    for i in range(n_train):
        img, bboxes = generate_id_card_image()
        save_sample("train", i, img, bboxes)
    for j in range(n_neg // 2):
        img = generate_negative_image()
        save_sample("train", n_train + j, img, [])  # empty label = negative

    print(f"  Generating {n_val} validation images...")
    for i in range(n_val):
        img, bboxes = generate_id_card_image()
        save_sample("val", i, img, bboxes)
    for j in range(n_neg // 2):
        img = generate_negative_image()
        save_sample("val", n_val + j, img, [])

    # YAML config
    yaml_content = {
        "path": str(base.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["id_card"]
    }
    yaml_path = base / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    total = n_train + n_val + n_neg
    print(f"  Dataset ready: {total} images total")
    print(f"  YAML: {yaml_path}")
    return str(yaml_path)


# ─────────────────────────────────────────────────────────────────
# STEP 3: Train YOLOv8n
# ─────────────────────────────────────────────────────────────────

def train_yolo(yaml_path):
    from ultralytics import YOLO

    print("\n  Loading YOLOv8n (nano) base model...")
    model = YOLO("yolov8n.pt")   # downloads ~6MB if not already present

    print("  Starting training (30 epochs, img size 416)...")
    results = model.train(
        data=yaml_path,
        epochs=30,
        imgsz=416,
        batch=8,
        patience=10,          # early stopping
        project="yolo_idcard_runs",
        name="idcard_v1",
        exist_ok=True,
        verbose=False,
        device=0,             # GPU 0 — falls back to CPU automatically
    )
    return results


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("=" * 65)
    print("  YOLOv8 ID CARD DETECTOR — SYNTHETIC TRAINING PIPELINE")
    print("=" * 65)

    # Step 1: Generate dataset
    print("\n[1/3] Generating synthetic dataset...")
    yaml_path = build_dataset(
        base_dir="yolo_idcard_dataset",
        n_train=500,    # positive training images
        n_val=100,      # positive validation images
        n_neg=120,      # negative images (split 50/50 train/val)
    )

    # Step 2: Train
    print("\n[2/3] Training YOLOv8n...")
    try:
        results = train_yolo(yaml_path)
        best_model = Path("yolo_idcard_runs/idcard_v1/weights/best.pt")
        print(f"\n[3/3] Best model saved: {best_model}")
        print("\n" + "=" * 65)
        print("  TRAINING COMPLETE!")
        print("=" * 65)
        print(f"\n  Model path: {best_model.resolve()}")
        print("  Add this to image_module.py:")
        print(f"    self.yolo_idcard = YOLO('{best_model.resolve()}')")
        print("=" * 65)
    except Exception as e:
        print(f"\n[!] Training error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
