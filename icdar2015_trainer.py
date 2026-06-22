"""
ICDAR 2015 → Training Pipeline Converter
Digital Footprint Analyzer

ICDAR 2015 Challenge 4 (Incidental Scene Text) format:
  - Images : ch4_training_images/img_1.jpg ... img_1000.jpg
  - Labels : ch4_training_localization_transcription_gt/
                 gt_img_1.txt ... gt_img_1000.txt
  - Each gt file line:
      x1,y1,x2,y2,x3,y3,x4,y4,transcription
      (### means illegible — these are SKIPPED)

Usage:
  python icdar2015_trainer.py --icdar "C:/Users/LOVE/Downloads/ICDAR2015"
  python icdar2015_trainer.py --icdar "C:/path/to/icdar" --train-crnn --epochs 20
  python icdar2015_trainer.py --icdar "C:/path/to/icdar" --save-text-only

The script will:
  1. Scan your ICDAR 2015 folder structure
  2. Extract all text labels (skip ### illegible ones)
  3. Crop word/text-region images from originals
  4. Train CRNN directly on the real ICDAR images
  5. Also save an icdar_texts.txt usable by train_all_models.py
"""

import os
import sys
import glob
import argparse
import pickle
import re
import time
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────────────────────────────────────
# ARGUMENT PARSING
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Train Digital Footprint Analyzer on ICDAR 2015 data'
    )
    p.add_argument('--icdar',       required=True,
                   help='Path to your ICDAR 2015 root folder')
    p.add_argument('--train-crnn',  action='store_true',
                   help='Train CRNN model on ICDAR images (needs PyTorch)')
    p.add_argument('--train-toxic', action='store_true',
                   help='Train toxic content detector on ICDAR texts')
    p.add_argument('--save-text-only', action='store_true',
                   help='Only extract texts → icdar_texts.txt, do not train')
    p.add_argument('--epochs',      type=int, default=15,
                   help='CRNN training epochs (default 15)')
    p.add_argument('--batch-size',  type=int, default=16,
                   help='Batch size (default 16)')
    p.add_argument('--lr',          type=float, default=1e-3,
                   help='Learning rate (default 0.001)')
    p.add_argument('--max-images',  type=int, default=0,
                   help='Limit to N word crops (0 = use all)')
    p.add_argument('--out-dir',     default='icdar_crops',
                   help='Where to save cropped word images')
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 — DETECT ICDAR 2015 FOLDER STRUCTURE
# ──────────────────────────────────────────────────────────────────────────────

def find_icdar_folders(root):
    """
    Finds the image folder and GT folder inside the ICDAR 2015 root.
    Handles:
      - Flat structure: all img_*.jpg + gt_img_*.txt in same folder
      - Subfolder structure: ch4_training_images/ and ch4_training_localization_transcription_gt/
    """
    root = os.path.abspath(root)
    print(f"\n📂 Scanning ICDAR folder: {root}")

    img_dir = None
    gt_dir  = None

    # ── Case 1: Flat structure (both images + GT in root) ────────────────────
    jpg_in_root = glob.glob(os.path.join(root, 'img_*.jpg'))
    gt_in_root  = glob.glob(os.path.join(root, 'gt_img_*.txt'))
    if jpg_in_root and gt_in_root:
        img_dir = root
        gt_dir  = root
        print(f"   📷 Flat structure detected!")
        print(f"   📷 Images : {len(jpg_in_root)} .jpg files in root folder")
        print(f"   📋 GT     : {len(gt_in_root)} .txt files in root folder")
        return img_dir, gt_dir

    # ── Case 2: Subfolder structure ──────────────────────────────────────────
    for sub in os.listdir(root):
        sub_path = os.path.join(root, sub)
        if not os.path.isdir(sub_path):
            continue
        sl = sub.lower()
        if any(c in sl for c in ['image', 'img', 'photo']):
            img_dir = sub_path
        if any(c in sl for c in ['gt', 'label', 'annot', 'transcription']):
            gt_dir = sub_path

    # ── Case 3: Generic fallback ─────────────────────────────────────────────
    if img_dir is None:
        all_jpg = glob.glob(os.path.join(root, '*.jpg')) + glob.glob(os.path.join(root, '*.png'))
        if all_jpg:
            img_dir = root
    if gt_dir is None:
        all_txt = glob.glob(os.path.join(root, '*.txt'))
        if all_txt:
            gt_dir = root

    print(f"   📷 Image folder : {img_dir or '❌ NOT FOUND'}")
    print(f"   📋 GT folder    : {gt_dir  or '❌ NOT FOUND'}")

    if img_dir is None or gt_dir is None:
        print("\n⚠️  Could not auto-detect folders.")
        print("   Your folder contains:")
        for item in sorted(os.listdir(root)):
            print(f"      {item}")
        sys.exit(1)

    return img_dir, gt_dir


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 — PARSE ICDAR 2015 GROUND TRUTH
# ──────────────────────────────────────────────────────────────────────────────

def parse_gt_file(gt_path):
    """
    Parse one ICDAR 2015 GT file.
    Returns list of (points, text) tuples.
    points = [(x1,y1),(x2,y2),(x3,y3),(x4,y4)]
    """
    results = []
    try:
        with open(gt_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Remove BOM if present
                line = line.lstrip('\ufeff')
                parts = line.split(',')
                if len(parts) < 9:
                    continue
                try:
                    coords = list(map(int, parts[:8]))
                    text = ','.join(parts[8:]).strip()
                    # Strip surrounding quotes
                    text = text.strip('"\'')
                    # Skip illegible annotations
                    if text == '###' or not text:
                        continue
                    points = [
                        (coords[0], coords[1]),
                        (coords[2], coords[3]),
                        (coords[4], coords[5]),
                        (coords[6], coords[7]),
                    ]
                    results.append((points, text))
                except (ValueError, IndexError):
                    continue
    except Exception as e:
        print(f"   ⚠️  Error reading {gt_path}: {e}")
    return results


def load_icdar_dataset(img_dir, gt_dir, max_images=0):
    """
    Load all ICDAR 2015 image+label pairs.
    Returns:
      image_paths : list of (img_path, [(points, text), ...])
      all_texts   : flat list of all text strings
    """
    print(f"\n📖 Loading ICDAR 2015 dataset...")

    # Find all GT files
    gt_files = sorted(glob.glob(os.path.join(gt_dir, 'gt_*.txt')))
    if not gt_files:
        # Try without gt_ prefix
        gt_files = sorted(glob.glob(os.path.join(gt_dir, '*.txt')))

    if not gt_files:
        print(f"❌ No .txt GT files found in: {gt_dir}")
        sys.exit(1)

    print(f"   Found {len(gt_files)} GT files")

    image_paths = []
    all_texts   = []
    skipped     = 0

    for gt_file in gt_files:
        # Derive image filename from gt filename
        # gt_img_1.txt → img_1.jpg
        base = os.path.basename(gt_file)
        img_name = base.replace('gt_', '').replace('.txt', '')

        # Try .jpg and .png
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
            candidate = os.path.join(img_dir, img_name + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break

        if img_path is None:
            skipped += 1
            continue

        annotations = parse_gt_file(gt_file)
        if not annotations:
            continue

        image_paths.append((img_path, annotations))
        for _, text in annotations:
            all_texts.append(text)

        if max_images > 0 and len(image_paths) >= max_images:
            break

    print(f"   ✅ Loaded  : {len(image_paths)} images with annotations")
    print(f"   ✅ Texts   : {len(all_texts)} text instances")
    print(f"   ⏭️  Skipped : {skipped} (image not found)")

    return image_paths, all_texts


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 — CROP WORD REGIONS
# ──────────────────────────────────────────────────────────────────────────────

def crop_word_regions(image_paths, out_dir, max_crops=0):
    """
    Crop text regions from ICDAR images using bounding polygon.
    Saves crops to out_dir/.
    Returns list of (crop_path, label_text)
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        print("❌ OpenCV not found. Install: pip install opencv-python")
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)
    pairs   = []   # (crop_path, text)
    count   = 0
    skipped = 0

    print(f"\n✂️  Cropping word regions → {out_dir}/")

    for img_path, annotations in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        for points, text in annotations:
            # Compute bounding box from the 4 points
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            x1, x2 = max(0, min(xs)), min(w, max(xs))
            y1, y2 = max(0, min(ys)), min(h, max(ys))

            if x2 - x1 < 4 or y2 - y1 < 4:
                skipped += 1
                continue

            crop = img[y1:y2, x1:x2]

            # Convert to grayscale for CRNN
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

            crop_name = f"icdar_{count:06d}.jpg"
            crop_path = os.path.join(out_dir, crop_name)
            cv2.imwrite(crop_path, gray)

            pairs.append((crop_path, text))
            count += 1

            if max_crops > 0 and count >= max_crops:
                break

        if max_crops > 0 and count >= max_crops:
            break

    print(f"   ✅ Saved {count} word crops  (skipped {skipped} too-small)")
    return pairs


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 — SAVE TEXTS TO FILE (for train_all_models.py)
# ──────────────────────────────────────────────────────────────────────────────

def save_text_file(all_texts, output_path='icdar_texts.txt'):
    """
    Save all ICDAR texts in synth_text.txt-compatible format.
    Lines without 0| or 1| prefix are used as OCR training data.
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# ICDAR 2015 texts — auto-generated\n")
        f.write(f"# Total: {len(all_texts)} entries\n\n")
        for text in all_texts:
            text = text.strip()
            if text and text != '###':
                f.write(text + '\n')

    print(f"\n💾 Saved {len(all_texts)} texts → {output_path}")
    print("   ℹ️  You can now run:")
    print("      python train_all_models.py --file icdar_texts.txt --skip-paddle")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 5 — TRAIN CRNN ON REAL ICDAR IMAGES
# ──────────────────────────────────────────────────────────────────────────────

def train_crnn_on_icdar(pairs, epochs=15, batch_size=16, lr=1e-3):
    """
    Train CRNN model directly on cropped ICDAR word images.
    pairs = [(crop_path, label_text), ...]
    """
    print("\n" + "="*70)
    print("🔤 TRAINING CRNN ON ICDAR 2015 REAL IMAGES")
    print("="*70)

    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import Dataset, DataLoader
        import cv2
        import numpy as np
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("   Install: pip install torch torchvision opencv-python")
        return False

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   🖥️  Device: {device}")
    if device.type == 'cuda':
        print(f"   🎮 GPU   : {torch.cuda.get_device_name(0)}")
    else:
        print("   ⚠️  No GPU detected — training on CPU (will be slow)")
        print("   💡 Tip: Use Google Colab for free GPU training!")

    # ── Build charset from labels ─────────────────────────────────────────────
    all_labels = [text.lower() for _, text in pairs]
    chars      = sorted(set(''.join(all_labels)))
    char2idx   = {c: i+1 for i, c in enumerate(chars)}  # 0 = CTC blank
    idx2char   = {i+1: c for i, c in enumerate(chars)}
    nclass     = len(chars) + 1
    print(f"   📝 Charset: {len(chars)} characters")
    print(f"   📸 Training samples: {len(pairs)}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    IMG_H  = 32
    IMG_W  = 128  # fixed width, pad/resize

    class ICDARDataset(Dataset):
        def __init__(self, pairs, char2idx, img_h=32, img_w=128):
            self.pairs    = pairs
            self.char2idx = char2idx
            self.img_h    = img_h
            self.img_w    = img_w

        def __len__(self):
            return len(self.pairs)

        def __getitem__(self, idx):
            crop_path, text = self.pairs[idx]

            img = cv2.imread(crop_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.ones((self.img_h, self.img_w), dtype=np.uint8) * 255

            # Resize to fixed height, then pad/crop width
            h, w = img.shape
            new_w = min(int(w * self.img_h / max(h, 1)), self.img_w * 3)
            new_w = max(new_w, 4)
            img = cv2.resize(img, (new_w, self.img_h))

            # Pad or crop to img_w
            if new_w < self.img_w:
                pad = np.ones((self.img_h, self.img_w - new_w), dtype=np.uint8) * 255
                img = np.hstack([img, pad])
            else:
                img = img[:, :self.img_w]

            img_t = torch.tensor(img / 255.0, dtype=torch.float32).unsqueeze(0)

            label_str = text.lower()
            label_enc = [self.char2idx[c] for c in label_str if c in self.char2idx]
            return img_t, label_enc, label_str

    def collate_fn(batch):
        imgs, label_encs, label_strs = zip(*batch)
        imgs    = torch.stack(imgs)
        lengths = torch.tensor([len(l) for l in label_encs], dtype=torch.long)
        targets = torch.tensor([c for l in label_encs for c in l], dtype=torch.long)
        return imgs, targets, lengths, label_strs

    dataset    = ICDARDataset(pairs, char2idx, IMG_H, IMG_W)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, drop_last=True, num_workers=0
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    try:
        from craft_crnn_models import CRNN
        model = CRNN(imgH=IMG_H, nc=1, nclass=nclass, nh=256)
        print("   ✅ Using CRNN from craft_crnn_models.py")
    except Exception:
        class BiLSTM(nn.Module):
            def __init__(self, nIn, nHidden, nOut):
                super().__init__()
                self.rnn = nn.LSTM(nIn, nHidden, bidirectional=True, batch_first=False)
                self.fc  = nn.Linear(nHidden * 2, nOut)
            def forward(self, x):
                out, _ = self.rnn(x)
                T, B, H = out.shape
                return self.fc(out.view(T*B, H)).view(T, B, -1)

        class CRNN(nn.Module):
            def __init__(self, imgH, nc, nclass, nh):
                super().__init__()
                self.cnn = nn.Sequential(
                    nn.Conv2d(nc, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2,2),
                    nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2,2),
                    nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
                    nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
                    nn.MaxPool2d((2,2),(2,1),(0,1)),
                    nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
                    nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True),
                    nn.MaxPool2d((2,2),(2,1),(0,1)),
                    nn.Conv2d(512, 512, 2, 1, 0), nn.BatchNorm2d(512), nn.ReLU(True),
                )
                self.rnn = nn.Sequential(
                    BiLSTM(512, nh, nh), BiLSTM(nh, nh, nclass)
                )
            def forward(self, x):
                conv = self.cnn(x)
                b, c, h, w = conv.size()
                conv = conv.squeeze(2).permute(2,0,1)
                return self.rnn(conv)

        model = CRNN(imgH=IMG_H, nc=1, nclass=nclass, nh=256)
        print("   ✅ Using inline CRNN architecture")

    model = model.to(device)

    # Fine-tune from existing weights if available
    crnn_path = os.path.join('models', 'crnn.pth')
    os.makedirs('models', exist_ok=True)
    if os.path.exists(crnn_path):
        try:
            state = torch.load(crnn_path, map_location=device)
            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']
            model.load_state_dict(state, strict=False)
            print(f"   📦 Fine-tuning from existing weights: {crnn_path}")
        except Exception as e:
            print(f"   ⚠️  Could not load existing weights: {e} — training from scratch")

    # ── Training loop ─────────────────────────────────────────────────────────
    criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    print(f"\n   🏋️  Training {epochs} epochs | batch={batch_size} | lr={lr}")
    print()

    best_loss = float('inf')
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for imgs, targets, lengths, _ in dataloader:
            imgs    = imgs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            preds = model(imgs)
            T, B, _ = preds.shape
            preds_log    = preds.log_softmax(2)
            input_lengths = torch.full((B,), T, dtype=torch.long, device=device)

            loss = criterion(preds_log, targets, input_lengths, lengths.to(device))
            if not torch.isnan(loss) and not torch.isinf(loss):
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total_loss += loss.item()
                n_batches  += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        saved    = ''
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), crnn_path)
            saved = '  ⭐ saved'

        print(f"   Epoch [{epoch:3d}/{epochs}]  Loss: {avg_loss:.4f}{saved}")

    # Save charset
    charset_path = os.path.join('models', 'crnn_charset.pkl')
    with open(charset_path, 'wb') as f:
        pickle.dump({'chars': chars, 'char2idx': char2idx, 'idx2char': idx2char}, f)

    print(f"\n   ✅ Best model saved : {crnn_path}  (loss={best_loss:.4f})")
    print(f"   ✅ Charset saved    : {charset_path}")
    return True


# ──────────────────────────────────────────────────────────────────────────────
# STEP 6 — TRAIN TOXIC DETECTOR (bonus)
# ──────────────────────────────────────────────────────────────────────────────

def train_toxic_on_texts(all_texts):
    """Quick toxic model refresh using ICDAR texts as 'safe' (label=0)."""
    print("\n" + "="*70)
    print("🧠 REFRESHING TOXIC CONTENT DETECTOR WITH ICDAR TEXTS")
    print("="*70)
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        import pickle
    except ImportError:
        print("❌ scikit-learn not found. Install: pip install scikit-learn")
        return False

    # Load existing labeled data if available
    existing = []
    if os.path.exists('synth_text.txt'):
        with open('synth_text.txt', 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith('0|'):
                    existing.append((line[2:], 0))
                elif line.startswith('1|'):
                    existing.append((line[2:], 1))
        print(f"   📄 Loaded {len(existing)} existing labeled samples")

    # ICDAR texts are real-world text — label as non-toxic (0)
    icdar_labeled = [(t, 0) for t in all_texts if t.strip()]
    combined = existing + icdar_labeled

    if len(combined) < 10:
        print("⚠️  Not enough labeled data. Need at least 10 labeled lines.")
        return False

    texts  = [t for t, _ in combined]
    labels = [l for _, l in combined]
    print(f"   Total samples  : {len(texts)}")
    print(f"   Non-toxic (0)  : {labels.count(0)}")
    print(f"   Toxic (1)      : {labels.count(1)}")

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    if len(set(labels)) < 2:
        print("⚠️  Need both toxic and non-toxic samples. Add 1| lines to synth_text.txt")
        return False

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    vec   = TfidfVectorizer(max_features=5000, ngram_range=(1,3))
    model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    model.fit(vec.fit_transform(X_train), y_train)

    acc = accuracy_score(y_test, model.predict(vec.transform(X_test)))
    print(f"   Test accuracy  : {acc:.2%}")

    with open('toxic_model.pkl', 'wb') as f: pickle.dump(model, f)
    with open('tfidf_vectorizer.pkl', 'wb') as f: pickle.dump(vec, f)
    print("   ✅ Saved: toxic_model.pkl")
    print("   ✅ Saved: tfidf_vectorizer.pkl")
    return True


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("\n" + "="*70)
    print("🚀 ICDAR 2015 → DIGITAL FOOTPRINT ANALYZER TRAINER")
    print("="*70)
    print(f"   ICDAR path : {args.icdar}")
    print(f"   Mode       : {'text-only' if args.save_text_only else 'full training'}")

    # Detect folder structure
    img_dir, gt_dir = find_icdar_folders(args.icdar)

    # Load dataset
    image_paths, all_texts = load_icdar_dataset(
        img_dir, gt_dir, max_images=args.max_images
    )

    if not all_texts:
        print("\n❌ No text found in ICDAR GT files. Check your folder structure.")
        sys.exit(1)

    # Always save the text file
    save_text_file(all_texts)

    if args.save_text_only:
        print("\n✅ Text extraction complete. Run:")
        print("   python train_all_models.py --file icdar_texts.txt --skip-paddle")
        return

    start = time.time()
    results = {}

    # Crop word images
    pairs = crop_word_regions(image_paths, args.out_dir,
                              max_crops=args.max_images)

    # Train CRNN
    if args.train_crnn or not args.train_toxic:
        results['CRNN'] = train_crnn_on_icdar(
            pairs, args.epochs, args.batch_size, args.lr
        )

    # Train Toxic Detector
    if args.train_toxic:
        results['Toxic'] = train_toxic_on_texts(all_texts)

    # Summary
    elapsed = time.time() - start
    print("\n" + "="*70)
    print("✅ ICDAR 2015 TRAINING COMPLETE")
    print("="*70)
    print(f"   Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    for name, ok in results.items():
        print(f"   {name:8s}: {'✅ Success' if ok else '❌ Failed'}")
    print()
    print("   Files saved:")
    for f in ['icdar_texts.txt',
              os.path.join('models', 'crnn.pth'),
              os.path.join('models', 'crnn_charset.pkl'),
              'toxic_model.pkl', 'tfidf_vectorizer.pkl']:
        if os.path.exists(f):
            print(f"   ✅ {f}")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
