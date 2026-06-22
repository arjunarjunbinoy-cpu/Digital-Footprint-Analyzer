"""
train_word_images.py
--------------------
Train CRNN OCR model using ICDAR 2015 ch4_training_word_images_gt.zip
Dataset format:
    gt.txt  ->  word_N.png, "Label"
    word_1.png, word_2.png ... word_4468.png

Usage:
    python train_word_images.py
    python train_word_images.py --zip "C:\\Users\\LOVE\\Downloads\\ch4_training_word_images_gt.zip" --epochs 20
    python train_word_images.py --test-run   (quick 3-epoch test with 100 images)
"""

import argparse
import os
import io
import re
import pickle
import zipfile
import random
import time

import numpy as np
from PIL import Image

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
DEFAULT_ZIP    = r"C:\Users\LOVE\Downloads\ch4_training_word_images_gt.zip"
MODEL_DIR      = os.path.join(os.path.dirname(__file__), "models")
CRNN_MODEL     = os.path.join(MODEL_DIR, "crnn.pth")
CHARSET_FILE   = os.path.join(MODEL_DIR, "crnn_charset.pkl")

IMG_HEIGHT     = 32          # Standard CRNN height
IMG_WIDTH      = 128         # Fixed width (images will be resized)
HIDDEN_SIZE    = 256
NUM_LAYERS     = 2

# ──────────────────────────────────────────────
# IMPORTS (with friendly error messages)
# ──────────────────────────────────────────────
def check_deps():
    missing = []
    try:
        import torch
    except ImportError:
        missing.append("torch torchvision")
    try:
        from PIL import Image
    except ImportError:
        missing.append("Pillow")
    if missing:
        print("[ERROR] Missing packages. Run:")
        for m in missing:
            print(f"   pip install {m}")
        exit(1)

check_deps()

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms


# ──────────────────────────────────────────────
# DATASET
# ──────────────────────────────────────────────
class WordImageDataset(Dataset):
    """Loads ICDAR word images directly from the ZIP file."""

    def __init__(self, zip_path, transform=None, max_images=0):
        self.zip_path  = zip_path
        self.transform = transform
        self.samples   = []   # list of (zip_member_name, label_str)
        self.charset   = set()

        self._load_gt(max_images)

    def _load_gt(self, max_images):
        skipped = 0
        with zipfile.ZipFile(self.zip_path, 'r') as zf:
            raw = zf.read('gt.txt').decode('utf-8', errors='ignore')
            lines = raw.strip().splitlines()

            # Remove BOM if present
            if lines and lines[0].startswith('\ufeff'):
                lines[0] = lines[0][1:]

            zip_names = set(zf.namelist())

            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # Format:  word_N.png, "Label"
                m = re.match(r'^(word_\d+\.png)\s*,\s*"(.+)"$', line)
                if not m:
                    skipped += 1
                    continue

                img_name, label = m.group(1), m.group(2)

                # Filter: skip illegibles & multi-word (spaces)
                if '###' in label or ' ' in label:
                    skipped += 1
                    continue
                # Skip very short or very long labels
                if len(label) < 1 or len(label) > 25:
                    skipped += 1
                    continue
                if img_name not in zip_names:
                    skipped += 1
                    continue

                self.samples.append((img_name, label))
                self.charset.update(label)

                if max_images and len(self.samples) >= max_images:
                    break

        print(f"[OK] Dataset: {len(self.samples)} samples loaded  |  {skipped} skipped")
        print(f"     Charset size: {len(self.charset)} unique characters")

        # Open ZIP once and keep it open for __getitem__
        self._zf = zipfile.ZipFile(self.zip_path, 'r')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, label = self.samples[idx]
        img_bytes = self._zf.read(img_name)
        img = Image.open(io.BytesIO(img_bytes)).convert('L')   # grayscale
        if self.transform:
            img = self.transform(img)
        return img, label

    def __del__(self):
        try:
            self._zf.close()
        except Exception:
            pass


# ──────────────────────────────────────────────
# CRNN MODEL
# ──────────────────────────────────────────────
class CRNN(nn.Module):
    def __init__(self, num_classes, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS):
        super().__init__()
        # CNN backbone
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),  nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2,1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.MaxPool2d((2,1)),
            nn.Conv2d(512, 512, 2), nn.ReLU(),
        )
        # RNN
        self.rnn = nn.LSTM(512, hidden_size, num_layers,
                           bidirectional=True, batch_first=True)
        self.fc  = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x: [B, 1, H, W]
        feat = self.cnn(x)                # [B, C, 1, W']
        feat = feat.squeeze(2)            # [B, C, W']
        feat = feat.permute(0, 2, 1)      # [B, W', C]
        out, _ = self.rnn(feat)           # [B, W', hidden*2]
        out = self.fc(out)                # [B, W', num_classes]
        out = out.permute(1, 0, 2)        # [W', B, num_classes]
        return out


# ──────────────────────────────────────────────
# LABEL ENCODING (CTC)
# ──────────────────────────────────────────────
class LabelEncoder:
    def __init__(self, charset):
        chars = sorted(charset)
        self.char2idx = {c: i+1 for i, c in enumerate(chars)}  # 0 = blank
        self.idx2char = {i+1: c for i, c in enumerate(chars)}
        self.num_classes = len(chars) + 1  # +1 for CTC blank

    def encode(self, text):
        return [self.char2idx.get(c, 0) for c in text if c in self.char2idx]

    def decode(self, indices):
        result = []
        prev = 0
        for i in indices:
            if i != prev and i != 0:
                result.append(self.idx2char.get(i, '?'))
            prev = i
        return ''.join(result)

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({'char2idx': self.char2idx, 'idx2char': self.idx2char,
                         'num_classes': self.num_classes}, f)
        print(f"[SAVED] Charset saved -> {path}")


# ──────────────────────────────────────────────
# COLLATE
# ──────────────────────────────────────────────
def collate_fn(encoder):
    def _collate(batch):
        imgs, labels = zip(*batch)
        imgs = torch.stack(imgs, 0)
        encoded = [torch.tensor(encoder.encode(l), dtype=torch.long) for l in labels]
        label_lengths = torch.tensor([len(e) for e in encoded], dtype=torch.long)
        targets = torch.cat(encoded)
        return imgs, targets, label_lengths
    return _collate


# ──────────────────────────────────────────────
# TRAINING
# ──────────────────────────────────────────────
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cpu':
        print("[WARN] No GPU detected -- training on CPU (slower, but works!)")

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Transform
    transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # Dataset
    print(f"\nLoading dataset from: {args.zip}")
    dataset = WordImageDataset(args.zip, transform=transform,
                               max_images=args.max_images)

    if len(dataset) == 0:
        print("[ERROR] No samples loaded! Check your zip file.")
        return

    # Split train / val (90 / 10)
    val_size   = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    print(f"  Train: {train_size}  |  Val: {val_size}")

    # Label encoder
    encoder = LabelEncoder(dataset.charset)
    print(f"   Classes: {encoder.num_classes}")

    # Load existing charset if available (keeps compatibility)
    if os.path.exists(CHARSET_FILE):
        print(f"  (Existing charset found at {CHARSET_FILE} -- will be overwritten)")

    loader_kwargs = dict(
        batch_size=args.batch_size,
        collate_fn=collate_fn(encoder),
        num_workers=0,
        drop_last=True,
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)

    # Model
    model = CRNN(encoder.num_classes).to(device)

    # Load existing weights if available
    if os.path.exists(CRNN_MODEL) and not args.fresh:
        try:
            state = torch.load(CRNN_MODEL, map_location=device)
            # Check if num_classes matches
            fc_weight = state.get('fc.weight', None)
            if fc_weight is not None and fc_weight.shape[0] == encoder.num_classes:
                model.load_state_dict(state)
                print(f"[OK] Loaded existing weights from {CRNN_MODEL}")
            else:
                print("[WARN] Existing model has different charset size -- training from scratch")
        except Exception as e:
            print(f"[WARN] Could not load existing model: {e} -- starting fresh")

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_loss = float('inf')

    print(f"\nStarting training: {args.epochs} epochs, batch={args.batch_size}, lr={args.lr}")
    print("=" * 55)

    for epoch in range(1, args.epochs + 1):
        # ── TRAIN ──
        model.train()
        train_loss = 0.0
        t0 = time.time()

        for batch_idx, (imgs, targets, target_lengths) in enumerate(train_loader):
            imgs    = imgs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(imgs)                        # [T, B, C]
            T, B, C = logits.shape
            log_probs = logits.log_softmax(2)
            input_lengths = torch.full((B,), T, dtype=torch.long)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        avg_train = train_loss / max(len(train_loader), 1)

        # ── VALIDATE ──
        model.eval()
        val_loss = 0.0
        correct  = 0
        total    = 0

        with torch.no_grad():
            for imgs, targets, target_lengths in val_loader:
                imgs    = imgs.to(device)
                targets = targets.to(device)
                logits  = model(imgs)
                T, B, C = logits.shape
                log_probs = logits.log_softmax(2)
                input_lengths = torch.full((B,), T, dtype=torch.long)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    val_loss += loss.item()

                # Word-level accuracy
                preds = logits.argmax(2).permute(1, 0)  # [B, T]
                offset = 0
                for i, length in enumerate(target_lengths):
                    pred_seq   = preds[i].cpu().tolist()
                    pred_text  = encoder.decode(pred_seq)
                    gt_text    = encoder.decode(
                        targets[offset:offset+length].cpu().tolist())
                    if pred_text == gt_text:
                        correct += 1
                    total  += 1
                    offset += length

        avg_val  = val_loss / max(len(val_loader), 1)
        accuracy = 100.0 * correct / max(total, 1)
        elapsed  = time.time() - t0

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {avg_train:.4f} | "
              f"Val Loss: {avg_val:.4f} | "
              f"Accuracy: {accuracy:.1f}% | "
              f"Time: {elapsed:.1f}s")

        # Save best model
        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), CRNN_MODEL)
            encoder.save(CHARSET_FILE)
            print(f"   [SAVED] Best model saved (val_loss={best_loss:.4f})")

    print("\n" + "=" * 55)
    print(f"[DONE] Training complete!")
    print(f"   Best val loss : {best_loss:.4f}")
    print(f"   Model saved   : {CRNN_MODEL}")
    print(f"   Charset saved : {CHARSET_FILE}")
    print("\nYour OCR system will now use this trained model automatically.")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train CRNN on ICDAR word images")
    parser.add_argument('--zip',        default=DEFAULT_ZIP,
                        help='Path to ch4_training_word_images_gt.zip')
    parser.add_argument('--epochs',     type=int,   default=15)
    parser.add_argument('--batch-size', type=int,   default=16)
    parser.add_argument('--lr',         type=float, default=0.001)
    parser.add_argument('--max-images', type=int,   default=0,
                        help='Limit number of images (0 = all 4468)')
    parser.add_argument('--fresh',      action='store_true',
                        help='Ignore existing model weights, train from scratch')
    parser.add_argument('--test-run',   action='store_true',
                        help='Quick test: 100 images, 3 epochs')
    args = parser.parse_args()

    if args.test_run:
        args.max_images = 100
        args.epochs     = 3
        args.batch_size = 8
        print("[TEST] TEST RUN MODE: 100 images, 3 epochs")

    if not os.path.exists(args.zip):
        print(f"[ERROR] Zip file not found: {args.zip}")
        print("   Please set --zip to the correct path.")
        return

    train(args)


if __name__ == '__main__':
    main()
