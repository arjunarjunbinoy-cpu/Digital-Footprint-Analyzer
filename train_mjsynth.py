"""
train_mjsynth.py
----------------
Train CRNN OCR model on MJSynth (Synth90k) dataset.
Dataset: ~8.9 million word images, ~9 GB

Download from:
  https://www.robots.ox.ac.uk/~vgg/data/text/mjsynth.tar.gz

MJSynth folder structure after extraction:
  mnt/ramdisk/max/90kDICT32px/
    annotation_train.txt
    annotation_val.txt
    annotation_test.txt
    a/
      word_001.jpg
      ...
    b/
      ...

annotation_train.txt format:
  ./a/word_001.jpg 1        (label is a dictionary index, NOT used)
  (word is embedded IN the filename: e.g. "2_HOTEL_46781.jpg" -> label = "HOTEL")

Usage:
    python train_mjsynth.py --dataset "C:\\MJSynth"
    python train_mjsynth.py --dataset "C:\\MJSynth" --epochs 5 --max-images 100000
    python train_mjsynth.py --test-run   (500 images, 2 epochs)
"""

import os
import re
import io
import sys
import time
import pickle
import argparse
import random

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
MODEL_DIR    = os.path.join(os.path.dirname(__file__), "models")
CRNN_MODEL   = os.path.join(MODEL_DIR, "crnn.pth")
CHARSET_FILE = os.path.join(MODEL_DIR, "crnn_charset.pkl")

IMG_HEIGHT   = 32
IMG_WIDTH    = 128
HIDDEN_SIZE  = 256
NUM_LAYERS   = 2

# ──────────────────────────────────────────────
# DEPENDENCY CHECK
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
            print(f"  pip install {m}")
        sys.exit(1)

check_deps()

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image

# ──────────────────────────────────────────────
# FIND DATASET ROOT
# ──────────────────────────────────────────────
def find_mjsynth_root(base_path):
    """
    MJSynth sometimes extracts into nested folders.
    Walk up to 4 levels to find annotation_train.txt.
    """
    for root, dirs, files in os.walk(base_path):
        if "annotation_train.txt" in files:
            return root
        depth = root.replace(base_path, "").count(os.sep)
        if depth >= 4:
            break
    return None


# ──────────────────────────────────────────────
# PARSE LABEL FROM FILENAME
# ──────────────────────────────────────────────
def label_from_filename(fname):
    """
    MJSynth filenames encode the word:
      "2_Autumn_53773.jpg"  ->  "Autumn"
      "abc_1.jpg"           ->  try full stem
    """
    stem = os.path.splitext(os.path.basename(fname))[0]
    parts = stem.split("_")
    if len(parts) >= 2:
        # Format: [index]_[WORD]_[fontid]  or  [index]_[WORD]
        # Word is always between first and last underscore when 3 parts
        if len(parts) == 3:
            return parts[1]
        elif len(parts) == 2:
            # [index]_[WORD]
            return parts[1] if not parts[1].isdigit() else parts[0]
        else:
            # Take middle parts
            return "_".join(parts[1:-1])
    return stem


def is_valid_label(label):
    """Keep only printable ASCII words, 1-25 chars."""
    if not label or len(label) < 1 or len(label) > 25:
        return False
    # Keep alphanumeric + common punctuation
    if not re.match(r'^[\w\-\.\,\!\?\']+$', label):
        return False
    return True


# ──────────────────────────────────────────────
# DATASET
# ──────────────────────────────────────────────
class MJSynthDataset(Dataset):
    def __init__(self, dataset_root, annotation_file="annotation_train.txt",
                 transform=None, max_images=0):
        self.root      = dataset_root
        self.transform = transform
        self.samples   = []   # list of (abs_image_path, label)
        self.charset   = set()

        ann_path = os.path.join(dataset_root, annotation_file)
        if not os.path.exists(ann_path):
            raise FileNotFoundError(
                f"annotation file not found: {ann_path}\n"
                f"Make sure --dataset points to the folder containing annotation_train.txt"
            )

        self._load(ann_path, max_images)

    def _load(self, ann_path, max_images):
        skipped = 0
        print(f"Reading annotations: {ann_path}")
        with open(ann_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()

        random.shuffle(lines)   # shuffle for better training distribution

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Format: "./path/to/image.jpg 1"  (number at end is dict index, ignore it)
            parts = line.split(" ")
            rel_path = parts[0].lstrip("./").replace("/", os.sep)
            abs_path = os.path.join(self.root, rel_path)

            if not os.path.exists(abs_path):
                skipped += 1
                continue

            label = label_from_filename(rel_path)
            if not is_valid_label(label):
                skipped += 1
                continue

            self.samples.append((abs_path, label))
            self.charset.update(label)

            if max_images and len(self.samples) >= max_images:
                break

        print(f"[OK] {len(self.samples):,} samples loaded  |  {skipped:,} skipped")
        print(f"     Charset: {len(self.charset)} unique characters")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert("L")
        except Exception:
            # Return a blank image on error
            img = Image.new("L", (IMG_WIDTH, IMG_HEIGHT), 128)
        if self.transform:
            img = self.transform(img)
        return img, label


# ──────────────────────────────────────────────
# CRNN MODEL
# ──────────────────────────────────────────────
class CRNN(nn.Module):
    def __init__(self, num_classes, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64,  3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(512, 512, 2), nn.ReLU(),
        )
        self.rnn = nn.LSTM(512, hidden_size, num_layers,
                           bidirectional=True, batch_first=True)
        self.fc  = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        feat = self.cnn(x).squeeze(2).permute(0, 2, 1)
        out, _ = self.rnn(feat)
        return self.fc(out).permute(1, 0, 2)


# ──────────────────────────────────────────────
# LABEL ENCODER (CTC)
# ──────────────────────────────────────────────
class LabelEncoder:
    def __init__(self, charset):
        chars = sorted(charset)
        self.char2idx    = {c: i+1 for i, c in enumerate(chars)}
        self.idx2char    = {i+1: c for i, c in enumerate(chars)}
        self.num_classes = len(chars) + 1

    def encode(self, text):
        return [self.char2idx.get(c, 0) for c in text if c in self.char2idx]

    def decode(self, indices):
        result, prev = [], 0
        for i in indices:
            if i != prev and i != 0:
                result.append(self.idx2char.get(i, "?"))
            prev = i
        return "".join(result)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"char2idx": self.char2idx,
                         "idx2char": self.idx2char,
                         "num_classes": self.num_classes}, f)
        print(f"[SAVED] Charset -> {path}")


def collate_fn(encoder):
    def _col(batch):
        imgs, labels = zip(*batch)
        imgs   = torch.stack(imgs, 0)
        encoded = [torch.tensor(encoder.encode(l), dtype=torch.long) for l in labels]
        lengths = torch.tensor([len(e) for e in encoded], dtype=torch.long)
        targets = torch.cat(encoded)
        return imgs, targets, lengths
    return _col


# ──────────────────────────────────────────────
# TRAINING LOOP
# ──────────────────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    if device.type == "cpu":
        print("[WARN] No GPU detected — training will be slow on CPU")

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Find dataset root
    ds_root = find_mjsynth_root(args.dataset)
    if ds_root is None:
        print(f"[ERROR] Could not find annotation_train.txt inside: {args.dataset}")
        print("  Make sure you extracted mjsynth.tar.gz and set --dataset correctly.")
        return
    print(f"Dataset root found: {ds_root}")

    # Data augmentation for better generalization on real-world images
    if args.augment:
        train_transform = transforms.Compose([
            transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
            transforms.RandomApply([
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2)
            ], p=0.5),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))
            ], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])
    
    val_transform = transforms.Compose([
        transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    # Load train dataset
    print(f"\nLoading MJSynth training set (max={args.max_images or 'ALL'})...")
    train_ds = MJSynthDataset(ds_root, "annotation_train.txt",
                              train_transform, args.max_images)

    # Load val dataset
    print("Loading MJSynth validation set (max=10000)...")
    val_ds = MJSynthDataset(ds_root, "annotation_val.txt",
                            val_transform, max_images=10000)

    if len(train_ds) == 0:
        print("[ERROR] No training images found!")
        return

    # Build charset from BOTH splits
    combined_charset = train_ds.charset | val_ds.charset
    encoder = LabelEncoder(combined_charset)
    print(f"Charset size: {encoder.num_classes} classes")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  collate_fn=collate_fn(encoder),
                              num_workers=0, drop_last=True,
                              pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate_fn(encoder),
                              num_workers=0, drop_last=True,
                              pin_memory=False)

    model = CRNN(encoder.num_classes).to(device)

    # Try to load existing CRNN weights
    if os.path.exists(CRNN_MODEL) and not args.fresh:
        try:
            state = torch.load(CRNN_MODEL, map_location=device,
                               weights_only=False)
            fc_w = state.get("fc.weight")
            if fc_w is not None and fc_w.shape[0] == encoder.num_classes:
                model.load_state_dict(state)
                print(f"[OK] Loaded existing weights from {CRNN_MODEL}")
            else:
                print("[WARN] Existing model charset mismatch — starting fresh")
        except Exception as e:
            print(f"[WARN] Could not load existing model: {e}")

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer  = optim.Adam(model.parameters(), lr=args.lr)
    # ReduceLROnPlateau: auto-reduce LR when val loss stops improving
    scheduler  = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-5, verbose=True
    )

    best_val_loss = float("inf")

    print(f"\nStarting training: {args.epochs} epochs | "
          f"batch={args.batch_size} | lr={args.lr} | "
          f"train={len(train_ds):,} | val={len(val_ds):,}")
    print("=" * 65)

    for epoch in range(1, args.epochs + 1):
        # ── TRAIN ──
        model.train()
        train_loss = 0.0
        t0 = time.time()

        for imgs, targets, target_lengths in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            T, B, _ = out.shape
            log_probs     = out.log_softmax(2)
            input_lengths = torch.full((B,), T, dtype=torch.long)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += loss.item()

        avg_train = train_loss / max(len(train_loader), 1)

        # ── VALIDATE ──
        model.eval()
        val_loss = 0.0
        correct = total = 0

        with torch.no_grad():
            for imgs, targets, target_lengths in val_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                out = model(imgs)
                T, B, _ = out.shape
                log_probs     = out.log_softmax(2)
                input_lengths = torch.full((B,), T, dtype=torch.long)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    val_loss += loss.item()

                preds  = out.argmax(2).permute(1, 0)
                offset = 0
                for i, length in enumerate(target_lengths):
                    pred_text = encoder.decode(preds[i].cpu().tolist())
                    gt_text   = encoder.decode(
                        targets[offset:offset+length].cpu().tolist())
                    if pred_text == gt_text:
                        correct += 1
                    total  += 1
                    offset += length

        avg_val  = val_loss / max(len(val_loader), 1)
        accuracy = 100.0 * correct / max(total, 1)
        elapsed  = time.time() - t0

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train: {avg_train:.4f} | "
              f"Val: {avg_val:.4f} | "
              f"Acc: {accuracy:.1f}% | "
              f"Time: {elapsed:.0f}s")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), CRNN_MODEL)
            encoder.save(CHARSET_FILE)
            print(f"   [SAVED] Best model (val={best_val_loss:.4f})")
        
        # Periodic checkpoint every epoch (so overnight run is never lost)
        ckpt_path = os.path.join(MODEL_DIR, f"crnn_epoch_{epoch}.pth")
        torch.save(model.state_dict(), ckpt_path)
        print(f"   [CHECKPOINT] Saved {ckpt_path}")
        
        # Step scheduler after each epoch
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(avg_val)
        new_lr = optimizer.param_groups[0]['lr']
        if new_lr != current_lr:
            print(f"   [LR] Reduced: {current_lr:.6f} -> {new_lr:.6f}")

    print("\n" + "=" * 65)
    print("[DONE] Training complete!")
    print(f"   Best val loss : {best_val_loss:.4f}")
    print(f"   Model saved   : {CRNN_MODEL}")
    print(f"   Charset saved : {CHARSET_FILE}")
    print("\nYour Digital Footprint Analyzer will now use this model!")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Train CRNN on MJSynth (Synth90k) dataset")
    parser.add_argument("--dataset",    required=False,
                        default=r"C:\Users\LOVE\Downloads\MJSynth",
                        help="Path to extracted MJSynth folder")
    parser.add_argument("--epochs",       type=int,   default=15,
                        help="Number of training epochs (default 15 for overnight)")
    parser.add_argument("--batch-size",   type=int,   default=64,
                        help="Batch size (64 is good for overnight GPU runs)")
    parser.add_argument("--lr",           type=float, default=0.0005,
                        help="Initial learning rate")
    parser.add_argument("--max-images",   type=int,   default=0,
                        help="Limit training images (0 = all ~8.9M)")
    parser.add_argument("--num-workers",  type=int,   default=4,
                        help="DataLoader worker processes (4 recommended)")
    parser.add_argument("--augment",      action="store_true", default=True,
                        help="Apply data augmentation (brightness/blur). On by default.")
    parser.add_argument("--no-augment",   dest="augment", action="store_false",
                        help="Disable data augmentation")
    parser.add_argument("--fresh",        action="store_true",
                        help="Ignore existing model weights")
    parser.add_argument("--test-run",     action="store_true",
                        help="Quick test: 500 images, 2 epochs")
    args = parser.parse_args()

    if args.test_run:
        args.max_images = 500
        args.epochs     = 2
        args.batch_size = 16
        print("[TEST] TEST RUN: 500 images, 2 epochs")

    if not os.path.isdir(args.dataset):
        print(f"[ERROR] Dataset folder not found: {args.dataset}")
        print()
        print("  Download MJSynth (~9 GB) from:")
        print("  https://www.robots.ox.ac.uk/~vgg/data/text/mjsynth.tar.gz")
        print()
        print("  Then extract it and run:")
        print(f'  python train_mjsynth.py --dataset "C:\\Path\\To\\MJSynth"')
        return

    train(args)


if __name__ == "__main__":
    main()
