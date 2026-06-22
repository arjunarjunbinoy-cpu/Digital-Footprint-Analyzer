# ICDAR 2015 Training Guide

## 📂 Step 1 — Check Your ICDAR Folder

Your ICDAR 2015 folder should look like this:

```
YourICDAR2015Folder\
│
├── ch4_training_images\          ← 1000 scene-text images
│   ├── img_1.jpg
│   ├── img_2.jpg
│   └── ... img_1000.jpg
│
└── ch4_training_localization_transcription_gt\   ← ground truth
    ├── gt_img_1.txt
    ├── gt_img_2.txt
    └── ... gt_img_1000.txt
```

Each `gt_img_X.txt` line looks like:
```
x1,y1,x2,y2,x3,y3,x4,y4,WORD_TEXT
```
`###` means illegible — these are automatically skipped.

---

## ⚡ Step 2 — Run the Trainer

Open PowerShell in your project folder:

```powershell
cd "C:\Users\LOVE\Downloads\New folder (2)"
```

### Option A — Full CRNN Training (Recommended)
Crops real ICDAR images into word regions and trains CRNN:
```powershell
python icdar2015_trainer.py --icdar "C:\Users\LOVE\Downloads\ICDAR2015" --train-crnn
```

### Option B — Extract Texts Only (Fast, no GPU needed)
Saves all ICDAR words to `icdar_texts.txt`, then trains:
```powershell
python icdar2015_trainer.py --icdar "C:\Users\LOVE\Downloads\ICDAR2015" --save-text-only
python train_all_models.py --file icdar_texts.txt --skip-paddle
```

### Option C — Full Training (CRNN + Toxic Detector)
```powershell
python icdar2015_trainer.py --icdar "C:\Users\LOVE\Downloads\ICDAR2015" --train-crnn --train-toxic --epochs 20
```

---

## ⚙️ All Command Options

| Flag | Default | Description |
|------|---------|-------------|
| `--icdar` | *(required)* | Path to your ICDAR 2015 root folder |
| `--train-crnn` | off | Train CRNN on real ICDAR images |
| `--train-toxic` | off | Refresh toxic detector with ICDAR texts |
| `--save-text-only` | off | Extract texts only, skip training |
| `--epochs` | 15 | Number of training epochs |
| `--batch-size` | 16 | Images per batch |
| `--lr` | 0.001 | Learning rate |
| `--max-images` | 0 (all) | Limit to N images (for testing) |

---

## ✅ What Gets Saved

| File | What it is |
|------|------------|
| `models/crnn.pth` | Trained CRNN OCR model |
| `models/crnn_charset.pkl` | Character set for decoding |
| `icdar_texts.txt` | All ICDAR words as plain text |
| `icdar_crops/` | Cropped word images (32px height) |

---

## 🐛 Troubleshooting

### "❌ GT folder NOT FOUND"
Your folder structure is different. Tell the script exact paths:
```powershell
# Check what's inside your ICDAR folder:
dir "C:\Users\LOVE\Downloads\ICDAR2015"
```

### "⚠️ No GPU detected — training on CPU"
CPU training works but is very slow. To use **Google Colab (free GPU)**:
1. Upload your ICDAR folder to Google Drive
2. Run the script on Colab with T4 GPU

### "❌ torch not found"
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Training too slow on CPU — quick test run:
```powershell
python icdar2015_trainer.py --icdar "C:\..." --train-crnn --max-images 50 --epochs 3
```

---

## 🎯 Expected Results

| Dataset | Word Images | Expected Accuracy |
|---------|------------|-------------------|
| ICDAR 2015 (full) | ~15,000 words | 70-85% |
| ICDAR 2015 + existing CRNN weights | ~15,000 words | **85-92%** |
| CPU training time (15 epochs) | ~15K images | 30-90 minutes |
| GPU training time (15 epochs) | ~15K images | 5-15 minutes |
