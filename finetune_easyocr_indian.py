"""
EasyOCR Fine-tuning on Indian ID Card Text
==========================================
This script:
1. Generates 2000+ synthetic word images from Indian ID card patterns
   (Aadhar numbers, PAN, names, DOBs, addresses, colleges, roll numbers)
2. Trains EasyOCR's CRNN recognition model on them  
3. Saves the fine-tuned model weights for use in easyocr_integration.py

Run:
    python finetune_easyocr_indian.py

Output:
    easyocr_finetuned/best_accuracy.pth  <- use this in EasyOCR
"""

import os, sys, math, random, string, pickle, time, warnings
warnings.filterwarnings("ignore")

import cv2
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — SYNTHETIC INDIAN ID CARD WORD IMAGE GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

# Indian first and last names commonly appearing on ID cards
FIRST_NAMES = [
    "ARJUN","PRIYA","RAHUL","ANANYA","VIJAY","SNEHA","AMIT","DIVYA",
    "ROHIT","POOJA","SURESH","LAKSHMI","RAJESH","MEENA","KRISHNA","SUNITA",
    "DEEPAK","KAVITHA","SANJAY","REKHA","ARUN","GEETHA","VINOD","USHA",
    "MANOJ","SHALINI","PRAKASH","INDIRA","GANESH","SARITHA","RAVI","ANITHA",
    "SUNIL","BINDU","ASHOK","ASHA","MOHAN","NISHA","NARESH","SWATHI",
    "VENKAT","LALITHA","DINESH","RADHA","KIRAN","PADMA","HARISH","VANI",
    "RAMESH","SARITA","SATISH","KAVYA","VIVEK","JYOTHI","NAVEEN","SHOBHA",
    "NIKHIL","RANI","AKHIL","SMITHA","AAKASH","JAYA","ABHISHEK","GIRIJA",
    "ARVIND","HEMA","PRANAV","CHITRA","SIDDHARTH","VASUDHA","TARUN","ANJALI",
    "GIRISH","LATHA","MADHU","VIMALA","SURESH","SARALA","RAJU","SHARADA",
]
LAST_NAMES = [
    "SHARMA","PATEL","NAIR","REDDY","KUMAR","SINGH","MENON","IYER",
    "PILLAI","VERMA","GUPTA","JOSHI","MISHRA","PANDEY","CHAUDHARY","KAPOOR",
    "MEHTA","SHAH","YADAV","AGARWAL","BOSE","CHATTERJEE","DAS","GHOSH",
    "MUKHERJEE","SEN","RAO","KRISHNAMURTHY","SWAMY","VARMA","NAIDU","BABU",
    "RAJAN","UNNI","KUTTY","NAMBOOTHIRI","THAMPI","MOHAN","KRISHNAN","NAMBIAR",
]

STATES = [
    "KERALA","KARNATAKA","TAMIL NADU","ANDHRA PRADESH","TELANGANA",
    "MAHARASHTRA","GUJARAT","RAJASTHAN","UTTAR PRADESH","MADHYA PRADESH",
    "WEST BENGAL","ODISHA","BIHAR","PUNJAB","HARYANA","HIMACHAL PRADESH",
    "DELHI","GOA","ASSAM","JHARKHAND","UTTARAKHAND","CHHATTISGARH",
]

CITIES = [
    "THRISSUR","KOCHI","KOZHIKODE","THIRUVANANTHAPURAM","KANNUR","PALAKKAD",
    "BANGALORE","MYSORE","MANGALORE","HUBLI","DHARWAD","BELAGAVI",
    "MUMBAI","PUNE","NAGPUR","NASHIK","AURANGABAD","THANE",
    "CHENNAI","COIMBATORE","MADURAI","SALEM","TRICHY","VELLORE",
    "HYDERABAD","WARANGAL","VIJAYAWADA","VISAKHAPATNAM","GUNTUR","NELLORE",
    "DELHI","NOIDA","GURUGRAM","FARIDABAD","GHAZIABAD","MEERUT",
    "KOLKATA","HOWRAH","DURGAPUR","ASANSOL","SILIGURI","BARDHAMAN",
    "JAIPUR","JODHPUR","UDAIPUR","AJMER","KOTA","BIKANER",
    "AHMEDABAD","SURAT","VADODARA","RAJKOT","BHAVNAGAR","GANDHINAGAR",
]

STREETS = [
    "MG ROAD","NEHRU NAGAR","GANDHI STREET","ANNA SALAI","RAJAJI ROAD",
    "MARKET ROAD","CHURCH STREET","STADIUM ROAD","COLLEGE ROAD","MAIN STREET",
    "PALAYAM","KARAMANA","THAMPANOOR","VELLAYAMBALAM","KESAVADASAPURAM",
    "JAWAHAR NAGAR","SHASTRI NAGAR","INDIRA NAGAR","PATEL NAGAR","GANDHI NAGAR",
    "KRISHNA COLONY","LAKSHMI NAGAR","SARASWATI NAGAR","VIJAYA NAGAR","SHANTI NAGAR",
]

COLLEGES = [
    "COLLEGE OF ENGINEERING TRIVANDRUM",
    "NSS COLLEGE OF ENGINEERING",
    "GOVERNMENT ENGINEERING COLLEGE THRISSUR",
    "MODEL ENGINEERING COLLEGE",
    "RV COLLEGE OF ENGINEERING",
    "BMS COLLEGE OF ENGINEERING",
    "NITK SURATHKAL",
    "NIT CALICUT",
    "IIT BOMBAY","IIT MADRAS","IIT DELHI","IIT KHARAGPUR","IIT ROORKEE",
    "ANNA UNIVERSITY","VTU BELGAUM","KTU TRIVANDRUM",
    "UNIVERSITY OF KERALA","CALICUT UNIVERSITY","MANGALORE UNIVERSITY",
    "SREC COIMBATORE","PSG COLLEGE OF TECHNOLOGY","CIT COIMBATORE",
]

DEGREES = [
    "B.TECH CSE","B.TECH ECE","B.TECH EEE","B.TECH MECH","B.TECH CIVIL",
    "B.E COMPUTER SCIENCE","B.E ELECTRONICS","B.E MECHANICAL",
    "BCA","MCA","B.SC COMPUTER SCIENCE","M.TECH CSE","M.TECH ECE",
    "MBA","B.COM","B.A","M.SC","PHD","DIPLOMA",
]

GOVT_LABELS = [
    "GOVERNMENT OF INDIA","UNIQUE IDENTIFICATION AUTHORITY OF INDIA",
    "ELECTION COMMISSION OF INDIA","INCOME TAX DEPARTMENT",
    "MINISTRY OF ROAD TRANSPORT","TRANSPORT DEPARTMENT",
    "DATE OF BIRTH","FATHER NAME","MOTHER NAME","ADDRESS","GENDER",
    "MALE","FEMALE","VALID TILL","EXPIRY DATE","ISSUE DATE",
    "AADHAR","AADHAAR","PAN CARD","VOTER ID","DRIVING LICENCE",
    "APPROVED BY AICTE","AFFILIATED TO","ROLL NO","REG NO",
]


def random_aadhar():
    """Generate a random Aadhar-format number: XXXX XXXX XXXX"""
    d = [random.randint(0,9) for _ in range(12)]
    return f"{d[0]:d}{d[1]:d}{d[2]:d}{d[3]:d} {d[4]:d}{d[5]:d}{d[6]:d}{d[7]:d} {d[8]:d}{d[9]:d}{d[10]:d}{d[11]:d}"

def random_pan():
    """PAN: ABCDE1234F"""
    letters = string.ascii_uppercase
    return f"{''.join(random.choices(letters,k=5))}{''.join(random.choices(string.digits,k=4))}{random.choice(letters)}"

def random_dob():
    """DOB: DD/MM/YYYY"""
    d = random.randint(1,28)
    m = random.randint(1,12)
    y = random.randint(1960,2005)
    return f"{d:02d}/{m:02d}/{y}"

def random_phone():
    """Mobile number"""
    prefix = random.choice(["6","7","8","9"])
    return prefix + "".join(random.choices(string.digits, k=9))

def random_pin():
    """6-digit PIN code"""
    return str(random.randint(600000, 799999))

def random_name():
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"

def random_address():
    n = random.randint(1, 200)
    street = random.choice(STREETS)
    city   = random.choice(CITIES)
    state  = random.choice(STATES)
    pin    = random_pin()
    choices = [
        f"{n} {street}",
        f"{city} {pin}",
        f"NEAR {street} {city}",
        f"{n}/{random.randint(1,50)} {street}",
        f"PO BOX {random.randint(100,999)} {city}",
        state,
        city,
    ]
    return random.choice(choices)

def random_roll_no():
    yr = random.randint(18,24)
    dept = random.choice(["CS","EC","EE","ME","CE","IT","BT"])
    n = random.randint(1,99)
    return f"{yr}{dept}{n:03d}"


def generate_word_texts(n=2500):
    """
    Generate a diverse list of text strings found on Indian ID cards.
    Returns list of strings.
    """
    texts = []
    generators = [
        # Aadhar / numbers
        lambda: random_aadhar(),
        lambda: random_pan(),
        lambda: random_dob(),
        lambda: random_phone(),
        lambda: random_pin(),
        lambda: str(random.randint(1000000000000, 9999999999999)),   # 13-digit member id
        # Names
        lambda: random_name(),
        lambda: random.choice(FIRST_NAMES),
        lambda: random.choice(LAST_NAMES),
        lambda: f"S/O {random_name()}",
        lambda: f"D/O {random_name()}",
        lambda: f"W/O {random_name()}",
        # Address
        lambda: random_address(),
        lambda: random.choice(CITIES),
        lambda: random.choice(STATES),
        lambda: f"PIN {random_pin()}",
        # Academic
        lambda: random.choice(COLLEGES),
        lambda: random.choice(DEGREES),
        lambda: f"ROLL NO {random_roll_no()}",
        lambda: f"REG NO {random_roll_no()}",
        lambda: f"BATCH {random.randint(2018,2024)}-{random.randint(2022,2028)}",
        # Government labels
        lambda: random.choice(GOVT_LABELS),
        # Mixed short tokens often seen
        lambda: f"DOB {random_dob()}",
        lambda: f"EXP {random_dob()}",
        lambda: f"VID {random_aadhar()}",
        lambda: random.choice(["MALE","FEMALE","M","F"]),
        lambda: f"AGE {random.randint(18,70)}",
        lambda: f"{random.randint(1,999)}/{random.randint(1,50)}",
    ]

    for _ in range(n):
        fn = random.choice(generators)
        try:
            t = fn().strip()
            if t:
                texts.append(t)
        except Exception:
            pass

    # Remove very long or empty entries
    texts = [t for t in texts if 1 <= len(t) <= 60]
    random.shuffle(texts)
    return texts


# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — RENDER WORD IMAGES (text → image pairs for CRNN)
# ─────────────────────────────────────────────────────────────────────────────

def render_word_image(text, img_h=32, img_w=320):
    """
    Renders a text string as a grayscale word image suitable for CRNN input.
    Uses PIL for better font control, falls back to OpenCV putText.
    Returns numpy array (H, W) uint8.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
        # Create base image
        bg = random.randint(200, 255)
        fg = random.randint(0, 60)

        img = Image.new("L", (img_w, img_h), bg)
        draw = ImageDraw.Draw(img)

        # Try to load a system font; fall back to default
        font = None
        font_size = random.randint(14, 22)
        for font_path in [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
            "C:/Windows/Fonts/times.ttf",
            "C:/Windows/Fonts/cour.ttf",
            "C:/Windows/Fonts/consola.ttf",
            "C:/Windows/Fonts/verdana.ttf",
        ]:
            if os.path.exists(font_path):
                try:
                    font = ImageFont.truetype(font_path, font_size)
                    break
                except Exception:
                    pass

        if font is None:
            font = ImageFont.load_default()

        # Draw text
        draw.text((2, (img_h - font_size) // 2), text, fill=fg, font=font)

        # Data augmentation: slight rotation, noise, blur
        arr = np.array(img, dtype=np.uint8)

        # Random Gaussian noise
        if random.random() < 0.4:
            noise = np.random.randint(-15, 15, arr.shape, dtype=np.int16)
            arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Random slight blur
        if random.random() < 0.3:
            ksize = random.choice([3, 3, 5])
            arr = cv2.GaussianBlur(arr, (ksize, 1), 0)

        return arr

    except Exception:
        # Ultra-simple fallback using OpenCV only
        bg = random.randint(200, 255)
        fg = random.randint(0, 60)
        arr = np.full((img_h, img_w), bg, dtype=np.uint8)
        font_scale = 0.5
        cv2.putText(arr, text[:40], (2, img_h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    int(fg), 1, cv2.LINE_AA)
        return arr


def build_word_image_dataset(out_dir="indian_id_crops", n_samples=2500):
    """
    Generate (image, label) pairs and save them.
    Returns list of (image_path, label_text).
    """
    os.makedirs(out_dir, exist_ok=True)
    texts = generate_word_texts(n_samples)
    pairs = []

    print(f"  Rendering {len(texts)} word images...")
    for i, text in enumerate(texts):
        arr = render_word_image(text)
        fname = f"word_{i:05d}.jpg"
        fpath = os.path.join(out_dir, fname)
        cv2.imwrite(fpath, arr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        pairs.append((fpath, text))
        if (i+1) % 500 == 0:
            print(f"    {i+1}/{len(texts)} done")

    # Save labels file
    labels_path = os.path.join(out_dir, "labels.txt")
    with open(labels_path, "w", encoding="utf-8") as f:
        for fpath, text in pairs:
            fname = os.path.basename(fpath)
            f.write(f"{fname}\t{text}\n")

    print(f"  Saved {len(pairs)} samples to {out_dir}/")
    print(f"  Labels: {labels_path}")
    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# PART 3 — TRAIN CRNN (EasyOCR's recognition backbone)
# ─────────────────────────────────────────────────────────────────────────────

def train_crnn(pairs, out_dir="easyocr_finetuned", epochs=20, batch_size=32, lr=1e-3):
    """
    Fine-tune EasyOCR-compatible CRNN on Indian ID card word images.
    """
    print("\n" + "="*65)
    print("  TRAINING CRNN (EasyOCR recognition backbone)")
    print("="*65)

    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import Dataset, DataLoader
    except ImportError:
        print("ERROR: PyTorch not installed. Run: pip install torch")
        return False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # ── Build charset ─────────────────────────────────────────────────────────
    all_texts  = [t for _, t in pairs]
    all_chars  = sorted(set("".join(all_texts).upper()))
    # EasyOCR character set (base + Indian ID card extras)
    base_chars = list(string.ascii_uppercase + string.digits + " /-.")
    charset    = sorted(set(all_chars) | set(base_chars))
    char2idx   = {c: i+1 for i, c in enumerate(charset)}   # 0 = CTC blank
    idx2char   = {i+1: c for i, c in enumerate(charset)}
    nclass     = len(charset) + 1
    print(f"  Charset size: {nclass} (including blank)")
    print(f"  Training samples: {len(pairs)}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    IMG_H = 32
    IMG_W = 320

    class WordDataset(Dataset):
        def __init__(self, pairs, char2idx):
            self.pairs    = pairs
            self.char2idx = char2idx

        def __len__(self):
            return len(self.pairs)

        def __getitem__(self, idx):
            path, text = self.pairs[idx]
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.full((IMG_H, IMG_W), 240, dtype=np.uint8)

            # Resize keeping aspect ratio, pad to IMG_W
            h, w = img.shape
            new_w = min(int(w * IMG_H / max(h,1)), IMG_W * 2)
            new_w = max(new_w, 4)
            img   = cv2.resize(img, (new_w, IMG_H))
            if new_w < IMG_W:
                pad = np.full((IMG_H, IMG_W - new_w), 240, dtype=np.uint8)
                img = np.hstack([img, pad])
            else:
                img = img[:, :IMG_W]

            img_t = torch.tensor(img / 255.0, dtype=torch.float32).unsqueeze(0)

            label_str = text.upper()
            label_enc = [self.char2idx[c] for c in label_str if c in self.char2idx]
            return img_t, label_enc, label_str

    def collate_fn(batch):
        imgs, label_encs, label_strs = zip(*batch)
        imgs    = torch.stack(imgs)
        lengths = torch.tensor([len(l) for l in label_encs], dtype=torch.long)
        targets = torch.tensor([c for l in label_encs for c in l], dtype=torch.long)
        return imgs, targets, lengths, list(label_strs)

    random.shuffle(pairs)
    split      = int(len(pairs) * 0.9)
    train_set  = WordDataset(pairs[:split],  char2idx)
    val_set    = WordDataset(pairs[split:],   char2idx)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, drop_last=True,  num_workers=0)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False,
                              collate_fn=collate_fn, drop_last=False, num_workers=0)

    # ── CRNN Model (EasyOCR-compatible architecture) ──────────────────────────
    class BidirectionalLSTM(nn.Module):
        def __init__(self, input_size, hidden_size, output_size):
            super().__init__()
            self.rnn = nn.LSTM(input_size, hidden_size, bidirectional=True, batch_first=False)
            self.fc  = nn.Linear(hidden_size * 2, output_size)
        def forward(self, x):
            out, _ = self.rnn(x)
            T, B, H = out.shape
            return self.fc(out.reshape(T*B, H)).reshape(T, B, -1)

    class CRNN(nn.Module):
        def __init__(self, imgH, nc, nclass, nh):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(nc, 64, 3, 1, 1),  nn.ReLU(True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
                nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True),
                nn.MaxPool2d((2,2), (2,1), (0,1)),
                nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
                nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True),
                nn.MaxPool2d((2,2), (2,1), (0,1)),
                nn.Conv2d(512, 512, 2, 1, 0), nn.BatchNorm2d(512), nn.ReLU(True),
            )
            self.rnn = nn.Sequential(
                BidirectionalLSTM(512, nh, nh),
                BidirectionalLSTM(nh, nh, nclass),
            )
        def forward(self, x):
            feat = self.cnn(x)          # (B, C, 1, W')
            feat = feat.squeeze(2)      # (B, C, W')
            feat = feat.permute(2,0,1)  # (W', B, C)
            return self.rnn(feat)       # (T, B, nclass)

    model = CRNN(imgH=IMG_H, nc=1, nclass=nclass, nh=256).to(device)

    # Try loading EasyOCR's own pre-trained weights for fine-tuning
    import easyocr
    easyocr_model_dir = os.path.join(os.path.expanduser("~"), ".EasyOCR", "model")
    easyocr_weights   = os.path.join(easyocr_model_dir, "english_g2.pth")
    if os.path.exists(easyocr_weights):
        try:
            state = torch.load(easyocr_weights, map_location=device)
            model.load_state_dict(state, strict=False)
            print(f"  Fine-tuning from EasyOCR weights: {easyocr_weights}")
        except Exception as e:
            print(f"  Could not load EasyOCR weights ({e}); training from scratch")
    else:
        print(f"  EasyOCR weights not found at {easyocr_weights}; run EasyOCR once first")
        print("  Training from scratch...")

    # ── Training ─────────────────────────────────────────────────────────────
    criterion = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    os.makedirs(out_dir, exist_ok=True)
    best_loss = float("inf")
    best_path = os.path.join(out_dir, "best_accuracy.pth")

    print(f"\n  Epochs: {epochs} | Batch: {batch_size} | LR: {lr}\n")

    for epoch in range(1, epochs + 1):
        # --- train ---
        model.train()
        t_loss, t_batches = 0.0, 0
        for imgs, targets, lengths, _ in train_loader:
            imgs    = imgs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            T, B, _ = preds.shape
            input_lengths = torch.full((B,), T, dtype=torch.long, device=device)
            loss = criterion(preds.log_softmax(2), targets, input_lengths, lengths.to(device))
            if not (torch.isnan(loss) or torch.isinf(loss)):
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                t_loss   += loss.item()
                t_batches += 1
        scheduler.step()
        avg_train = t_loss / max(t_batches, 1)

        # --- validate ---
        model.eval()
        v_loss, v_batches = 0.0, 0
        with torch.no_grad():
            for imgs, targets, lengths, _ in val_loader:
                imgs    = imgs.to(device)
                targets = targets.to(device)
                preds   = model(imgs)
                T, B, _ = preds.shape
                input_lengths = torch.full((B,), T, dtype=torch.long, device=device)
                loss = criterion(preds.log_softmax(2), targets, input_lengths, lengths.to(device))
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    v_loss   += loss.item()
                    v_batches += 1
        avg_val = v_loss / max(v_batches, 1)

        saved = ""
        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), best_path)
            saved = "  ** saved **"

        print(f"  Epoch [{epoch:2d}/{epochs}]  train={avg_train:.4f}  val={avg_val:.4f}{saved}")

    # Save charset
    charset_path = os.path.join(out_dir, "charset.pkl")
    with open(charset_path, "wb") as f:
        pickle.dump({"charset": charset, "char2idx": char2idx, "idx2char": idx2char}, f)

    print(f"\n  Best model : {best_path} (val_loss={best_loss:.4f})")
    print(f"  Charset    : {charset_path}")
    return best_path, charset_path


# ─────────────────────────────────────────────────────────────────────────────
# PART 4 — PATCH easyocr_integration.py to USE THE FINETUNED MODEL
# ─────────────────────────────────────────────────────────────────────────────

def update_easyocr_integration(model_path, charset_path):
    """
    Copy the finetuned weights into EasyOCR's model directory
    so it picks them up automatically.
    """
    import shutil
    easyocr_model_dir = os.path.join(os.path.expanduser("~"), ".EasyOCR", "model")
    os.makedirs(easyocr_model_dir, exist_ok=True)

    dest = os.path.join(easyocr_model_dir, "indian_id_finetuned.pth")
    shutil.copy2(model_path, dest)
    print(f"\n  Copied fine-tuned weights -> {dest}")
    print("  To use this in EasyOCR, initialize with:")
    print(f"    reader = easyocr.Reader(['en'], recog_network='indian_id_finetuned')")
    print("  (requires EasyOCR >= 1.6)")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  EasyOCR FINE-TUNING — Indian ID Card Text")
    print("=" * 65)

    t0 = time.time()

    # Step 1: Generate dataset
    print("\n[1/3] Generating synthetic Indian ID card word images...")
    pairs = build_word_image_dataset(out_dir="indian_id_crops", n_samples=2500)

    # Step 2: Train CRNN
    print("\n[2/3] Training CRNN recognition model...")
    result = train_crnn(
        pairs,
        out_dir="easyocr_finetuned",
        epochs=20,
        batch_size=32,
        lr=1e-3,
    )

    if result:
        model_path, charset_path = result

        # Step 3: Install weights
        print("\n[3/3] Installing fine-tuned weights...")
        try:
            update_easyocr_integration(model_path, charset_path)
        except Exception as e:
            print(f"  Could not auto-install weights: {e}")
            print(f"  Manually copy {model_path} to ~/.EasyOCR/model/")

        elapsed = time.time() - t0
        print("\n" + "="*65)
        print("  FINE-TUNING COMPLETE!")
        print("="*65)
        print(f"  Total time : {elapsed/60:.1f} min")
        print(f"  Model saved: {model_path}")
        print(f"  Charset    : {charset_path}")
        print("\n  The easyocr_integration.py will automatically use")
        print("  the finetuned model when it is present.")
        print("="*65)
    else:
        print("\nERROR: Training failed. Check the error messages above.")
        sys.exit(1)
