"""
BERT NER Fine-tuning for Indian PII Detection
=============================================
Fine-tunes bert-base-uncased as a token classifier (NER) on
synthetic Indian ID card / personal document sentences.

Entity labels (BIO scheme):
  B-NAME / I-NAME       — person names
  B-AADHAR / I-AADHAR   — Aadhar numbers
  B-PAN / I-PAN         — PAN card numbers
  B-PHONE / I-PHONE     — mobile/phone numbers
  B-EMAIL / I-EMAIL     — email addresses
  B-DOB / I-DOB         — dates of birth
  B-ADDRESS / I-ADDRESS  — address tokens
  B-ORG / I-ORG         — organization / college names
  O                     — outside (no entity)

Run:
    python train_bert_ner.py

Output:
    bert_ner_model/   ← fine-tuned model directory
"""

import os, sys, random, json, warnings, time, string
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — SYNTHETIC SENTENCE GENERATOR WITH BIO TAGS
# ─────────────────────────────────────────────────────────────────────────────

FIRST_NAMES = [
    "ARJUN","PRIYA","RAHUL","ANANYA","VIJAY","SNEHA","AMIT","DIVYA",
    "ROHIT","POOJA","SURESH","LAKSHMI","RAJESH","MEENA","KRISHNA","SUNITA",
    "DEEPAK","KAVITHA","SANJAY","REKHA","ARUN","GEETHA","VINOD","USHA",
    "MANOJ","SHALINI","PRAKASH","INDIRA","GANESH","SARITHA","RAVI","ANITHA",
    "SUNIL","BINDU","ASHOK","ASHA","MOHAN","NISHA","NARESH","SWATHI",
]
LAST_NAMES = [
    "SHARMA","PATEL","NAIR","REDDY","KUMAR","SINGH","MENON","IYER",
    "PILLAI","VERMA","GUPTA","JOSHI","MISHRA","PANDEY","CHAUDHARY","KAPOOR",
    "MEHTA","SHAH","YADAV","AGARWAL","BOSE","CHATTERJEE","DAS","GHOSH",
]
CITIES = [
    "Thrissur","Kochi","Bangalore","Chennai","Hyderabad","Mumbai",
    "Delhi","Kolkata","Pune","Jaipur","Ahmedabad","Surat","Nagpur",
    "Coimbatore","Madurai","Visakhapatnam","Vijayawada","Warangal",
]
STATES = [
    "Kerala","Karnataka","Tamil Nadu","Andhra Pradesh","Telangana",
    "Maharashtra","Gujarat","Rajasthan","Uttar Pradesh","West Bengal",
    "Delhi","Bihar","Punjab","Haryana","Odisha","Jharkhand",
]
STREETS = [
    "MG Road","Nehru Nagar","Gandhi Street","Anna Salai","Market Road",
    "Church Street","Stadium Road","College Road","Main Street","Park Avenue",
    "Rajaji Road","Jawahar Nagar","Shastri Nagar","Indira Nagar","Patel Colony",
]
ORGS = [
    "College of Engineering Trivandrum",
    "NSS College of Engineering",
    "Government Engineering College Thrissur",
    "Model Engineering College",
    "RV College of Engineering",
    "BMS College of Engineering",
    "NITK Surathkal","NIT Calicut","IIT Bombay","IIT Madras",
    "Anna University","VTU Belgaum","KTU Trivandrum",
    "University of Kerala","Calicut University","Mangalore University",
    "Infosys","Wipro","TCS","HCL Technologies","Tech Mahindra",
    "ISRO Bangalore","DRDO Hyderabad","BARC Mumbai",
]


def rnd_name():
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"

def rnd_aadhar():
    d = [random.randint(0,9) for _ in range(12)]
    return f"{''.join(map(str,d[:4]))} {''.join(map(str,d[4:8]))} {''.join(map(str,d[8:]))}"

def rnd_pan():
    L = string.ascii_uppercase
    return f"{''.join(random.choices(L,k=5))}{''.join(random.choices(string.digits,k=4))}{random.choice(L)}"

def rnd_phone():
    return f"{random.choice(['6','7','8','9'])}{''.join(random.choices(string.digits,k=9))}"

def rnd_dob():
    return f"{random.randint(1,28):02d}/{random.randint(1,12):02d}/{random.randint(1960,2005)}"

def rnd_email(name):
    user = name.lower().replace(" ",".")
    domain = random.choice(["gmail.com","yahoo.com","hotmail.com","college.edu","outlook.com"])
    return f"{user}{random.randint(1,999)}@{domain}"

def rnd_address():
    n    = random.randint(1,200)
    st   = random.choice(STREETS)
    city = random.choice(CITIES)
    st_  = random.choice(STATES)
    pin  = random.randint(600000,799999)
    return f"{n} {st}, {city}, {st_} - {pin}"

def rnd_org():
    return random.choice(ORGS)


# ── BIO tag helpers ───────────────────────────────────────────────────────────

def bio_tokens(text, label):
    """
    Tokenise text by whitespace and tag with BIO labels.
    Returns list of (word, tag) tuples.
    """
    words = text.split()
    if not words:
        return []
    tags = [f"B-{label}"] + [f"I-{label}"] * (len(words)-1)
    return list(zip(words, tags))

def make_sentence():
    """
    Randomly pick a sentence template and fill it with synthetic PII.
    Returns list of (word, tag) tuples for the whole sentence.
    """
    name    = rnd_name()
    aadhar  = rnd_aadhar()
    pan     = rnd_pan()
    phone   = rnd_phone()
    email   = rnd_email(name)
    dob     = rnd_dob()
    address = rnd_address()
    org     = rnd_org()

    def O(text):
        return [(w, "O") for w in text.split()]

    templates = [

        # Aadhar-only sentences
        lambda: O("Aadhar number") + bio_tokens(aadhar, "AADHAR") + O("was found in this image"),
        lambda: O("The Aadhar card belongs to") + bio_tokens(name, "NAME") + O("with UID") + bio_tokens(aadhar, "AADHAR"),
        lambda: bio_tokens(name, "NAME") + O("Aadhar:") + bio_tokens(aadhar, "AADHAR"),
        lambda: O("UID") + bio_tokens(aadhar, "AADHAR") + O("issued to") + bio_tokens(name, "NAME"),
        lambda: O("Unique ID") + bio_tokens(aadhar, "AADHAR") + O("Date of Birth") + bio_tokens(dob, "DOB"),

        # PAN sentences
        lambda: O("PAN") + bio_tokens(pan, "PAN") + O("belongs to") + bio_tokens(name, "NAME"),
        lambda: bio_tokens(name, "NAME") + O("PAN card number") + bio_tokens(pan, "PAN"),
        lambda: O("Income Tax Department PAN") + bio_tokens(pan, "PAN") + O("holder") + bio_tokens(name, "NAME"),

        # Phone sentences
        lambda: O("Contact") + bio_tokens(phone, "PHONE") + O("for more information"),
        lambda: bio_tokens(name, "NAME") + O("mobile") + bio_tokens(phone, "PHONE"),
        lambda: O("Call") + bio_tokens(phone, "PHONE") + O("or email") + bio_tokens(email, "EMAIL"),
        lambda: O("Phone") + bio_tokens(phone, "PHONE") + O("Email") + bio_tokens(email, "EMAIL"),

        # Email sentences
        lambda: O("Email address") + bio_tokens(email, "EMAIL") + O("detected"),
        lambda: bio_tokens(name, "NAME") + O("email:") + bio_tokens(email, "EMAIL"),

        # DOB sentences
        lambda: O("Date of Birth") + bio_tokens(dob, "DOB") + O("of") + bio_tokens(name, "NAME"),
        lambda: bio_tokens(name, "NAME") + O("born on") + bio_tokens(dob, "DOB"),
        lambda: O("DOB:") + bio_tokens(dob, "DOB") + O("Name:") + bio_tokens(name, "NAME"),

        # Address sentences
        lambda: O("Address:") + bio_tokens(address, "ADDRESS"),
        lambda: bio_tokens(name, "NAME") + O("lives at") + bio_tokens(address, "ADDRESS"),
        lambda: O("Permanent address of") + bio_tokens(name, "NAME") + O("is") + bio_tokens(address, "ADDRESS"),
        lambda: O("Residential address") + bio_tokens(address, "ADDRESS") + O("Phone") + bio_tokens(phone, "PHONE"),

        # Org sentences
        lambda: O("Student of") + bio_tokens(org, "ORG"),
        lambda: bio_tokens(name, "NAME") + O("is enrolled in") + bio_tokens(org, "ORG"),
        lambda: O("Issued by") + bio_tokens(org, "ORG") + O("to") + bio_tokens(name, "NAME"),
        lambda: O("Employee of") + bio_tokens(org, "ORG") + O("ID card"),

        # Mixed / complex
        lambda: (O("Name:") + bio_tokens(name, "NAME") +
                 O("Aadhar:") + bio_tokens(aadhar, "AADHAR") +
                 O("DOB:") + bio_tokens(dob, "DOB")),

        lambda: (bio_tokens(name, "NAME") +
                 O("PAN:") + bio_tokens(pan, "PAN") +
                 O("Phone:") + bio_tokens(phone, "PHONE")),

        lambda: (O("Student") + bio_tokens(name, "NAME") +
                 O("Roll No of") + bio_tokens(org, "ORG") +
                 O("Email") + bio_tokens(email, "EMAIL")),

        lambda: (O("Cardholder") + bio_tokens(name, "NAME") +
                 O("Address") + bio_tokens(address, "ADDRESS") +
                 O("Phone") + bio_tokens(phone, "PHONE")),

        # Plain sentences with just a name
        lambda: O("This ID card belongs to") + bio_tokens(name, "NAME"),
        lambda: bio_tokens(name, "NAME") + O("is the registered account holder"),
        lambda: O("Name of applicant") + bio_tokens(name, "NAME"),

    ]

    fn = random.choice(templates)
    return fn()


def generate_dataset(n=3000):
    """Generate n (word, tag) sentences."""
    sentences = []
    for _ in range(n):
        tokens = make_sentence()
        if tokens:
            sentences.append(tokens)
    return sentences


# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — BERT NER FINE-TUNING
# ─────────────────────────────────────────────────────────────────────────────

LABEL_LIST = [
    "O",
    "B-NAME","I-NAME",
    "B-AADHAR","I-AADHAR",
    "B-PAN","I-PAN",
    "B-PHONE","I-PHONE",
    "B-EMAIL","I-EMAIL",
    "B-DOB","I-DOB",
    "B-ADDRESS","I-ADDRESS",
    "B-ORG","I-ORG",
]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}


def train_bert_ner(sentences, out_dir="bert_ner_model", epochs=5, batch_size=16, lr=2e-5):
    print("\n" + "="*65)
    print("  BERT NER FINE-TUNING — Indian PII Detection")
    print("="*65)

    try:
        import torch
        from torch.utils.data import Dataset, DataLoader
        from torch.optim import AdamW
        from transformers import (
            BertTokenizerFast,
            BertForTokenClassification,
            get_linear_schedule_with_warmup,
        )
    except ImportError as e:
        print(f"ERROR: {e}")
        print("Install: pip install transformers torch")
        return False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")

    # ── Tokenizer + model ─────────────────────────────────────────────────────
    MODEL_NAME = "bert-base-uncased"
    print(f"\n  Loading {MODEL_NAME}...")
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
    model     = BertForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    class NERDataset(Dataset):
        def __init__(self, sentences, tokenizer, max_len=128):
            self.samples   = sentences
            self.tokenizer = tokenizer
            self.max_len   = max_len

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            tokens = self.samples[idx]   # list of (word, tag)
            words  = [w for w, _ in tokens]
            labels = [t for _, t in tokens]

            enc = self.tokenizer(
                words,
                is_split_into_words=True,
                max_length=self.max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            # Align labels to sub-word tokens
            word_ids  = enc.word_ids(batch_index=0)
            label_ids = []
            prev_word = None
            for wid in word_ids:
                if wid is None:
                    label_ids.append(-100)          # special token
                elif wid != prev_word:
                    label_ids.append(LABEL2ID.get(labels[wid], 0))
                else:
                    # Continuation sub-word: use I- variant if B- was first
                    tag = labels[wid]
                    if tag.startswith("B-"):
                        tag = "I-" + tag[2:]
                    label_ids.append(LABEL2ID.get(tag, 0))
                prev_word = wid

            return {
                "input_ids":      enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "token_type_ids": enc["token_type_ids"].squeeze(0),
                "labels":         torch.tensor(label_ids, dtype=torch.long),
            }

    random.shuffle(sentences)
    split     = int(len(sentences) * 0.9)
    train_ds  = NERDataset(sentences[:split],  tokenizer)
    val_ds    = NERDataset(sentences[split:],  tokenizer)
    train_dl  = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl    = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} sentences")

    # ── Optimizer + scheduler ─────────────────────────────────────────────────
    optimizer  = AdamW(model.parameters(), lr=lr, eps=1e-8)
    total_steps = len(train_dl) * epochs
    scheduler  = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps//10, num_training_steps=total_steps
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    os.makedirs(out_dir, exist_ok=True)
    best_val  = float("inf")
    best_ep   = 0

    print(f"\n  Epochs: {epochs} | Batch: {batch_size} | LR: {lr}\n")

    for epoch in range(1, epochs+1):
        # --- train ---
        model.train()
        t_loss, t_steps = 0.0, 0
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            out   = model(**batch)
            loss  = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            t_loss  += loss.item()
            t_steps += 1

        # --- validate ---
        model.eval()
        v_loss, v_steps = 0.0, 0
        correct, total  = 0, 0
        with torch.no_grad():
            for batch in val_dl:
                batch = {k: v.to(device) for k, v in batch.items()}
                out   = model(**batch)
                v_loss  += out.loss.item()
                v_steps += 1
                # Token-level accuracy (excluding -100)
                preds   = out.logits.argmax(-1)
                mask    = batch["labels"] != -100
                correct += (preds[mask] == batch["labels"][mask]).sum().item()
                total   += mask.sum().item()

        avg_train = t_loss / max(t_steps, 1)
        avg_val   = v_loss / max(v_steps, 1)
        acc       = correct / max(total, 1) * 100

        saved = ""
        if avg_val < best_val:
            best_val = avg_val
            best_ep  = epoch
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            saved = "  ** saved **"

        print(f"  Epoch [{epoch}/{epochs}]  train={avg_train:.4f}  val={avg_val:.4f}  acc={acc:.1f}%{saved}")

    # ── Save label map ────────────────────────────────────────────────────────
    with open(os.path.join(out_dir, "label_map.json"), "w") as f:
        json.dump({"label2id": LABEL2ID, "id2label": ID2LABEL}, f, indent=2)

    print(f"\n  Best epoch : {best_ep}  (val_loss={best_val:.4f})")
    print(f"  Model saved: {out_dir}/")
    return out_dir


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  BERT NER — Indian PII Entity Recognition Training")
    print("=" * 65)

    t0 = time.time()

    print("\n[1/2] Generating synthetic annotated sentences...")
    sentences = generate_dataset(n=3000)
    unique_tags = set(t for s in sentences for _, t in s)
    print(f"  Sentences  : {len(sentences)}")
    print(f"  Unique tags: {sorted(unique_tags)}")

    print("\n[2/2] Fine-tuning BERT...")
    result = train_bert_ner(
        sentences,
        out_dir="bert_ner_model",
        epochs=5,
        batch_size=16,
        lr=2e-5,
    )

    elapsed = time.time() - t0
    if result:
        print("\n" + "="*65)
        print("  TRAINING COMPLETE!")
        print("="*65)
        print(f"  Total time: {elapsed/60:.1f} min")
        print(f"  Model dir : {result}/")
        print("  Next: the bert_ner_module.py uses this model automatically.")
        print("="*65)
    else:
        print("\nERROR: Training failed.")
        sys.exit(1)
