"""
BERT NER Module — Indian PII Entity Recognition
================================================
Provides a lightweight wrapper around the fine-tuned BERT NER model.
Called by text_module.py to enhance PII detection with contextual understanding.

Usage (automatic — called by TextAnalyzer):
    from bert_ner_module import BertNERPredictor
    ner = BertNERPredictor()
    entities = ner.predict("Name: ARJUN SHARMA Aadhar: 1234 5678 9012")
    # → [{'entity': 'NAME', 'text': 'ARJUN SHARMA', 'score': 0.99}, ...]
"""

import os
import json

MODEL_DIR = os.path.join(os.path.dirname(__file__), "bert_ner_model")

# Entity label colours / display names for the frontend
ENTITY_META = {
    "NAME":    {"label": "Person Name",       "risk": "high"},
    "AADHAR":  {"label": "Aadhar Number",     "risk": "critical"},
    "PAN":     {"label": "PAN Card Number",   "risk": "critical"},
    "PHONE":   {"label": "Phone Number",      "risk": "high"},
    "EMAIL":   {"label": "Email Address",     "risk": "medium"},
    "DOB":     {"label": "Date of Birth",     "risk": "high"},
    "ADDRESS": {"label": "Address",           "risk": "high"},
    "ORG":     {"label": "Organization",      "risk": "medium"},
}


class BertNERPredictor:
    """
    Loads the fine-tuned bert-base-uncased NER model and runs inference.
    Falls back gracefully to an empty list if model is not available.
    """

    def __init__(self):
        self.model     = None
        self.tokenizer = None
        self.id2label  = {}
        self._load()

    def _load(self):
        if not os.path.isdir(MODEL_DIR):
            print(f"[BertNER] Model not found at {MODEL_DIR} — run train_bert_ner.py first.")
            return

        try:
            import torch
            from transformers import BertTokenizerFast, BertForTokenClassification

            # Load label map
            lmap_path = os.path.join(MODEL_DIR, "label_map.json")
            if os.path.exists(lmap_path):
                with open(lmap_path) as f:
                    lmap = json.load(f)
                self.id2label = {int(k): v for k, v in lmap["id2label"].items()}

            self.tokenizer = BertTokenizerFast.from_pretrained(MODEL_DIR)
            self.model     = BertForTokenClassification.from_pretrained(MODEL_DIR)
            self.model.eval()

            # Use GPU if available
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model   = self.model.to(self.device)

            print(f"[BertNER] Loaded fine-tuned NER model from {MODEL_DIR}")
        except Exception as e:
            print(f"[BertNER] Could not load model: {e}")
            self.model = None

    def predict(self, text: str) -> list:
        """
        Run NER on input text.

        Args:
            text: Input string (raw OCR text or user input)

        Returns:
            List of dicts:
              {
                'entity':  'NAME' | 'AADHAR' | 'PAN' | 'PHONE' | 'EMAIL' | 'DOB' | 'ADDRESS' | 'ORG',
                'text':    'extracted entity text',
                'score':   float confidence 0-1,
                'start':   int token start index,
                'end':     int token end index,
              }
        """
        if self.model is None or not text or not text.strip():
            return []

        import torch

        words = text.split()
        if not words:
            return []

        try:
            enc = self.tokenizer(
                words,
                is_split_into_words=True,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=False,
            )

            enc = {k: v.to(self.device) for k, v in enc.items()}

            with torch.no_grad():
                logits = self.model(**enc).logits  # (1, T, num_labels)

            probs    = logits.softmax(-1)[0].cpu().numpy()   # (T, num_labels)
            pred_ids = probs.argmax(-1)                       # (T,)
            word_ids = enc["input_ids"].word_ids(0) if hasattr(enc["input_ids"], "word_ids") else None

            # Fallback: use tokenizer's word_ids directly
            word_ids = self.tokenizer(
                words,
                is_split_into_words=True,
                truncation=True,
                max_length=512,
            ).word_ids()

            # Map sub-word predictions back to words (take first sub-word per word)
            seen   = set()
            word_preds = {}   # word_idx → (label, score)
            for tok_i, wid in enumerate(word_ids):
                if wid is None or wid in seen:
                    continue
                seen.add(wid)
                label = self.id2label.get(int(pred_ids[tok_i]), "O")
                score = float(probs[tok_i, int(pred_ids[tok_i])])
                word_preds[wid] = (label, score)

            # Collapse BIO spans into entities
            entities = []
            current_entity = None
            current_words  = []
            current_scores = []
            current_start  = None

            for wid in sorted(word_preds.keys()):
                label, score = word_preds[wid]

                if label.startswith("B-"):
                    # Start new entity
                    if current_entity:
                        entities.append({
                            "entity": current_entity,
                            "text":   " ".join(current_words),
                            "score":  round(sum(current_scores)/len(current_scores), 3),
                            "start":  current_start,
                            "end":    wid - 1,
                        })
                    current_entity = label[2:]
                    current_words  = [words[wid]]
                    current_scores = [score]
                    current_start  = wid

                elif label.startswith("I-") and current_entity == label[2:]:
                    # Continue current entity
                    current_words.append(words[wid])
                    current_scores.append(score)

                else:
                    # O tag or different entity type — flush current
                    if current_entity:
                        entities.append({
                            "entity": current_entity,
                            "text":   " ".join(current_words),
                            "score":  round(sum(current_scores)/len(current_scores), 3),
                            "start":  current_start,
                            "end":    wid - 1,
                        })
                    current_entity = None
                    current_words  = []
                    current_scores = []
                    current_start  = None

            # Flush last entity
            if current_entity:
                entities.append({
                    "entity": current_entity,
                    "text":   " ".join(current_words),
                    "score":  round(sum(current_scores)/len(current_scores), 3),
                    "start":  current_start,
                    "end":    len(words) - 1,
                })

            # Filter low-confidence predictions
            entities = [e for e in entities if e["score"] >= 0.5]
            return entities

        except Exception as ex:
            print(f"[BertNER] Inference error: {ex}")
            return []

    def is_available(self) -> bool:
        return self.model is not None


# ─── Singleton so image_module / text_module share one loaded model ───────────
_instance = None

def get_bert_ner():
    global _instance
    if _instance is None:
        _instance = BertNERPredictor()
    return _instance


# ─── Quick self-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    ner = BertNERPredictor()
    if not ner.is_available():
        print("Model not loaded. Run: python train_bert_ner.py")
    else:
        tests = [
            "Name: ARJUN SHARMA Aadhar: 1234 5678 9012 DOB: 15/08/1995",
            "Student PRIYA NAIR enrolled at College of Engineering Trivandrum Phone: 9876543210",
            "PAN ABCDE1234F belongs to RAHUL REDDY email: rahul.reddy42@gmail.com",
            "Address: 42 MG Road Thrissur Kerala 680001",
        ]
        print("\n=== BERT NER Self-Test ===")
        for t in tests:
            print(f"\nInput: {t}")
            ents = ner.predict(t)
            for e in ents:
                meta = ENTITY_META.get(e['entity'], {})
                print(f"  [{e['entity']}] '{e['text']}' ({e['score']:.0%}) risk={meta.get('risk','?')}")
