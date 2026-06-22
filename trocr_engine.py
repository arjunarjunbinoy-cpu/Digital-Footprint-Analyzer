"""
trocr_engine.py
---------------
Microsoft TrOCR - Pre-trained transformer-based OCR model.

Model: microsoft/trocr-base-printed
- 90%+ accuracy on printed text out-of-the-box
- No training required
- Works excellent on ID cards, documents, receipts
- Based on Vision Encoder-Decoder (ViT + GPT-2)

Install: pip install transformers torch torchvision
"""

import cv2
import numpy as np

# Try importing HuggingFace transformers
try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from PIL import Image
    import torch
    TROCR_AVAILABLE = True
except ImportError:
    TROCR_AVAILABLE = False


class TrOCREngine:
    """
    OCR engine using Microsoft's pre-trained TrOCR model.

    Uses microsoft/trocr-base-printed which is trained on millions
    of printed text images — ideal for ID cards and documents.
    """

    MODEL_NAME = "microsoft/trocr-base-printed"

    def __init__(self):
        self.available = False
        self.processor = None
        self.model = None
        self.device = "cpu"

        if not TROCR_AVAILABLE:
            print("[TrOCR] transformers/torch not installed.")
            print("  Install: pip install transformers torch torchvision")
            return

        try:
            print(f"[TrOCR] Loading {self.MODEL_NAME} (first run ~1GB download)...")
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = TrOCRProcessor.from_pretrained(self.MODEL_NAME)
            self.model = VisionEncoderDecoderModel.from_pretrained(self.MODEL_NAME)
            self.model.to(self.device)
            self.model.eval()
            self.available = True
            print(f"[TrOCR] Ready on {self.device.upper()}!")
        except Exception as e:
            print(f"[TrOCR] Failed to load model: {e}")
            self.available = False

    def _recognize_region(self, pil_image):
        """Run TrOCR on a single PIL image region."""
        try:
            pixel_values = self.processor(
                images=pil_image.convert("RGB"), return_tensors="pt"
            ).pixel_values.to(self.device)

            with torch.no_grad():
                generated_ids = self.model.generate(pixel_values, max_new_tokens=64)

            text = self.processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0].strip()
            return text
        except Exception as e:
            return ""

    def _split_into_lines(self, image_np):
        """
        Split image into horizontal lines using row projection profile.
        Returns list of PIL image strips, one per text line.
        """
        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY) if len(image_np.shape) == 3 else image_np.copy()
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Row sum projection
        row_sums = binary.sum(axis=1)
        threshold = row_sums.max() * 0.05

        in_line = False
        line_start = 0
        lines = []

        for i, s in enumerate(row_sums):
            if not in_line and s > threshold:
                in_line = True
                line_start = i
            elif in_line and s <= threshold:
                in_line = False
                pad = 4
                y1 = max(0, line_start - pad)
                y2 = min(image_np.shape[0], i + pad)
                strip = image_np[y1:y2, :]
                if strip.shape[0] > 8:   # skip tiny strips
                    lines.append(strip)

        if in_line:
            strip = image_np[line_start:, :]
            if strip.shape[0] > 8:
                lines.append(strip)

        # Fallback: treat whole image as one line
        if not lines:
            lines = [image_np]

        return lines

    def extract_text(self, image_np):
        """
        Extract all text from an image using TrOCR.

        Args:
            image_np: numpy array (BGR or grayscale)

        Returns:
            dict with extracted_text, text_found, confidence, method
        """
        if not self.available:
            return {
                'extracted_text': '',
                'text_found': False,
                'confidence': 0.0,
                'num_regions': 0,
                'method': 'trocr',
                'error': 'TrOCR not available'
            }

        try:
            # Convert grayscale → BGR for consistent processing
            if len(image_np.shape) == 2:
                image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)

            lines = self._split_into_lines(image_np)
            texts = []

            for line_img in lines:
                pil_img = Image.fromarray(cv2.cvtColor(line_img, cv2.COLOR_BGR2RGB))
                # TrOCR expects at least 10px height
                if pil_img.height < 10:
                    continue
                text = self._recognize_region(pil_img)
                if text:
                    texts.append(text)

            final_text = "\n".join(texts)

            return {
                'extracted_text': final_text,
                'text_found': len(final_text.strip()) > 0,
                'confidence': 0.9 if final_text.strip() else 0.0,
                'num_regions': len(lines),
                'method': 'trocr',
                'text_regions': [{'text': t} for t in texts]
            }

        except Exception as e:
            print(f"[TrOCR] Extraction error: {e}")
            return {
                'extracted_text': '',
                'text_found': False,
                'confidence': 0.0,
                'num_regions': 0,
                'method': 'trocr',
                'error': str(e)
            }


def is_available():
    return TROCR_AVAILABLE


# Quick test
if __name__ == "__main__":
    print("TrOCR Engine Test")
    engine = TrOCREngine()
    if engine.available:
        # Create a simple test image
        img = np.ones((60, 300, 3), dtype=np.uint8) * 255
        cv2.putText(img, "Hello World", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        result = engine.extract_text(img)
        print(f"Extracted: '{result['extracted_text']}'")
    else:
        print("TrOCR not available - run: pip install transformers torch")
