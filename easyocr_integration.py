"""
EASYOCR INTEGRATION
Alternative to manual CRAFT/CRNN - Uses EasyOCR which has everything built-in!

EasyOCR includes:
- CRAFT text detection (automatic)
- Recognition models (automatic downloads)
- Multi-language support
- GPU acceleration

Installation: pip install easyocr
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict

# Try importing EasyOCR
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("⚠️  EasyOCR not installed.")
    print("   Install with: pip install easyocr")


class EasyOCRDetector:
    """
    Text detection using EasyOCR's built-in CRAFT model.
    
    Advantages:
    - Automatic model download
    - No manual weight management
    - Production-ready CRAFT implementation
    """
    
    def __init__(self):
        self.name = "EasyOCR CRAFT Detector"
        self.reader = None

        if EASYOCR_AVAILABLE:
            # Try fine-tuned Indian ID card model first, fall back to standard English
            finetuned_path = os.path.join(
                os.path.expanduser("~"), ".EasyOCR", "model", "indian_id_finetuned.pth"
            )
            use_finetuned = os.path.exists(finetuned_path)

            try:
                if use_finetuned:
                    print("Initializing EasyOCR with fine-tuned Indian ID card model...")
                    self.reader = easyocr.Reader(
                        ['en'], gpu=True,
                        recog_network='indian_id_finetuned',
                        model_storage_directory=os.path.join(
                            os.path.expanduser("~"), ".EasyOCR", "model"
                        )
                    )
                    print("EasyOCR (Indian ID fine-tuned) initialized!")
                else:
                    print("Initializing EasyOCR standard English model...")
                    self.reader = easyocr.Reader(['en'], gpu=True)
                    print("EasyOCR initialized!")
            except Exception as e:
                print(f"EasyOCR GPU init failed ({e}), trying CPU...")
                try:
                    self.reader = easyocr.Reader(['en'], gpu=False)
                    print("EasyOCR initialized (CPU mode)")
                except Exception as e2:
                    print(f"EasyOCR failed: {e2}")
                    self.reader = None

    
    def detect(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect text regions using EasyOCR.
        
        Args:
            image: Input image
            
        Returns:
            List of bounding boxes (x, y, w, h)
        """
        if self.reader is None:
            return []
        
        try:
            # EasyOCR detection (returns [[bbox, text, confidence], ...])
            results = self.reader.readtext(image)
            
            # Convert to (x, y, w, h) format
            boxes = []
            for (bbox, text, conf) in results:
                # bbox is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                x_coords = [point[0] for point in bbox]
                y_coords = [point[1] for point in bbox]
                
                x = int(min(x_coords))
                y = int(min(y_coords))
                w = int(max(x_coords) - x)
                h = int(max(y_coords) - y)
                
                boxes.append((x, y, w, h))
            
            return boxes
            
        except Exception as e:
            print(f"❌ EasyOCR detection failed: {e}")
            return []


class EasyOCRRecognizer:
    """
    Text recognition using EasyOCR's built-in recognition models.
    """
    
    def __init__(self):
        self.name = "EasyOCR Recognizer"
        self.reader = None
        
        if EASYOCR_AVAILABLE:
            try:
                self.reader = easyocr.Reader(['en'], gpu=True)
            except:
                try:
                    self.reader = easyocr.Reader(['en'], gpu=False)
                except:
                    self.reader = None
    
    def recognize(self, image: np.ndarray, boxes: List[Tuple[int, int, int, int]]) -> List[str]:
        """
        Recognize text in detected regions.
        
        Args:
            image: Input image
            boxes: List of bounding boxes
            
        Returns:
            List of recognized text
        """
        if self.reader is None:
            return []
        
        texts = []
        for (x, y, w, h) in boxes:
            # Extract region
            region = image[y:y+h, x:x+w]
            
            try:
                # Recognize text in region
                results = self.reader.readtext(region, detail=0)  # detail=0 returns only text
                if results:
                    text = ' '.join(results)
                    texts.append(text)
            except:
                pass
        
        return texts


class EasyOCREngine:
    """
    Complete OCR engine using EasyOCR.
    
    This is a drop-in replacement for CRAFT/CRNN that:
    - Auto-downloads models
    - Uses CRAFT for detection
    - Uses deep learning for recognition
    - Supports GPU acceleration
    """
    
    def __init__(self):
        print("🚀 Initializing EasyOCR Engine...")
        
        self.available = EASYOCR_AVAILABLE
        self.reader = None
        
        if EASYOCR_AVAILABLE:
            try:
                print("   Downloading models (first run only, ~150MB)...")
                self.reader = easyocr.Reader(['en'], gpu=True)
                print("✅ EasyOCR Engine ready!")
            except:
                try:
                    self.reader = easyocr.Reader(['en'], gpu=False)
                    print("✅ EasyOCR Engine ready (CPU mode)!")
                except Exception as e:
                    print(f"❌ Failed to initialize: {e}")
                    self.available = False
    
    def extract_text(self, image: np.ndarray) -> Dict:
        """
        Extract text from image using EasyOCR.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with extracted text and metadata
        """
        if not self.available or self.reader is None:
            return {
                'extracted_text': '',
                'text_found': False,
                'confidence': 0.0,
                'num_regions': 0,
                'method': 'easyocr',
                'error': 'EasyOCR not available'
            }
        
        try:
            # Run EasyOCR
            results = self.reader.readtext(image)
            
            # Extract text and metadata
            texts = []
            confidences = []
            
            for (bbox, text, conf) in results:
                texts.append(text)
                confidences.append(conf)
            
            # Combine all text
            final_text = '\n'.join(texts)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
            
            return {
                'extracted_text': final_text,
                'text_found': len(final_text.strip()) > 0,
                'confidence': avg_confidence,
                'num_regions': len(results),
                'method': 'easyocr',
                'details': {
                    'individual_results': [
                        {'text': text, 'confidence': conf}
                        for (_, text, conf) in results
                    ]
                }
            }
            
        except Exception as e:
            print(f"❌ EasyOCR extraction failed: {e}")
            return {
                'extracted_text': '',
                'text_found': False,
                'confidence': 0.0,
                'num_regions': 0,
                'method': 'easyocr',
                'error': str(e)
            }


def is_available():
    """Check if EasyOCR is available."""
    return EASYOCR_AVAILABLE


# Test
if __name__ == "__main__":
    print("\n" + "="*70)
    print("EASYOCR INTEGRATION - Test")
    print("="*70 + "\n")
    
    if is_available():
        print("✅ EasyOCR is available!")
        
        # Create engine
        engine = EasyOCREngine()
        
        if engine.available:
            print("\n📊 EasyOCR Engine Status:")
            print("   - CRAFT detection: ✓ (built-in)")
            print("   - Recognition models: ✓ (built-in)")
            print("   - GPU support: ✓ (auto-detected)")
            print("   - Model management: ✓ (automatic)")
            print("\n🎉 Ready to use! No manual downloads required.")
        else:
            print("❌ EasyOCR initialization failed.")
    else:
        print("❌ EasyOCR not installed.")
        print("\nInstall with:")
        print("   pip install easyocr")
        print("\nFirst run will download ~150MB models automatically.")
    
    print("\n" + "="*70 + "\n")
