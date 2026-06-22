"""
IMAGE ANALYSIS MODULE
Digital Footprint Analyzer - AI/ML Component

AI Techniques Used:
1. Computer Vision (OpenCV)
2. MediaPipe BlazeFace (Deep Learning face detection ~95% accuracy)
3. OCR - Optical Character Recognition (Tesseract)
4. Morphological Operations (Object detection)
5. EXIF Metadata Extraction

This module analyzes images to detect privacy-sensitive information.
"""

import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS
import pytesseract
import os
import json
import time

# Try to import PaddleOCR (optional dependency)
try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except ImportError:
    PADDLE_AVAILABLE = False
    print("PaddleOCR not installed. Only Tesseract will be available.")

# Try to import Advanced OCR Engine (optional dependency)
try:
    from advanced_ocr_engine import AdvancedOCREngine
    ADVANCED_OCR_AVAILABLE = True
except ImportError:
    ADVANCED_OCR_AVAILABLE = False
    print("Advanced OCR Engine dependencies not installed.")

# Try to import EasyOCR engine
try:
    from easyocr_integration import EasyOCREngine
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("EasyOCR not installed. Run: pip install easyocr")

# Try to import TrOCR engine
try:
    from trocr_engine import TrOCREngine
    TROCR_AVAILABLE = True
except ImportError:
    TROCR_AVAILABLE = False
    print("TrOCR not available. Run: pip install transformers")

# Try to import YOLOv8 for ID card detection
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("ultralytics not installed. Run: pip install ultralytics")


class ImageAnalyzer:
    """
    Complete image analysis for privacy risk assessment.
    
    Features:
    - Face detection using Haar Cascade
    - Text extraction using OCR
    - ID card object detection
    - EXIF metadata extraction
    - Risk scoring
    """
    
    def __init__(self):
        """Initialize the image analyzer with pretrained models."""
        
        # Configure Tesseract OCR path
        self.configure_tesseract()

        # Load MediaPipe face detector (primary, high-accuracy)
        self.face_detector = self.load_face_detector()
        # ALSO load Haar Cascade as a reliable fallback for small/printed faces
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if os.path.exists(cascade_path):
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            print("Haar Cascade also loaded as fallback face detector")
        else:
            self.face_cascade = None

        # Load YOLOv8 ID card detector
        self.yolo_idcard = self.load_yolo_idcard()

        # Initialize PaddleOCR if available
        self.paddle_ocr = None
        if PADDLE_AVAILABLE:
            try:
                # Initialize with English language, use CPU by default
                # Note: show_log parameter removed for compatibility with v3.4.0+
                self.paddle_ocr = PaddleOCR(use_angle_cls=True, lang='en')
                print("✅ PaddleOCR initialized successfully")
            except Exception as e:
                print(f"⚠️  Failed to initialize PaddleOCR: {e}")
                self.paddle_ocr = None
        
        # Initialize Advanced OCR Engine if available
        self.advanced_ocr = None
        if ADVANCED_OCR_AVAILABLE:
            try:
                self.advanced_ocr = AdvancedOCREngine()
                print("Advanced OCR Engine initialized successfully")
            except Exception as e:
                print(f"Failed to initialize Advanced OCR: {e}")
                self.advanced_ocr = None

        # Initialize EasyOCR engine if available
        self.easyocr_engine = None
        if EASYOCR_AVAILABLE:
            try:
                self.easyocr_engine = EasyOCREngine()
                if self.easyocr_engine.available:
                    print("EasyOCR Engine initialized successfully")
                else:
                    self.easyocr_engine = None
            except Exception as e:
                print(f"Failed to initialize EasyOCR: {e}")
                self.easyocr_engine = None

        # Initialize TrOCR engine if available
        self.trocr_engine = None
        if TROCR_AVAILABLE:
            try:
                self.trocr_engine = TrOCREngine()
                if self.trocr_engine.available:
                    print("TrOCR Engine initialized successfully")
                else:
                    self.trocr_engine = None
            except Exception as e:
                print(f"Failed to initialize TrOCR: {e}")
                self.trocr_engine = None

    def configure_tesseract(self):
        """
        Auto-detect and configure Tesseract OCR path for Windows.
        
        Tesseract is an open-source OCR engine originally developed by HP,
        now maintained by Google.
        """
        possible_paths = [
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
            r'C:\Users\LOVE\AppData\Local\Programs\Tesseract-OCR\tesseract.exe',
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                return
    
    def load_face_detector(self):
        """
        Load MediaPipe Face Detection model (BlazeFace).
        Loads BOTH short-range (model_selection=0) and full-range (model_selection=1)
        detectors for multi-pass detection — greatly improves recall on
        small printed faces in ID card photos.
        """
        try:
            import mediapipe as mp
            fd = mp.solutions.face_detection
            # Short-range: better for faces <2m (handles small printed photos well)
            # Confidence=0.5 balances recall vs false positives (hands/buildings/logos)
            det0 = fd.FaceDetection(model_selection=0, min_detection_confidence=0.5)
            # Full-range: better for distant / angled faces
            det1 = fd.FaceDetection(model_selection=1, min_detection_confidence=0.5)
            print("MediaPipe face detectors loaded (short-range + full-range, conf=0.5)")
            return (det0, det1)   # return tuple — detect_faces handles both
        except Exception as e:
            print(f"MediaPipe unavailable ({e}), falling back to Haar Cascade")
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            if os.path.exists(cascade_path):
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
            return None


    def preprocess_image(self, image_path):
        """
        Stage 1: Image Preprocessing
        
        Steps:
        1. Load image using OpenCV
        2. Resize to optimal dimensions (max 2000px width)
        3. Convert to grayscale for processing
        4. Normalize pixel values to [0, 1] range
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            tuple: (original_image, grayscale_image, normalized_image)
        """
        # Load image
        original = cv2.imread(image_path)
        if original is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Resize if too large (maintains aspect ratio)
        height, width = original.shape[:2]
        max_width = 2000
        
        if width > max_width:
            ratio = max_width / width
            new_width = max_width
            new_height = int(height * ratio)
            original = cv2.resize(original, (new_width, new_height), 
                                 interpolation=cv2.INTER_AREA)
        
        # Convert to grayscale
        grayscale = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        
        # Normalize pixel values to [0, 1]
        normalized = grayscale / 255.0
        
        return original, grayscale, normalized
    
    def detect_faces(self, image):
        """
        Stage 2: Multi-pass Face Detection using MediaPipe BlazeFace.

        Strategy (highest recall for ID card / printed photos):
        Pass 1 — short-range model on original image
        Pass 2 — full-range model on original image
        Pass 3 — short-range model on 2x upscaled crop (for very small faces)
        Fallback — Haar Cascade with relaxed parameters

        Returns:
            dict: face_detected, face_count, faces (list of (x,y,w,h)), confidence
        """
        result = {'face_detected': False, 'face_count': 0, 'faces': [], 'confidence': 'None'}

        # Helper: run one MediaPipe detector on an RGB image
        def _mp_detect(detector, rgb, scale_x=1.0, scale_y=1.0):
            """Returns list of (x,y,w,h) in the ORIGINAL image's pixel space."""
            dr = detector.process(rgb)
            boxes = []
            if dr.detections:
                h, w = rgb.shape[:2]
                for det in dr.detections:
                    bb = det.location_data.relative_bounding_box
                    x  = max(0, int(bb.xmin * w / scale_x))
                    y  = max(0, int(bb.ymin * h / scale_y))
                    fw = int(bb.width  * w / scale_x)
                    fh = int(bb.height * h / scale_y)
                    boxes.append((x, y, fw, fh))
            return boxes

        def _dedup(boxes, iou_thresh=0.3):
            """Remove duplicate/overlapping boxes."""
            keep = []
            for b in boxes:
                x1,y1,w1,h1 = b
                duplicate = False
                for k in keep:
                    x2,y2,w2,h2 = k
                    ix = max(0, min(x1+w1,x2+w2) - max(x1,x2))
                    iy = max(0, min(y1+h1,y2+h2) - max(y1,y2))
                    inter = ix * iy
                    union = w1*h1 + w2*h2 - inter
                    if union > 0 and inter/union > iou_thresh:
                        duplicate = True; break
                if not duplicate:
                    keep.append(b)
            return keep

        # --- MediaPipe multi-pass ---
        if self.face_detector is not None:
            try:
                # Convert to RGB once
                if len(image.shape) == 2:
                    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                else:
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                det0, det1 = self.face_detector   # unpack tuple

                all_faces = []

                # Pass 1: short-range on full image
                all_faces += _mp_detect(det0, rgb)

                # Pass 2: full-range on full image
                all_faces += _mp_detect(det1, rgb)

                # Pass 3: 2x upscale then detect (catches small printed faces)
                h, w = rgb.shape[:2]
                big2 = cv2.resize(rgb, (w*2, h*2), interpolation=cv2.INTER_LINEAR)
                for b in _mp_detect(det0, big2, scale_x=2.0, scale_y=2.0):
                    all_faces.append(b)
                for b in _mp_detect(det1, big2, scale_x=2.0, scale_y=2.0):
                    all_faces.append(b)

                # Pass 4: 4x upscale — specifically for very small ID card passport photos
                big4 = cv2.resize(rgb, (w*4, h*4), interpolation=cv2.INTER_CUBIC)
                for b in _mp_detect(det0, big4, scale_x=4.0, scale_y=4.0):
                    all_faces.append(b)
                for b in _mp_detect(det1, big4, scale_x=4.0, scale_y=4.0):
                    all_faces.append(b)

                faces = _dedup(all_faces)

                # --- Minimum face size filter: reject tiny detections (likely false positives) ---
                # A real face in an ID card photo should be at least 40x40 px in original space.
                img_h, img_w = image.shape[:2]
                min_face_px = max(40, int(min(img_h, img_w) * 0.04))  # at least 4% of smaller dim
                faces = [(x, y, fw, fh) for (x, y, fw, fh) in faces
                         if fw >= min_face_px and fh >= min_face_px]

                result['face_detected'] = len(faces) > 0
                result['face_count']    = len(faces)
                result['faces']         = faces
                result['confidence']    = 'High (MediaPipe)' if faces else 'None'

                # If MediaPipe found faces, return immediately — otherwise fall through to Haar
                if faces:
                    return result

            except Exception as e:
                print(f"MediaPipe detection error: {e} - falling back to Haar")

        # --- Haar Cascade fallback (runs only if MediaPipe found nothing) ---
        if self.face_cascade is not None:
            # Convert to grayscale for Haar if needed
            if len(image.shape) == 3:
                gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray_img = image

            # Apply CLAHE to improve contrast before detection
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            gray_img = clahe.apply(gray_img)

            img_h2, img_w2 = gray_img.shape[:2]
            # Minimum face must be at least 8% of the smaller image dimension
            # (a real human face on an ID card is never tiny)
            min_face_haar = max(60, int(min(img_h2, img_w2) * 0.08))

            # Strict parameters to minimise false positives on hands/buildings/logos:
            #   minNeighbors=8  — region must be confirmed by 8 overlapping passes (was 5)
            #   minSize based on image dimensions
            # NOTE: The 3x-upscale retry was removed because it reliably produced false
            #       positives on hands, arches, and background textures.
            faces = self.face_cascade.detectMultiScale(
                gray_img,
                scaleFactor=1.05,
                minNeighbors=8,          # stricter than before (was 5)
                minSize=(min_face_haar, min_face_haar),
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            # Extra size filter — keep only detections large enough to be a real face
            faces = [(x, y, fw, fh) for (x, y, fw, fh) in faces
                     if fw >= min_face_haar and fh >= min_face_haar]

            # If multiple candidates, keep only the single largest (most likely the real face)
            if len(faces) > 1:
                faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[:1]
                print(f"Haar: kept 1 largest face (false-positive filter)")

            result['face_detected'] = len(faces) > 0
            result['face_count']    = len(faces)
            result['faces']         = [tuple(f) for f in faces]
            result['confidence']    = 'Medium (Haar)' if len(faces) > 0 else 'None'

        return result

    def extract_text(self, image):
        """
        Stage 3: Enhanced Text Extraction using OCR (Optical Character Recognition)
        Specifically optimized for ID cards and Aadhar cards
        
        Tesseract OCR:
        - Originally developed by HP (1985-1994)
        - Now maintained by Google
        - Uses LSTM neural networks (Long Short-Term Memory)
        - Recognizes 100+ languages
        - Outputs text and bounding boxes
        
        Args:
            image (numpy.ndarray): Grayscale image
            
        Returns:
            dict: {
                'extracted_text': str,
                'text_regions': list of dicts,
                'text_found': bool
            }
        """
        try:
            print("   🔧 Applying advanced preprocessing for ID card OCR...")
            
            # Collection to store all extracted text from different methods
            all_extracted_texts = []
            
            # === METHOD 1: Basic Denoising + CLAHE + Adaptive Threshold ===
            denoised1 = cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            contrasted1 = clahe.apply(denoised1)
            thresh1 = cv2.adaptiveThreshold(
                contrasted1, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )
            
            # === METHOD 2: Aggressive sharpening for clearer text ===
            # Sharpening kernel
            kernel_sharpen = np.array([[-1,-1,-1],
                                      [-1, 9,-1],
                                      [-1,-1,-1]])
            sharpened = cv2.filter2D(image, -1, kernel_sharpen)
            
            # Enhanced denoising on sharpened image
            denoised2 = cv2.fastNlMeansDenoising(sharpened, None, 15, 7, 21)
            
            # Apply CLAHE with higher contrast
            clahe2 = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            contrasted2 = clahe2.apply(denoised2)
            
            # === METHOD 3: Otsu's Binarization (automatic threshold) ===
            # Better for documents with bimodal histogram
            _, thresh_otsu = cv2.threshold(contrasted2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # === METHOD 4: Morphological operations to clean up text ===
            # Closing: removes small holes in foreground
            kernel_close = np.ones((2,2), np.uint8)
            morph_close = cv2.morphologyEx(thresh_otsu, cv2.MORPH_CLOSE, kernel_close)
            
            # Opening: removes small objects from background
            kernel_open = np.ones((2,2), np.uint8)
            morph_clean = cv2.morphologyEx(morph_close, cv2.MORPH_OPEN, kernel_open)
            
            # === METHOD 5: Simple binary threshold on original ===
            _, thresh_simple = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
            
            # === METHOD 6: Inverted threshold (for cards with dark background) ===
            _, thresh_inv = cv2.threshold(contrasted1, 127, 255, cv2.THRESH_BINARY_INV)
            
            # Collection of all preprocessed images to try
            processed_images = [
                ("Adaptive Threshold", thresh1),
                ("Otsu Threshold", thresh_otsu),
                ("Morphological Clean", morph_clean),
                ("Simple Threshold", thresh_simple),
                ("Original Grayscale", image),
                ("Enhanced Contrast", contrasted2),
                ("Sharpened", sharpened)
            ]
            
            # OCR configurations optimized for different scenarios
            configs = [
                ('--psm 6 --oem 3', 'Uniform block'),  # Best for ID cards
                ('--psm 4 --oem 3', 'Single column'),
                ('--psm 3 --oem 3', 'Fully automatic'),
                ('--psm 11 --oem 3', 'Sparse text'),
                ('--psm 12 --oem 3', 'Sparse text with OSD'),
                ('--psm 1 --oem 3', 'Automatic with OSD'),
            ]
            
            print(f"   📸 Testing {len(processed_images)} preprocessing methods x {len(configs)} OCR configs...")
            
            # Try all combinations and collect results
            best_text = ""
            best_length = 0
            extraction_count = 0
            
            for img_name, img_processed in processed_images:
                for config, config_name in configs:
                    try:
                        text = pytesseract.image_to_string(img_processed, config=config)
                        text = text.strip()
                        
                        if text:
                            all_extracted_texts.append(text)
                            extraction_count += 1
                            
                            if len(text) > best_length:
                                best_text = text
                                best_length = len(text)
                                print(f"   ✨ Better result from {img_name} + {config_name}: {len(text)} chars")
                    except:
                        continue
            
            print(f"   ✅ Successfully extracted text from {extraction_count} attempts")
            
            # If we have multiple extractions, combine unique information
            if len(all_extracted_texts) > 1:
                # Combine all unique lines from all extractions
                all_lines = set()
                for text in all_extracted_texts:
                    for line in text.split('\n'):
                        line = line.strip()
                        if line and len(line) > 2:  # Filter out very short lines
                            all_lines.add(line)
                
                # Use the longest single extraction as base, but keep all unique lines
                combined_text = best_text
                if all_lines:
                    # Create a comprehensive version
                    combined_text = "\n".join(sorted(all_lines, key=len, reverse=True))
                    print(f"   📝 Combined {len(all_lines)} unique text lines")
                    
                    # Update best_text if combined is better
                    if len(combined_text) > len(best_text):
                        best_text = combined_text
            
            # Get detailed data with bounding boxes from the best preprocessed image
            data = pytesseract.image_to_data(morph_clean, output_type=pytesseract.Output.DICT)
            
            # Get text regions with confidence
            text_regions = []
            n_boxes = len(data['text'])
            
            for i in range(n_boxes):
                # Lower confidence threshold for ID cards (they can be challenging)
                if int(data['conf'][i]) > 20:
                    text = data['text'][i].strip()
                    if text:
                        text_regions.append({
                            'text': text,
                            'confidence': data['conf'][i],
                            'x': data['left'][i],
                            'y': data['top'][i],
                            'width': data['width'][i],
                            'height': data['height'][i]
                        })
            
            # Debug output
            if best_text:
                print(f"   📄 Extracted text preview (first 200 chars):")
                print(f"   {best_text[:200].replace(chr(10), ' ')}")
            
            return {
                'extracted_text': best_text.strip(),
                'text_regions': text_regions,
                'text_found': bool(best_text.strip())
            }
            
        except Exception as e:
            print(f"⚠️ OCR Error: {e}")
            import traceback
            traceback.print_exc()
            return {
                'extracted_text': '',
                'text_regions': [],
                'text_found': False
            }

    
    def extract_text_paddle(self, image):
        """
        Extract text using PaddleOCR (deep learning-based OCR).
        
        Args:
            image: OpenCV image (grayscale or color)
            
        Returns:
            dict with extracted_text, confidence, and method info
        """
        if not self.paddle_ocr:
            return {
                'extracted_text': '',
                'confidence': 0,
                'method': 'paddle',
                'error': 'PaddleOCR not available'
            }
        
        try:
            start_time = time.time()
            
            # PaddleOCR works best with color images
            if len(image.shape) == 2:  # Grayscale
                image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                image_rgb = image
            
            # Run PaddleOCR
            result = self.paddle_ocr.ocr(image_rgb, cls=True)
            
            # Extract text and confidence scores
            extracted_lines = []
            confidences = []
            
            if result and result[0]:
                for line in result[0]:
                    if line:
                        text = line[1][0]  # Get text
                        confidence = line[1][1]  # Get confidence score
                        extracted_lines.append(text)
                        confidences.append(confidence)
            
            # Combine all text
            full_text = '\n'.join(extracted_lines)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            
            elapsed_time = time.time() - start_time
            
            print(f"   🐼 PaddleOCR extracted: {len(full_text)} chars in {elapsed_time:.2f}s")
            print(f"   📊 Confidence: {avg_confidence*100:.1f}%")
            
            return {
                'extracted_text': full_text,
                'confidence': avg_confidence * 100,  # Convert to percentage
                'method': 'paddle',
                'time_taken': elapsed_time,
                'lines_found': len(extracted_lines)
            }
            
        except Exception as e:
            print(f"⚠️ PaddleOCR Error: {e}")
            return {
                'extracted_text': '',
                'confidence': 0,
                'method': 'paddle',
                'error': str(e)
            }


    def extract_text_hybrid(self, image):
        """
        Run BOTH Tesseract and PaddleOCR and compare results.
        
        Args:
            image: OpenCV image
            
        Returns:
            dict with results from both engines and the best one selected
        """
        print("\n" + "="*70)
        print("🔬 HYBRID OCR MODE - Comparing Both Engines")
        print("="*70)
        
        # Run Tesseract
        print("\n1️⃣  Running Tesseract OCR...")
        tesseract_result = self.extract_text(image)
        tesseract_text = tesseract_result.get('extracted_text', '')
        tesseract_length = len(tesseract_text)
        
        # Run PaddleOCR if available
        print("\n2️⃣  Running PaddleOCR...")
        paddle_result = self.extract_text_paddle(image)
        paddle_text = paddle_result.get('extracted_text', '')
        paddle_length = len(paddle_text)
        paddle_confidence = paddle_result.get('confidence', 0)
        
        # Compare and choose the best
        print("\n" + "="*70)
        print("📊 COMPARISON RESULTS")
        print("="*70)
        print(f"\n📄 Tesseract:")
        print(f"   • Characters: {tesseract_length}")
        
        print(f"\n🐼 PaddleOCR:")
        print(f"   • Characters: {paddle_length}")
        print(f"   • Confidence: {paddle_confidence:.1f}%")
        print(f"   • Time: {paddle_result.get('time_taken', 0):.2f}s")
        
        # Decision logic: prefer the one with more text AND higher confidence
        if paddle_length > tesseract_length * 1.1 and paddle_confidence > 75:
            chosen = 'paddle'
            final_text = paddle_text
            print(f"\n✅ SELECTED: PaddleOCR (more text + high confidence)")
        elif tesseract_length > paddle_length * 1.1:
            chosen = 'tesseract'
            final_text = tesseract_text
            print(f"\n✅ SELECTED: Tesseract (more text extracted)")
        elif paddle_confidence > 85:
            chosen = 'paddle'
            final_text = paddle_text
            print(f"\n✅ SELECTED: PaddleOCR (higher confidence)")
        else:
            chosen = 'tesseract'
            final_text = tesseract_text
            print(f"\n✅ SELECTED: Tesseract (default)")
        
        print("="*70 + "\n")
        
        return {
            'extracted_text': final_text,
            'method': 'hybrid',
            'chosen_engine': chosen,
            'tesseract': {
                'text': tesseract_text,
                'length': tesseract_length
            },
            'paddle': {
                'text': paddle_text,
                'length': paddle_length,
                'confidence': paddle_confidence,
                'time': paddle_result.get('time_taken', 0)
            },
            'text_found': bool(final_text.strip()),
            'text_regions': []  # Add for compatibility
        }
    
    def extract_text_advanced(self, image):
        """
        Extract text using Advanced OCR Engine (CRAFT + CRNN + Post-processing).
        
        Args:
            image: OpenCV image (grayscale or color)
            
        Returns:
            dict with extracted_text, confidence, and method info
        """
        if not self.advanced_ocr:
            return {
                'extracted_text': '',
                'confidence': 0,
                'method': 'advanced',
                'text_regions': [],
                'text_found': False,
                'error': 'Advanced OCR Engine not available'
            }
        
        try:
            start_time = time.time()
            
            print("   🚀 Running Advanced OCR Pipeline...")
            print("   📋 Stage 1: Image Preprocessing (Denoising, CLAHE, Thresholding)...")
            print("   🔍 Stage 2: Text Detection (Region Localization)...")
            print("   📝 Stage 3: Text Recognition (CRNN-based)...")
            print("   🔧 Stage 4: Post-processing (Error Correction)...")
            
            # Run advanced OCR pipeline
            result = self.advanced_ocr.extract_text(image)
            
            elapsed_time = time.time() - start_time
            
            print(f"   ✅ Advanced OCR completed in {elapsed_time:.2f}s")
            print(f"   📊 Extracted: {len(result.get('extracted_text', ''))} characters")
            print(f"   🎯 Confidence: {result.get('confidence', 0)*100:.1f}%")
            print(f"   📍 Regions detected: {result.get('num_regions', 0)}")
            
            return {
                'extracted_text': result.get('extracted_text', ''),
                'confidence': result.get('confidence', 0) * 100,
                'method': 'advanced',
                'text_found': result.get('text_found', False),
                'text_regions': [],  # Could be populated from stages
                'time_taken': elapsed_time,
                'num_regions': result.get('num_regions', 0),
                'stages': result.get('stages', {})
            }
            
        except Exception as e:
            print(f"⚠️ Advanced OCR Error: {e}")
            import traceback
            traceback.print_exc()
            return {
                'extracted_text': '',
                'confidence': 0,
                'method': 'advanced',
                'text_regions': [],
                'text_found': False,
                'error': str(e)
            }

    def extract_text_easyocr(self, image):
        """
        Extract text using EasyOCR - excellent for Indian text and ID cards.

        Args:
            image: OpenCV image (grayscale or color)

        Returns:
            dict with extracted_text, confidence, and method info
        """
        if not self.easyocr_engine:
            return {
                'extracted_text': '',
                'text_found': False,
                'confidence': 0.0,
                'method': 'easyocr',
                'error': 'EasyOCR not initialized'
            }
        try:
            # Convert grayscale to BGR if needed (EasyOCR prefers color)
            if len(image.shape) == 2:
                img_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            else:
                img_color = image
            return self.easyocr_engine.extract_text(img_color)
        except Exception as e:
            return {
                'extracted_text': '',
                'text_found': False,
                'confidence': 0.0,
                'method': 'easyocr',
                'error': str(e)
            }

    def extract_text_trocr(self, image):
        """
        Extract text using Microsoft TrOCR - 90%+ accuracy on printed text.

        Args:
            image: OpenCV image (grayscale or color)

        Returns:
            dict with extracted_text, confidence, and method info
        """
        if not self.trocr_engine:
            return {
                'extracted_text': '',
                'text_found': False,
                'confidence': 0.0,
                'method': 'trocr',
                'error': 'TrOCR not initialized'
            }
        try:
            if len(image.shape) == 2:
                img_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            else:
                img_color = image
            return self.trocr_engine.extract_text(img_color)
        except Exception as e:
            return {
                'extracted_text': '',
                'text_found': False,
                'confidence': 0.0,
                'method': 'trocr',
                'error': str(e)
            }

    def extract_text_unified(self, image):
        """
        UNIFIED OCR MODE - Runs ALL available engines and merges results.

        Strategy:
        1. Run Tesseract (always available)
        2. Run PaddleOCR if installed
        3. Run Advanced OCR if installed
        4. Merge: collect all unique text lines, rank by frequency
           (lines seen by multiple engines are more reliable)
        5. Return the best combined text + per-engine breakdown

        Args:
            image: OpenCV grayscale image

        Returns:
            dict with merged extracted_text, engine_results breakdown, and metadata
        """
        print("\n" + "="*70)
        print("🔗 UNIFIED OCR MODE - Running All Available Engines")
        print("="*70)

        engine_results = {}
        all_texts = []  # list of (engine_name, text) tuples

        # --- Engine 1: Tesseract (always run) ---
        print("\n1️⃣  Tesseract OCR...")
        tess_result = self.extract_text(image)
        tess_text = tess_result.get('extracted_text', '').strip()
        engine_results['tesseract'] = {
            'text': tess_text,
            'length': len(tess_text),
            'available': True
        }
        if tess_text:
            all_texts.append(('tesseract', tess_text))
        print(f"   ✅ Tesseract: {len(tess_text)} chars")

        # --- Engine 2: PaddleOCR (if available) ---
        if self.paddle_ocr:
            print("\n2️⃣  PaddleOCR...")
            paddle_result = self.extract_text_paddle(image)
            paddle_text = paddle_result.get('extracted_text', '').strip()
            paddle_conf = paddle_result.get('confidence', 0)
            engine_results['paddle'] = {
                'text': paddle_text,
                'length': len(paddle_text),
                'confidence': paddle_conf,
                'available': True
            }
            if paddle_text:
                all_texts.append(('paddle', paddle_text))
            print(f"   ✅ PaddleOCR: {len(paddle_text)} chars (conf: {paddle_conf:.1f}%)")
        else:
            engine_results['paddle'] = {'available': False, 'text': '', 'length': 0}
            print("\n2️⃣  PaddleOCR: ⚠️  Not installed (skipped)")

        # --- Engine 3: Advanced OCR (if available) ---
        if self.advanced_ocr:
            print("\n3 Advanced OCR (CRAFT+CRNN)...")
            adv_result = self.extract_text_advanced(image)
            adv_text = adv_result.get('extracted_text', '').strip()
            adv_conf = adv_result.get('confidence', 0)
            engine_results['advanced'] = {
                'text': adv_text,
                'length': len(adv_text),
                'confidence': adv_conf,
                'available': True
            }
            if adv_text:
                all_texts.append(('advanced', adv_text))
            print(f"   Advanced OCR: {len(adv_text)} chars (conf: {adv_conf:.1f}%)")
        else:
            engine_results['advanced'] = {'available': False, 'text': '', 'length': 0}
            print("\n3 Advanced OCR: not installed (skipped)")

        # --- Engine 4: EasyOCR (if available) ---
        if self.easyocr_engine:
            print("\n4 EasyOCR...")
            easy_result = self.extract_text_easyocr(image)
            easy_text = easy_result.get('extracted_text', '').strip()
            easy_conf = easy_result.get('confidence', 0.0)
            engine_results['easyocr'] = {
                'text': easy_text,
                'length': len(easy_text),
                'confidence': easy_conf,
                'available': True
            }
            if easy_text:
                all_texts.append(('easyocr', easy_text))
            print(f"   EasyOCR: {len(easy_text)} chars (conf: {easy_conf:.2f})")
        else:
            engine_results['easyocr'] = {'available': False, 'text': '', 'length': 0}
            print("\n4 EasyOCR: not installed (skipped)")

        # --- Engine 5: TrOCR (if available) ---
        if self.trocr_engine:
            print("\n5 TrOCR (Microsoft)...")
            trocr_result = self.extract_text_trocr(image)
            trocr_text = trocr_result.get('extracted_text', '').strip()
            trocr_conf = trocr_result.get('confidence', 0.0)
            engine_results['trocr'] = {
                'text': trocr_text,
                'length': len(trocr_text),
                'confidence': trocr_conf,
                'available': True
            }
            if trocr_text:
                all_texts.append(('trocr', trocr_text))
            print(f"   TrOCR: {len(trocr_text)} chars")
        else:
            engine_results['trocr'] = {'available': False, 'text': '', 'length': 0}
            print("\n5 TrOCR: not installed (skipped)")

        print("\n" + "="*70)
        print("🔀 Merging results from all engines...")

        if not all_texts:
            print("   ❌ No text extracted by any engine")
            return {
                'extracted_text': '',
                'text_found': False,
                'method': 'unified',
                'engines_used': list(engine_results.keys()),
                'engine_results': engine_results,
                'text_regions': []
            }

        # Collect all lines from all engines
        # Count how many engines produced each line (normalized)
        from collections import defaultdict
        line_votes = defaultdict(int)   # line -> vote count
        line_sources = defaultdict(set) # line -> set of engine names

        for engine_name, text in all_texts:
            for line in text.split('\n'):
                line = line.strip()
                if len(line) > 2:  # skip very short noise
                    line_votes[line] += 1
                    line_sources[line].add(engine_name)

        # Sort lines: multi-engine agreement first, then by length
        sorted_lines = sorted(
            line_votes.keys(),
            key=lambda l: (line_votes[l], len(l)),
            reverse=True
        )

        # Build merged text (deduplicated, best-quality lines first)
        seen_normalized = set()
        merged_lines = []
        for line in sorted_lines:
            normalized = ' '.join(line.lower().split())
            if normalized not in seen_normalized:
                seen_normalized.add(normalized)
                merged_lines.append(line)

        merged_text = '\n'.join(merged_lines)

        # Also keep the longest single-engine result as fallback
        longest_text = max(all_texts, key=lambda x: len(x[1]))[1]
        if len(longest_text) > len(merged_text):
            merged_text = longest_text

        engines_used = [name for name, _ in all_texts]
        print(f"   ✅ Merged {len(merged_lines)} unique lines from {len(engines_used)} engine(s)")
        print(f"   📝 Final text: {len(merged_text)} characters")
        print("="*70 + "\n")

        return {
            'extracted_text': merged_text,
            'text_found': bool(merged_text.strip()),
            'method': 'unified',
            'engines_used': engines_used,
            'engine_results': engine_results,
            'text_regions': tess_result.get('text_regions', [])  # use Tesseract regions
        }

    def load_yolo_idcard(self):
        """
        Load the trained YOLOv8n ID card detection model.
        Falls back to None (heuristic will be used) if model not found.
        """
        if not YOLO_AVAILABLE:
            return None
        # Look for the best.pt produced by train_yolo_idcard.py
        candidates = [
            os.path.join(os.path.dirname(__file__),
                         "runs", "detect", "yolo_idcard_runs", "idcard_v1", "weights", "best.pt"),
            os.path.join(os.path.dirname(__file__),
                         "yolo_idcard_runs", "idcard_v1", "weights", "best.pt"),
        ]
        for path in candidates:
            if os.path.exists(path):
                try:
                    model = YOLO(path)
                    print(f"\u2705 YOLOv8 ID card detector loaded: {path}")
                    return model
                except Exception as e:
                    print(f"\u26a0\ufe0f  Failed to load YOLO model: {e}")
        print("\u26a0\ufe0f  YOLOv8 ID card model not found, using heuristic fallback.")
        return None

    def detect_qr_codes(self, image):
        """
        Detect and decode QR codes and barcodes in an image.

        Pass 1: OpenCV QRCodeDetector (multi-scale)
        Pass 2: pyzbar if available
        Pass 3: 3× upscale retry
        Pass 4: Morphology / contour-hierarchy QR finder pattern detector
                (pure OpenCV, no extra DLLs — always works)
        """
        result = {'qr_detected': False, 'qr_count': 0, 'qr_codes': []}

        # ── Helpers ────────────────────────────────────────────────────────
        def _add_if_new(bbox, data='', method=''):
            """Add a QR result only if not already recorded at this location."""
            for q in result['qr_codes']:
                if abs(q['bbox'][0] - bbox[0]) < 30 and abs(q['bbox'][1] - bbox[1]) < 30:
                    return
            result['qr_codes'].append({'data': data, 'bbox': bbox,
                                       'points': [], 'method': method})

        def _prep_gray(img):
            """Return a well-preprocessed grayscale image."""
            if len(img.shape) == 3:
                g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                g = img.copy()
            # CLAHE for contrast
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            g = clahe.apply(g)
            # Sharpen
            kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
            g = cv2.filter2D(g, -1, kernel)
            return g

        # Ensure we have BGR
        if len(image.shape) == 2:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            bgr = image.copy()

        gray = _prep_gray(bgr)

        # ── Pass 1: OpenCV QRCodeDetector ─────────────────────────────────
        for scale in [1.0, 2.0, 3.0]:
            try:
                if scale == 1.0:
                    g_use = gray
                else:
                    h_, w_ = gray.shape[:2]
                    g_use = cv2.resize(gray, (int(w_*scale), int(h_*scale)),
                                       interpolation=cv2.INTER_CUBIC)
                detector = cv2.QRCodeDetector()

                # Try detectAndDecodeMulti first
                try:
                    ok, decoded_list, points_list, _ = detector.detectAndDecodeMulti(g_use)
                    if ok and points_list is not None and len(points_list) > 0:
                        # CRITICAL FIX: decoded_list may be () even when QR is detected
                        # Pad decoded_list with empty strings if shorter than points_list
                        dec_padded = list(decoded_list) if decoded_list else []
                        while len(dec_padded) < len(points_list):
                            dec_padded.append('')
                        for decoded, pts in zip(dec_padded, points_list):
                            if pts is not None and pts.size >= 8:
                                pts_i = (pts / scale).astype(int)
                                xs, ys = pts_i[:, 0], pts_i[:, 1]
                                x, y = int(xs.min()), int(ys.min())
                                w, h = int(xs.max()-xs.min()), int(ys.max()-ys.min())
                                if w > 10 and h > 10:
                                    _add_if_new((x, y, w, h), decoded or '',
                                                f'opencv_multi_x{scale}')
                except Exception:
                    pass

                # Also try single-QR detect (more reliable for 1 QR code)
                try:
                    decoded_s, pts_s, _ = detector.detectAndDecode(g_use)
                    if pts_s is not None and pts_s.size >= 8:
                        pts_i = (pts_s.reshape(-1, 2) / scale).astype(int)
                        xs, ys = pts_i[:, 0], pts_i[:, 1]
                        x, y = int(xs.min()), int(ys.min())
                        w, h = int(xs.max()-xs.min()), int(ys.max()-ys.min())
                        if w > 10 and h > 10:
                            _add_if_new((x, y, w, h), decoded_s or '',
                                        f'opencv_single_x{scale}')
                except Exception:
                    pass

            except Exception as e:
                print(f"OpenCV QR pass ({scale}x) error: {e}")


        # ── Pass 2: pyzbar ─────────────────────────────────────────────────
        for scale in [1.0, 2.0]:
            try:
                from pyzbar import pyzbar
                if scale == 1.0:
                    g_use = gray
                else:
                    h_, w_ = gray.shape[:2]
                    g_use = cv2.resize(gray, (int(w_*scale), int(h_*scale)),
                                       interpolation=cv2.INTER_CUBIC)
                # Try multiple thresholds for better decode
                for thresh_val in [None, 128, 80, 160]:
                    if thresh_val is None:
                        to_scan = g_use
                    else:
                        _, to_scan = cv2.threshold(g_use, thresh_val, 255, cv2.THRESH_BINARY)
                    codes = pyzbar.decode(to_scan)
                    for code in codes:
                        rect = code.rect
                        data_str = code.data.decode('utf-8', errors='replace') if code.data else ''
                        x = int(rect.left / scale); y = int(rect.top / scale)
                        w = int(rect.width / scale); h = int(rect.height / scale)
                        if w > 10 and h > 10:
                            _add_if_new((x, y, w, h), data_str, f'pyzbar_x{scale}_t{thresh_val}')
            except ImportError:
                break
            except Exception as e:
                print(f"pyzbar error (scale={scale}): {e}")

        # ── Pass 3 / Pass 4: Morphology — always runs as final safety net ──
        # QR codes have 3 finder patterns: each is a square inside a square
        # inside a square (3-level contour nesting). We detect those patterns
        # and group nearby ones to form a bounding box around the QR.
        for scale in [1.0, 2.0, 3.0]:
            try:
                if scale == 1.0:
                    g_use = gray.copy()
                else:
                    h_, w_ = gray.shape[:2]
                    g_use = cv2.resize(gray, (int(w_*scale), int(h_*scale)),
                                       interpolation=cv2.INTER_CUBIC)

                # Multiple threshold strategies
                thresh_imgs = []
                _, tt = cv2.threshold(g_use, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                thresh_imgs.append(tt)
                thresh_imgs.append(cv2.adaptiveThreshold(
                    g_use, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2))
                thresh_imgs.append(cv2.adaptiveThreshold(
                    g_use, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2))

                for thresh in thresh_imgs:
                    # Find contours with hierarchy
                    contours, hierarchy = cv2.findContours(
                        thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                    if hierarchy is None or len(contours) == 0:
                        continue

                    hierarchy = hierarchy[0]  # shape: (N, 4) — next, prev, child, parent

                    # Find "finder pattern" contours: contours which have a child
                    # that itself has a child (3-level nesting)
                    finder_centers = []
                    for i, h in enumerate(hierarchy):
                        child = h[2]
                        if child < 0:
                            continue
                        grandchild = hierarchy[child][2]
                        if grandchild < 0:
                            continue
                        # This contour has a grandchild — potential QR finder pattern
                        M = cv2.moments(contours[i])
                        if M['m00'] == 0:
                            continue
                        cx = int(M['m10'] / M['m00'])
                        cy = int(M['m01'] / M['m00'])
                        area = cv2.contourArea(contours[i])
                        if area < 50:
                            continue
                        finder_centers.append((cx, cy, area))

                    if len(finder_centers) < 3:
                        continue

                    # Sort by area desc, take top candidates
                    finder_centers.sort(key=lambda x: x[2], reverse=True)
                    candidates = finder_centers[:min(9, len(finder_centers))]

                    # Group nearby patterns — QR finder patterns are clustered together.
                    # We require all 3 to lie within a reasonable distance (< 60 % of
                    # the image diagonal) so scattered false positives are ignored.
                    from itertools import combinations
                    img_diag = (g_use.shape[0]**2 + g_use.shape[1]**2) ** 0.5
                    best_group = None
                    best_area = 0
                    for trio in combinations(range(len(candidates)), 3):
                        pts3 = [candidates[t] for t in trio]
                        xs3 = [p[0] for p in pts3]
                        ys3 = [p[1] for p in pts3]
                        span = max(max(xs3)-min(xs3), max(ys3)-min(ys3))
                        total_area = sum(p[2] for p in pts3)
                        # Require patterns to be close enough to belong to one QR.
                        # span should be < 50 % of image diagonal.
                        if span < 20 or span > img_diag * 0.50:
                            continue
                        if total_area > best_area:
                            best_area = total_area
                            best_group = (xs3, ys3, span)

                    if best_group is None:
                        continue

                    xs3, ys3, span = best_group
                    # Build a tight bounding box: pad by 35 % of span (not 50 %),
                    # and cap the final dimension at 2.5 × span to avoid giant boxes.
                    pad = int(span * 0.35)
                    x = max(0, int(min(xs3)) - pad)
                    y = max(0, int(min(ys3)) - pad)
                    xr = min(g_use.shape[1], int(max(xs3)) + pad)
                    yr = min(g_use.shape[0], int(max(ys3)) + pad)
                    w = xr - x; h = yr - y
                    # Safety guard: reject if bbox is unreasonably large.
                    max_dim = int(span * 2.5)
                    if w < 20 or h < 20 or w > max_dim or h > max_dim:
                        continue

                    # Scale back to original coordinates
                    x = int(x / scale); y = int(y / scale)
                    w = int(w / scale); h = int(h / scale)
                    # Absolute size guard in original image coords:
                    # a real QR code shouldn't span more than 25 % of the image
                    orig_h, orig_w = bgr.shape[:2]
                    if w > orig_w * 0.25 or h > orig_h * 0.25:
                        continue
                    _add_if_new((x, y, w, h), '', f'morph_x{scale}')

            except Exception as e:
                print(f"Morphology QR pass ({scale}x) error: {e}")

        result['qr_detected'] = len(result['qr_codes']) > 0
        result['qr_count'] = len(result['qr_codes'])

        if result['qr_detected']:
            print(f"   ✅ QR/Barcode detected: {result['qr_count']} code(s)")
            for qr in result['qr_codes']:
                preview = qr['data'][:60] + '...' if len(qr['data']) > 60 else qr['data']
                print(f"      → [{qr['method']}] bbox={qr['bbox']} data={repr(preview)}")
        else:
            print("   ❌ No QR/Barcode detected")

        return result



    def detect_id_card_objects(self, image):

        """
        Stage 4: ID Card Object Detection — YOLOv8n (deep learning) with heuristic fallback.

        Primary: YOLOv8n trained on 620 synthetic ID card images (mAP50 99.5%)
        Fallback: Canny edge detection + aspect ratio heuristic (original method)

        Args:
            image (numpy.ndarray): Grayscale or BGR image

        Returns:
            dict: {
                'id_card_detected': bool,
                'card_like_objects': int,
                'confidence': str,
                'method': str,
                'detections': list of {bbox, conf}
            }
        """
        # ── YOLOv8 path ──────────────────────────────────────────
        if self.yolo_idcard is not None:
            try:
                # YOLO expects BGR color image
                if len(image.shape) == 2:   # grayscale → BGR
                    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                else:
                    bgr = image

                results = self.yolo_idcard(bgr, verbose=False, conf=0.35)
                detections = []
                for r in results:
                    for box in r.boxes:
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                        detections.append({'bbox': (x1, y1, x2, y2), 'conf': conf})

                n = len(detections)
                return {
                    'id_card_detected': n > 0,
                    'card_like_objects': n,
                    'confidence': 'High (YOLOv8)' if n > 0 else 'None',
                    'method': 'YOLOv8n',
                    'detections': detections,
                }
            except Exception as e:
                print(f"\u26a0\ufe0f  YOLO inference error: {e} — falling back to heuristic")

        # ── Heuristic fallback (original Canny method) ───────────
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        card_like_count = 0
        image_area = gray.shape[0] * gray.shape[1]

        for contour in contours:
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = w / h if h > 0 else 0
                area_pct = (w * h / image_area) * 100
                if (1.4 <= aspect_ratio <= 1.8 and area_pct > 8) or \
                   (0.55 <= aspect_ratio <= 0.75 and area_pct > 8):
                    card_like_count += 1

        return {
            'id_card_detected': card_like_count > 0,
            'card_like_objects': card_like_count,
            'confidence': 'Medium (Heuristic)' if card_like_count > 0 else 'None',
            'method': 'Heuristic',
            'detections': [],
        }

    def detect_id_card_from_text(self, extracted_text):
        """
        Fallback: detect ID card by checking for ID card keywords in OCR extracted text.
        Matches keywords like 'B.Tech', 'Reg No', 'Student ID', 'Pin:', etc.
        Requires PERSONAL identifier keywords — NOT just institution/brochure text.
        """
        if not extracted_text:
            return False

        text_lower = extracted_text.lower()

        # --- Anti-keywords: if these appear it is likely a brochure/document, not an ID card ---
        # A personal ID card won't have website/email/accreditation text like this.
        anti_keywords = [
            'www.', 'http', 'info@', 'accredited', 'gsaaa accredited',
            'iso 9001', 'affiliated to apj', 'affiliated to ktu',
            'inchakundu', 'mupliyam',  # specific brochure addresses
        ]
        if any(ak in text_lower for ak in anti_keywords):
            return False

        # Strong personal-ID keywords (e.g. student/employee ID cards)
        personal_id_keywords = [
            'reg no', 'reg. no', 'roll no', 'employee id', 'id card',
            'student id', 'year of study',
            'aadhar', 'aadhaar', 'voter id', 'driving licence',
            'ministry of', 'government of india',
            'date of birth', 'dob', 'valid upto', 'valid till',
        ]

        # Weaker context keywords (institution alone is not enough)
        context_keywords = [
            'student', 'b.tech', 'btech', 'm.tech', 'mtech', 'b.sc', 'bca', 'mca',
            'department', 'ph:', 'ph.:', 'phone:', 'pin:',
        ]

        personal_matches = sum(1 for kw in personal_id_keywords if kw in text_lower)
        context_matches = sum(1 for kw in context_keywords if kw in text_lower)

        # Require at least 1 strong personal-ID keyword + 2 context keywords,
        # OR at least 3 strong personal-ID keywords on their own.
        return (personal_matches >= 1 and context_matches >= 2) or (personal_matches >= 3)
    
    def extract_exif_metadata(self, image_path):
        """
        Stage 5: EXIF Metadata Extraction
        
        EXIF (Exchangeable Image File Format):
        - Metadata embedded in image files
        - Contains: Camera model, GPS coordinates, timestamp, etc.
        - Privacy risk: Location data can reveal home address
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            dict: {
                'metadata_found': bool,
                'gps_data': dict or None,
                'camera_info': dict,
                'timestamp': str or None
            }
        """
        try:
            # Open image with PIL to access EXIF
            image = Image.open(image_path)
            exif_data = image._getexif()
            
            if not exif_data:
                return {
                    'metadata_found': False,
                    'gps_data': None,
                    'camera_info': {},
                    'timestamp': None
                }
            
            # Extract readable EXIF tags
            metadata = {}
            for tag_id, value in exif_data.items():
                tag = TAGS.get(tag_id, tag_id)
                metadata[tag] = value
            
            # Extract GPS data (privacy-sensitive!)
            gps_data = None
            if 'GPSInfo' in metadata:
                gps_data = metadata['GPSInfo']
            
            # Extract camera information
            camera_info = {
                'make': metadata.get('Make', 'Unknown'),
                'model': metadata.get('Model', 'Unknown'),
                'software': metadata.get('Software', 'Unknown')
            }
            
            # Extract timestamp
            timestamp = metadata.get('DateTime', None)
            
            return {
                'metadata_found': True,
                'gps_data': gps_data,
                'camera_info': camera_info,
                'timestamp': timestamp
            }
            
        except Exception as e:
            return {
                'metadata_found': False,
                'gps_data': None,
                'camera_info': {},
                'timestamp': None
            }
    
    def calculate_image_risk_score(self, face_result, text_result, id_card_result, exif_result):
        """
        Stage 6: Risk Score Calculation
        
        Risk factors:
        1. Face detected = Privacy risk (facial recognition possible)
        2. Text found = May contain PII
        3. ID card detected = High privacy risk
        4. GPS metadata = Location privacy risk
        
        Scoring:
        - Each factor contributes to overall risk
        - Weighted by severity
        
        Args:
            face_result, text_result, id_card_result, exif_result (dict): Detection results
            
        Returns:
            str: 'Low', 'Medium', or 'High'
        """
        risk_points = 0
        
        # Face detection adds risk
        if face_result['face_detected']:
            risk_points += 2
        
        # Text adds moderate risk (might contain PII)
        if text_result['text_found']:
            risk_points += 1
        
        # ID card is high risk
        if id_card_result['id_card_detected']:
            risk_points += 3
        
        # GPS metadata is high risk
        if exif_result['gps_data']:
            risk_points += 3
        
        # General metadata adds minor risk
        if exif_result['metadata_found']:
            risk_points += 1
        
        # Calculate overall risk
        if risk_points >= 5:
            return 'HIGH'
        elif risk_points >= 2:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def analyze_image(self, image_path, ocr_engine='unified'):
        """
        Complete image analysis pipeline.
        
        Pipeline:
        1. Preprocess image
        2. Detect faces
        3. Extract text (OCR)
        4. Detect ID card objects
        4.5 Detect QR codes / barcodes
        5. Extract EXIF metadata
        6. Calculate risk score
        
        Args:
            image_path (str): Path to image file
            ocr_engine (str): OCR engine to use - 'tesseract', 'paddle', or 'both'
            
        Returns:
            dict: Complete analysis results
        """
        print(f"\n{'='*70}")
        print("IMAGE ANALYSIS - AI/ML MODULE")
        print(f"{'='*70}")
        print(f"Analyzing: {os.path.basename(image_path)}")
        print(f"OCR Engine: {ocr_engine.upper()}\n")
        
        # Stage 1: Preprocessing
        print("📐 Stage 1: Preprocessing image...")
        original, grayscale, normalized = self.preprocess_image(image_path)
        print("   ✅ Image preprocessed\n")
        
        # Stage 2: Face Detection
        print("👤 Stage 2: Detecting faces (Haar Cascade)...")
        face_result = self.detect_faces(grayscale)
        print(f"   {'✅' if face_result['face_detected'] else '❌'} Faces detected: {face_result['face_count']}\n")
        
        # Stage 3: Text Extraction (using selected OCR engine)
        print(f"📝 Stage 3: Extracting text (OCR - {ocr_engine.upper()})...")
        if ocr_engine == 'unified':
            text_result = self.extract_text_unified(grayscale)
        elif ocr_engine == 'easyocr' and self.easyocr_engine:
            text_result = self.extract_text_easyocr(grayscale)
        elif ocr_engine == 'trocr' and self.trocr_engine:
            text_result = self.extract_text_trocr(grayscale)
        elif ocr_engine == 'advanced' and self.advanced_ocr:
            text_result = self.extract_text_advanced(grayscale)
        elif ocr_engine == 'paddle' and self.paddle_ocr:
            text_result = self.extract_text_paddle(grayscale)
        elif ocr_engine == 'both':
            text_result = self.extract_text_hybrid(grayscale)
        else:  # Default to tesseract
            text_result = self.extract_text(grayscale)
        print(f"   {'✅' if text_result.get('text_found', False) else '❌'} Text extracted: {len(text_result.get('extracted_text', ''))} characters\n")

        # --- Cross-validation: suppress false face detections on brochures/documents ---
        # If the face detector triggered BUT the OCR text looks like a brochure/letterhead
        # (not a personal ID card), clear the face detection to avoid false alarms.
        if face_result['face_detected']:
            extracted_for_check = text_result.get('extracted_text', '').lower()
            # Anti-keywords that indicate a printed brochure, not an ID card with a photo
            brochure_anti_kw = [
                'www.', 'http', 'info@', '.ac.in', '.edu', '.org',
                'iso 9001', 'gsaaa', 'accredited',
                'affiliated to apj', 'affiliated to ktu',
                'inchakundu', 'mupliyam',
            ]
            is_brochure = any(kw in extracted_for_check for kw in brochure_anti_kw)
            if is_brochure:
                print("   ℹ️  Face detection suppressed: image looks like a brochure/document, not an ID card.")
                face_result['face_detected'] = False
                face_result['face_count'] = 0
                face_result['faces'] = []
                face_result['confidence'] = 'Suppressed (brochure detected)'

        # Stage 4: ID Card Detection (shape + text-based fallback)
        print("🪪 Stage 4: Detecting ID card-like objects...")
        id_card_result = self.detect_id_card_objects(grayscale)
        
        # Fallback: if shape heuristic didn't detect it, check OCR text for ID card keywords
        if not id_card_result['id_card_detected']:
            extracted = text_result.get('extracted_text', '')
            if self.detect_id_card_from_text(extracted):
                id_card_result['id_card_detected'] = True
                id_card_result['confidence'] = 'Medium (text-based)'
        
        print(f"   {'✅' if id_card_result['id_card_detected'] else '❌'} ID card detected (objects: {id_card_result['card_like_objects']})\n")

        # Stage 4.5: QR Code / Barcode Detection
        print("📷 Stage 4.5: Detecting QR codes and barcodes...")
        qr_result = self.detect_qr_codes(original)
        print(f"   {'✅' if qr_result['qr_detected'] else '❌'} QR codes detected: {qr_result['qr_count']}\n")

        # Face Blur Warning: face + ID card together is a HIGH privacy risk
        # Also warn if a QR code was found (QR may encode PII)
        face_blur_warning = False
        face_blur_message = ""
        if face_result['face_detected'] and id_card_result['id_card_detected']:
            face_blur_warning = True
            face_blur_message = (
                f"⚠️  FACE + ID CARD DETECTED: This image contains {face_result['face_count']} "
                f"face(s) alongside an ID card. Faces can be used for biometric identification. "
                f"Strongly recommend blurring or cropping the face before sharing this image."
            )
            print(f"   🚨 {face_blur_message}\n")
        if qr_result['qr_detected']:
            face_blur_warning = True
            qr_warn = (
                f"⚠️  QR CODE DETECTED: Found {qr_result['qr_count']} QR/barcode(s). "
                f"QR codes can encode personal data (roll numbers, URLs, IDs). "
                f"Blur or remove QR codes before sharing this image."
            )
            face_blur_message = (face_blur_message + ' | ' + qr_warn).strip(' | ')
            print(f"   🚨 {qr_warn}\n")

        
        # Stage 5: EXIF Metadata
        print("📊 Stage 5: Extracting EXIF metadata...")
        exif_result = self.extract_exif_metadata(image_path)
        print(f"   {'✅' if exif_result['metadata_found'] else '❌'} Metadata found: {exif_result['metadata_found']}\n")
        
        # Stage 6: Risk Scoring
        print("⚖️  Stage 6: Calculating risk score...")
        image_risk_score = self.calculate_image_risk_score(
            face_result, text_result, id_card_result, exif_result
        )
        print(f"   🎯 Image Risk Score: {image_risk_score}\n")
        
        print(f"{'='*70}")
        print("✅ IMAGE ANALYSIS COMPLETE")
        print(f"{'='*70}\n")
        
        # Return complete results
        return {
            'face_detected': face_result['face_detected'],
            'face_count': face_result['face_count'],
            'extracted_text': text_result['extracted_text'],
            'text_found': text_result['text_found'],
            'text_regions_count': len(text_result['text_regions']),
            'id_card_detected': id_card_result['id_card_detected'],
            'metadata_found': exif_result['metadata_found'],
            'gps_data_present': exif_result['gps_data'] is not None,
            'camera_info': exif_result['camera_info'],
            'image_risk_score': image_risk_score,
            'face_blur_warning': face_blur_warning,
            'face_blur_message': face_blur_message,
            # QR code results
            'qr_detected': qr_result['qr_detected'],
            'qr_count': qr_result['qr_count'],
            'qr_codes': qr_result['qr_codes'],
            'detailed_results': {
                'faces': face_result,
                'text': text_result,
                'id_card': id_card_result,
                'qr': qr_result,
                'exif': exif_result
            }
        }



# Test the module when run directly
if __name__ == "__main__":
    analyzer = ImageAnalyzer()
    
    # Test with sample image if available
    test_image = "test_image.jpg"
    
    if os.path.exists(test_image):
        result = analyzer.analyze_image(test_image)
        
        # Display results
        print("\n📋 ANALYSIS RESULTS:")
        print("=" * 70)
        print(f"Face Detected: {result['face_detected']} (Count: {result['face_count']})")
        print(f"Text Found: {result['text_found']}")
        print(f"ID Card Detected: {result['id_card_detected']}")
        print(f"Metadata Found: {result['metadata_found']}")
        print(f"GPS Data Present: {result['gps_data_present']}")
        print(f"\n🎯 IMAGE RISK SCORE: {result['image_risk_score']}")
        
        if result['text_found']:
            print(f"\n📝 Extracted Text Preview:")
            print("-" * 70)
            print(result['extracted_text'][:500])  # First 500 characters
        
        # Save to JSON
        with open('image_analysis_result.json', 'w') as f:
            json.dump(result, f, indent=2, default=str)
        print("\n💾 Results saved to: image_analysis_result.json")
        
    else:
        print(f"ℹ️  Test image '{test_image}' not found.")
        print("   Place a test image in the current directory to test the module.")
