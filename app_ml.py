"""
Digital Footprint Analyzer - Web Application
AI/ML Module Integration

A Flask web app that provides a beautiful interface for:
- Image upload and analysis
- Text input and analysis
- Risk visualization
- Detailed recommendations
"""

from flask import Flask, render_template, request, jsonify
import os
import uuid
from werkzeug.utils import secure_filename
import json
import numpy as np

# Import our AI/ML modules
from image_module import ImageAnalyzer
from text_module import TextAnalyzer
from risk_engine import RiskEngine

app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize AI/ML components
print("🚀 Initializing AI/ML components...")
image_analyzer = ImageAnalyzer()
text_analyzer = TextAnalyzer()
risk_engine = RiskEngine()
print("✅ AI/ML components ready!")


def convert_to_json_serializable(obj):
    """
    Convert numpy/Python types to JSON-serializable types.
    Handles: numpy bool, int, float, arrays, and nested dicts/lists.
    """
    if isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_json_serializable(item) for item in obj)
    else:
        return obj


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS



@app.route('/')
def index():
    """Main page."""
    return render_template('ml_analyzer.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Main analysis endpoint.
    Accepts image file and/or text input.
    Returns JSON with risk assessment.
    """
    try:
        # Get inputs
        image_file = request.files.get('image')
        text_input = request.form.get('text', '').strip()
        
        # Validate inputs
        if not image_file and not text_input:
            return jsonify({
                'success': False,
                'error': 'Please provide an image or text to analyze'
            }), 400
        
        # Process image if provided
        image_result = None
        image_path = None
        unique_filename = ''
        extracted_text = ""
        
        if image_file and image_file.filename:
            if not allowed_file(image_file.filename):
                return jsonify({
                    'success': False,
                    'error': 'Invalid file type. Allowed: PNG, JPG, JPEG, GIF, BMP'
                }), 400
            
            # Save uploaded file
            filename = secure_filename(image_file.filename)
            unique_filename = f"{uuid.uuid4()}_{filename}"
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            image_file.save(image_path)
            
            # Get OCR engine selection (default to tesseract)
            ocr_engine = request.form.get('ocr_engine', 'unified')
            
            # Analyze image with selected OCR engine
            print(f"📸 Analyzing image: {filename}")
            print(f"🔧 OCR Engine: {ocr_engine.upper()}")
            image_result = image_analyzer.analyze_image(image_path, ocr_engine=ocr_engine)
            extracted_text = image_result.get('extracted_text', '')
        else:
            # No image - create empty result
            image_result = {
                'face_detected': False,
                'face_count': 0,
                'extracted_text': '',
                'text_found': False,
                'id_card_detected': False,
                'metadata_found': False,
                'gps_data_present': False,
                'image_risk_score': 'LOW'
            }
        
        # Process text
        combined_text = ""
        if extracted_text:
            combined_text += extracted_text
        if text_input:
            if combined_text:
                combined_text += "\n\n"
            combined_text += text_input
        
        # Analyze text
        if combined_text.strip():
            print(f"📝 Analyzing text ({len(combined_text)} characters)")
            text_result = text_analyzer.analyze_text(combined_text)
        else:
            print("ℹ️  No text to analyze")
            text_result = text_analyzer._empty_report()
        
        # Generate risk assessment
        print("⚖️  Generating risk assessment")
        risk_report = risk_engine.generate_risk_report(image_result, text_result)
        
        # NOTE: we keep the uploaded file so the /blur endpoint can process it later.
        # It will be cleaned up by the OS or a scheduled job.
        
        pii = text_result.get('pii_detected', {})
        # Convert all results to JSON-serializable format
        response_data = {
            'success': True,
            'uploaded_filename': unique_filename,
            'results': {
                'overall_risk': risk_report['overall_assessment'],
                'image_analysis': image_result,
                'text_analysis': {
                    'pii_detected': pii,
                    'total_pii_count': text_result.get('total_pii_count', 0),
                    'toxic_content': text_result.get('toxic_content', {}),
                    'risk_scores': text_result.get('risk_summary', {})
                },
                'detailed_scores': risk_report['detailed_scores'],
                'recommendations': risk_report['recommendations'],
                'summary': risk_report['summary'],
                # Alerts
                'face_blur_warning': image_result.get('face_blur_warning', False),
                'face_blur_message': image_result.get('face_blur_message', ''),
                # QR Code detection results
                'qr_detected': image_result.get('qr_detected', False),
                'qr_count': image_result.get('qr_count', 0),
                'qr_codes': [
                    {
                        'data': qr.get('data', ''),
                        'bbox': qr.get('bbox'),
                        'method': qr.get('method', ''),
                    }
                    for qr in image_result.get('qr_codes', [])
                ],
                # Add detailed information for display
                'detailed_info': {
                    'extracted_text': image_result.get('extracted_text', ''),
                    'text_length': len(image_result.get('extracted_text', '')),
                    'combined_text': combined_text,
                    'pii_breakdown': {
                        'phone_numbers': pii.get('phone_numbers', []),
                        'emails': pii.get('emails', []),
                        'locations': pii.get('locations', []),
                        'aadhar': pii.get('aadhar', []),
                        'pan': pii.get('pan', []),
                        'dob': pii.get('dob', []),
                        'gender': pii.get('gender', []),
                        'names': pii.get('names', []),
                        'courses': pii.get('courses', []),
                        'organizations': pii.get('organizations', []),
                        # Government IDs
                        'driving_license': pii.get('driving_license', []),
                        # New fields
                        'mrz': pii.get('mrz', []),
                        'mrz_parsed': pii.get('mrz_parsed', {}),
                        'bank_card_numbers': pii.get('bank_card_numbers', []),
                        'bank_card_expiry': pii.get('bank_card_expiry', []),
                        'bank_card_cvv': pii.get('bank_card_cvv', []),
                        # Bank details
                        'bank_account_numbers': pii.get('bank_account_numbers', []),
                        'ifsc_codes': pii.get('ifsc_codes', []),
                        'address': pii.get('address', ''),
                        'address_components': pii.get('address_components', {}),
                    }
                }
            }
        }

        
        # Convert to JSON-serializable types
        response_data = convert_to_json_serializable(response_data)
        
        # Return results
        return jsonify(response_data)
    
    except Exception as e:
        print(f"❌ Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'success': False,
            'error': f'Analysis failed: {str(e)}'
        }), 500


@app.route('/blur/<filename>', methods=['GET'])
def blur_image(filename):
    """
    Blur ALL detected PII regions in the uploaded image:
      - Detected faces (MediaPipe / Haar Cascade)
      - Text regions containing: Aadhar, PAN, phone, email, name,
        driving licence, bank card/account, IFSC, DOB, address, etc.
    Returns the redacted image as a downloadable PNG.
    """
    import cv2
    import pytesseract
    from flask import send_file
    import io, re

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
    if not os.path.exists(filepath):
        return jsonify({'success': False, 'error': 'Image not found'}), 404

    try:
        # ── 1. Load image ──────────────────────────────────────────────────
        img = cv2.imread(filepath)
        if img is None:
            return jsonify({'success': False, 'error': 'Could not read image'}), 400

        h_img, w_img = img.shape[:2]
        blurred_count = 0

        def _blur_region(image, x, y, w, h, pad=0.15):
            """Apply heavy Gaussian blur to a region with padding."""
            pad_x = int(w * pad)
            pad_y = int(h * pad)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(image.shape[1], x + w + pad_x)
            y2 = min(image.shape[0], y + h + pad_y)
            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                return
            ksize = max(31, (min(x2-x1, y2-y1) // 2))
            if ksize % 2 == 0:   # GaussianBlur requires an odd kernel size
                ksize += 1
            image[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (ksize, ksize), 30)

        def _blur_qr_region(image, x, y, w, h):
            """Extra-heavy blur for QR/barcode regions — makes them truly unreadable."""
            pad_x = int(w * 0.12)
            pad_y = int(h * 0.12)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(image.shape[1], x + w + pad_x)
            y2 = min(image.shape[0], y + h + pad_y)
            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                return
            # Use a bigger minimum ksize (51) and higher sigma (60) for QR codes.
            ksize = max(51, (min(x2-x1, y2-y1) // 2))
            if ksize % 2 == 0:
                ksize += 1
            blurred = cv2.GaussianBlur(roi, (ksize, ksize), 60)
            # Apply twice for extra destruction of QR pattern.
            blurred = cv2.GaussianBlur(blurred, (ksize, ksize), 60)
            image[y1:y2, x1:x2] = blurred

        # ── 2. Blur detected faces ─────────────────────────────────────────
        face_result = image_analyzer.detect_faces(img)
        for (fx, fy, fw, fh) in face_result.get('faces', []):
            _blur_region(img, fx, fy, fw, fh, pad=0.20)
            blurred_count += 1
        print(f"  Faces blurred: {blurred_count}")

        # ── 2.5 Blur QR codes and barcodes ────────────────────────────────
        qr_result = image_analyzer.detect_qr_codes(img)
        qr_pii_strings = []   # PII decoded from inside QR codes
        for qr in qr_result.get('qr_codes', []):
            qx, qy, qw, qh = qr['bbox']
            _blur_qr_region(img, qx, qy, qw, qh)   # extra-heavy blur for QR
            blurred_count += 1
            # Also scan the QR content for PII so it gets blurred in text too
            qr_text = qr.get('data', '')
            if qr_text:
                qr_analysis = text_analyzer.analyze_text(qr_text)
                qr_pii = qr_analysis.get('pii_detected', {})
                for key in ('phone_numbers', 'emails', 'aadhar', 'pan',
                            'driving_license', 'bank_card_numbers',
                            'bank_account_numbers', 'ifsc_codes', 'dob', 'names'):
                    for val in qr_pii.get(key, []):
                        clean = re.sub(r'[\s\-\*]', '', str(val)).lower()
                        if clean and len(clean) >= 4:
                            qr_pii_strings.append(clean)
        print(f"  QR codes blurred: {qr_result.get('qr_count', 0)}")

        # ── 3. OCR to get word-level bounding boxes ────────────────────────
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # CLAHE for better OCR on blurred/low-contrast docs
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)

        ocr_data = pytesseract.image_to_data(
            gray_eq,
            output_type=pytesseract.Output.DICT,
            config='--psm 6 --oem 3'
        )

        # Collect all words with their bounding boxes (confidence > 30)
        word_boxes = []
        n = len(ocr_data['text'])
        for i in range(n):
            word = ocr_data['text'][i].strip()
            conf = int(ocr_data['conf'][i])
            if word and conf > 30:
                word_boxes.append({
                    'text': word,
                    'x': ocr_data['left'][i],
                    'y': ocr_data['top'][i],
                    'w': ocr_data['width'][i],
                    'h': ocr_data['height'][i],
                    'block': ocr_data['block_num'][i],
                    'par': ocr_data['par_num'][i],
                    'line': ocr_data['line_num'][i],
                })

        # Build full OCR text for PII detection
        full_text = ' '.join(ocr_data['text'])

        # ── 4. Detect PII in the text ──────────────────────────────────────
        analysis = text_analyzer.analyze_text(full_text)
        pii = analysis.get('pii_detected', {})

        # ── Brochure/document check ─────────────────────────────────────────
        # If the image text looks like a college brochure, printed stationery,
        # or any non-personal document, skip name-based and address-based blurring
        # to avoid blurring random parts of the document.
        full_text_lower = full_text.lower()
        brochure_anti_kw = [
            'www.', 'http', 'info@', '.ac.in', '.edu', '.org',
            'iso 9001', 'gsaaa', 'accredited', 'practical record',
            'affiliated to apj', 'affiliated to ktu',
            'inchakundu', 'mupliyam', 'college of engineering',
        ]
        is_brochure_doc = any(kw in full_text_lower for kw in brochure_anti_kw)
        if is_brochure_doc:
            print("  ℹ️  Brochure/document detected — skipping name & address blurring")

        # Build flat list of all detected PII strings
        pii_strings = []
        # Keys to always redact (hard PII — never skip these)
        hard_pii_keys = ('phone_numbers', 'emails', 'aadhar', 'pan',
                         'driving_license', 'bank_card_numbers',
                         'bank_account_numbers', 'ifsc_codes', 'dob')
        # Keys to skip on brochures (soft PII — high false-positive risk on documents)
        soft_pii_keys = ('names',)

        for key in hard_pii_keys:
            for val in pii.get(key, []):
                if val:
                    clean = re.sub(r'[\s\-\*]', '', str(val)).lower()
                    if clean and len(clean) >= 6:   # min length guard
                        pii_strings.append(clean)

        if not is_brochure_doc:
            for key in soft_pii_keys:
                for val in pii.get(key, []):
                    if val:
                        clean = re.sub(r'[\s\-\*]', '', str(val)).lower()
                        if clean and len(clean) >= 5:
                            pii_strings.append(clean)

        # Also add address PIN — but ONLY if not a brochure (PIN alone is low-risk on docs)
        if not is_brochure_doc:
            pin = pii.get('address_components', {}).get('pin', '')
            if pin and len(pin) == 6:
                pii_strings.append(pin)

        # Merge in PII decoded from inside QR codes
        pii_strings.extend(qr_pii_strings)
        # Deduplicate
        pii_strings = list(set(pii_strings))

        print(f"  PII strings to redact: {pii_strings}")

        # ── 5. Match OCR words to PII tokens and blur their regions ─────────
        def _word_is_pii(word_text):
            """Return True if this word is part of a PII value.
            Uses strict matching to avoid false positives on document text.
            """
            w_clean = re.sub(r'[\s\-\.]', '', word_text).lower()
            if len(w_clean) < 5:   # very short words almost never need blurring
                return False
            for ps in pii_strings:
                if len(ps) < 5:    # ignore very short PII tokens — too many false matches
                    continue
                # Exact match
                if w_clean == ps:
                    return True
                # Word token is fully contained in PII string (e.g. part of an Aadhar)
                if len(w_clean) >= 6 and w_clean in ps:
                    return True
                # PII string starts are found in the word (partial card/aadhar match)
                if len(ps) >= 8 and ps[:8] in w_clean:
                    return True
            return False

        text_blurred = 0
        for wb in word_boxes:
            if _word_is_pii(wb['text']):
                _blur_region(img, wb['x'], wb['y'], wb['w'], wb['h'], pad=0.1)
                text_blurred += 1

        print(f"  Text PII regions blurred: {text_blurred}")
        blurred_count += text_blurred

        # ── 6. Also blur full lines that contain PII patterns directly ──────
        # Group word_boxes by (block, par, line) to reconstruct lines
        from collections import defaultdict
        lines_map = defaultdict(list)
        for wb in word_boxes:
            key = (wb['block'], wb['par'], wb['line'])
            lines_map[key].append(wb)

        # PII patterns to match on raw line text
        line_pii_patterns = [
            r'\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b',          # Aadhar
            r'\b[A-Z]{5}[0-9]{4}[A-Z]\b',                    # PAN
            r'\b[6-9]\d{9}\b',                                # Mobile
            r'\b\d{10}\b',                                    # 10-digit
            r'\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b',  # Email
            r'\b[A-Z]{2}[\s\-]?\d{2}[\s\-]?\d{4}[\s\-]?\d{7}\b',       # DL
            r'\b[A-Z]{4}0[A-Z0-9]{6}\b',                     # IFSC
            r'\bAcc(?:ount)?\s*No\b',                         # Bank A/C label
            r'\b(?:\d{4}[\s\-]?){3}\d{4}\b',                 # Card number
        ]

        for key, wbs in lines_map.items():
            line_text = ' '.join(wb['text'] for wb in wbs)
            line_is_pii = any(
                re.search(pat, line_text, re.IGNORECASE)
                for pat in line_pii_patterns
            )
            if line_is_pii:
                # Blur the entire line's bounding box
                xs = [wb['x'] for wb in wbs]
                ys = [wb['y'] for wb in wbs]
                x2s = [wb['x'] + wb['w'] for wb in wbs]
                y2s = [wb['y'] + wb['h'] for wb in wbs]
                lx, ly = min(xs), min(ys)
                lw = max(x2s) - lx
                lh = max(y2s) - ly
                _blur_region(img, lx, ly, lw, lh, pad=0.08)
                blurred_count += 1

        print(f"✅ Total regions blurred in {filename}: {blurred_count}")

        # ── 7. Encode and return ───────────────────────────────────────────
        success_enc, buffer = cv2.imencode('.png', img)
        if not success_enc:
            return jsonify({'success': False, 'error': 'Failed to encode image'}), 500

        img_io = io.BytesIO(buffer.tobytes())
        img_io.seek(0)
        base_name = os.path.splitext(filename)[0]
        download_name = f"{base_name}_redacted.png"

        return send_file(
            img_io,
            mimetype='image/png',
            as_attachment=True,
            download_name=download_name
        )

    except Exception as e:
        print(f"❌ Blur/Redact error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'ml_model_loaded': text_analyzer.toxic_model is not None,
        'face_detector_loaded': image_analyzer.face_cascade is not None,
        'paddle_ocr_available': image_analyzer.paddle_ocr is not None,
        'advanced_ocr_available': image_analyzer.advanced_ocr is not None
    })


if __name__ == '__main__':
    print("\n" + "="*70)
    print("🔍 DIGITAL FOOTPRINT ANALYZER - WEB APP")
    print("="*70)
    print("🌐 Starting server...")
    print("📡 Access at: http://localhost:5000")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
