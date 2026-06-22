"""
New PaddleOCR extraction methods to add to image_module.py
Insert these methods after the extract_text() method
"""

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
    print(f"   • Time: {tesseract_result.get('time_taken', 'N/A')}s")
    
    print(f"\n🐼 PaddleOCR:")
    print(f"   • Characters: {paddle_length}")
    print(f"   • Confidence: {paddle_confidence:.1f}%")
    print(f"   • Time: {paddle_result.get('time_taken', 'N/A')}s")
    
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
            'time': paddle_result.get('time_taken')
        }
    }
