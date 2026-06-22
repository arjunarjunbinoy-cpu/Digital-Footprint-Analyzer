import cv2
import os
import sys
import numpy as np
from image_module import ImageAnalyzer

# Monkeypatch __init__ to skip model loading
def dummy_init(self):
    print("Skipping model loading for fast QR test...")
    self.yolo_idcard = None
    pass

ImageAnalyzer.__init__ = dummy_init

def _blur_region(image, x, y, w, h, pad=0.15):
    """Apply heavy Gaussian blur to a region with padding (from app_ml.py)."""
    pad_x = int(w * pad)
    pad_y = int(h * pad)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(image.shape[1], x + w + pad_x)
    y2 = min(image.shape[0], y + h + pad_y)
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return image
    # ksize must be odd
    ksize = max(31, (min(x2-x1, y2-y1) // 2) | 1)
    if ksize % 2 == 0: ksize += 1
    image[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (ksize, ksize), 30)
    return image

def test_qr_blurring(image_path):
    print(f"Testing QR blurring on: {image_path}")
    analyzer = ImageAnalyzer()
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return

    # 1. Detect QR codes
    print("Detecting QR codes...")
    qr_result = analyzer.detect_qr_codes(img)
    
    if not qr_result.get('qr_detected'):
        print("No QR codes detected.")
        # Draw a dummy rectangle to test the blurring logic itself if no QR found
        print("Falling back to dummy blur test (top-left 100x100) to verify blur intensity...")
        x, y, w, h = 10, 10, 100, 100
    else:
        print(f"Detected {qr_result['qr_count']} QR codes.")
        x, y, w, h = qr_result['qr_codes'][0]['bbox']

    # 2. Blur it
    output_img = img.copy()
    print(f"Blurring region at {(x,y,w,h)}")
    output_img = _blur_region(output_img, x, y, w, h)

    # 3. Save result
    output_path = "test_qr_blurred_result.png"
    cv2.imwrite(output_path, output_img)
    print(f"Result saved to {output_path}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_qr_blurring(sys.argv[1])
    else:
        import glob
        uploads = glob.glob('uploads/*.jpeg') + glob.glob('uploads/*.jpg')
        if uploads:
            test_qr_blurring(uploads[0])
        else:
            print("No images found in uploads folder.")
