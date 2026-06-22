import cv2
import numpy as np
from PIL import Image
import pytesseract
import os

class ImageProcessor:
    """
    Complete Image Processing Pipeline:
    Image → Resize → Grayscale → Noise Removal → Thresholding → OCR
    """
    
    def __init__(self):
        # Configure Tesseract path for Windows
        self.configure_tesseract()
        
    def configure_tesseract(self):
        """Auto-detect and configure Tesseract OCR path"""
        possible_paths = [
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
            r'C:\Users\LOVE\AppData\Local\Programs\Tesseract-OCR\tesseract.exe',
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                print(f"✅ Tesseract found at: {path}")
                return
        
        print("⚠️ Tesseract not auto-detected. Please install: winget install UB-Mannheim.TesseractOCR")
    
    def process_image(self, image_path):
        """
        Complete pipeline processing
        Returns: extracted_text, processed_images (for visualization)
        """
        print("\n🔄 Starting Image Processing Pipeline...")
        
        # Read image
        original = cv2.imread(image_path)
        if original is None:
            raise ValueError("Failed to load image")
        
        pipeline_stages = {}
        
        # Stage 1: Resize
        print("  1️⃣ Resizing...")
        resized = self.resize_image(original)
        pipeline_stages['1_resized'] = resized
        
        # Stage 2: Grayscale
        print("  2️⃣ Converting to Grayscale...")
        grayscale = self.convert_grayscale(resized)
        pipeline_stages['2_grayscale'] = grayscale
        
        # Stage 3: Noise Removal
        print("  3️⃣ Removing Noise...")
        denoised = self.remove_noise(grayscale)
        pipeline_stages['3_denoised'] = denoised
        
        # Stage 4: Thresholding
        print("  4️⃣ Applying Thresholding...")
        thresholded = self.apply_thresholding(denoised)
        pipeline_stages['4_thresholded'] = thresholded
        
        # Stage 5: OCR
        print("  5️⃣ Extracting Text (OCR)...")
        text = self.extract_text(thresholded, grayscale)
        
        print("✅ Pipeline Complete!\n")
        
        return text, pipeline_stages
    
    def resize_image(self, image, max_width=2000):
        """
        Stage 1: Resize for optimal OCR
        Maintains aspect ratio
        """
        height, width = image.shape[:2]
        
        if width > max_width:
            ratio = max_width / width
            new_width = max_width
            new_height = int(height * ratio)
            resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
            return resized
        
        return image
    
    def convert_grayscale(self, image):
        """
        Stage 2: Convert to grayscale
        Reduces complexity for processing
        """
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def remove_noise(self, image):
        """
        Stage 3: Noise removal
        Uses bilateral filter to preserve edges while removing noise
        """
        # First pass: Gaussian blur for general smoothing
        blurred = cv2.GaussianBlur(image, (3, 3), 0)
        
        # Second pass: Bilateral filter to preserve edges
        denoised = cv2.bilateralFilter(blurred, 9, 75, 75)
        
        return denoised
    
    def apply_thresholding(self, image):
        """
        Stage 4: Adaptive thresholding
        Creates binary image optimized for OCR
        """
        # Try multiple thresholding techniques
        
        # Method 1: Adaptive Gaussian
        adaptive = cv2.adaptiveThreshold(
            image, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 
            11, 2
        )
        
        # Method 2: Otsu's thresholding
        _, otsu = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Use adaptive for better results with varied lighting
        return adaptive
    
    def extract_text(self, preprocessed_image, grayscale_image):
        """
        Stage 5: OCR with Tesseract
        Uses multiple PSM modes for better accuracy
        """
        all_text = []
        
        # PSM modes to try:
        # 3 = Fully automatic page segmentation (default)
        # 6 = Uniform block of text
        # 11 = Sparse text
        psm_modes = [3, 6, 11]
        
        for psm in psm_modes:
            try:
                config = f'--psm {psm} --oem 3'
                text = pytesseract.image_to_string(preprocessed_image, config=config)
                if text.strip():
                    all_text.append(text.strip())
            except Exception as e:
                print(f"    ⚠️ PSM {psm} failed: {e}")
        
        # Also try on grayscale (sometimes works better)
        try:
            text = pytesseract.image_to_string(grayscale_image, config='--psm 3 --oem 3')
            if text.strip():
                all_text.append(text.strip())
        except:
            pass
        
        # Combine and deduplicate
        combined_text = '\n'.join(all_text)
        return combined_text
    
    def save_pipeline_stages(self, pipeline_stages, output_dir='pipeline_output'):
        """Save intermediate pipeline stages for visualization"""
        os.makedirs(output_dir, exist_ok=True)
        
        for stage_name, image in pipeline_stages.items():
            output_path = os.path.join(output_dir, f"{stage_name}.png")
            cv2.imwrite(output_path, image)
        
        print(f"💾 Pipeline stages saved to: {output_dir}/")


if __name__ == "__main__":
    # Test the pipeline
    processor = ImageProcessor()
    
    # You can test with any image
    test_image = "test_image.jpg"
    
    if os.path.exists(test_image):
        text, stages = processor.process_image(test_image)
        print("\n📝 Extracted Text:")
        print("=" * 50)
        print(text)
        print("=" * 50)
        
        processor.save_pipeline_stages(stages)
    else:
        print(f"ℹ️ Place a test image named '{test_image}' to test the pipeline")
