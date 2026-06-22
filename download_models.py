"""
MODEL DOWNLOAD SCRIPT
Download pre-trained CRAFT and CRNN models for Advanced OCR

This script helps download model weights from official sources.
"""

import os
import sys
import urllib.request

# Try importing gdown for Google Drive downloads (optional)
try:
    import gdown
    GDOWN_AVAILABLE = True
except ImportError:
    GDOWN_AVAILABLE = False

# Model directory
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# Model information
MODELS = {
    'CRAFT': {
        'name': 'craft_mlt_25k.pth',
        'url': 'https://drive.google.com/uc?id=1Jk4eGD7crsqCCg9C9VjCLkMN3ze8kutZ',
        'size': '~90 MB',
        'description': 'CRAFT text detection model (trained on MLT dataset)'
    },
    'CRNN': {
        'name': 'crnn.pth',
        'url': 'https://github.com/Lornatang/CRNN-PyTorch/releases/download/1.2/CRNN-MJSynth-e9341ede.pth.tar',
        'size': '~33 MB',
        'description': 'CRNN text recognition model (trained on MJSynth dataset)'
    }
}


def download_with_progress(url, save_path):
    """Download file from URL with progress bar"""
    def report_progress(chunk_number, chunk_size, total_size):
        if total_size > 0:
            percent = min(chunk_number * chunk_size * 100 / total_size, 100)
            sys.stdout.write(f"\r  Progress: {percent:.1f}%")
            sys.stdout.flush()
    
    try:
        print(f"📥 Downloading to: {save_path}")
        urllib.request.urlretrieve(url, save_path, reporthook=report_progress)
        print("\n✅ Download complete!")
        return True
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        return False


def download_from_gdrive(file_id, save_path):
    """Download file from Google Drive"""
    if not GDOWN_AVAILABLE:
        print("❌ gdown not installed.")
        print("ℹ️  Install with: pip install gdown")
        print("   OR download manually (see instructions below)")
        return False
    
    try:
        print(f"📥 Downloading from Google Drive...")
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, save_path, quiet=False)
        print("✅ Download complete!")
        return True
    except Exception as e:
        print(f"❌ Google Drive download failed: {e}")
        return False


def download_model(model_key):
    """Download a specific model"""
    model_info = MODELS[model_key]
    save_path = os.path.join(MODEL_DIR, model_info['name'])
    
    # Check if already exists
    if os.path.exists(save_path):
        file_size = os.path.getsize(save_path) / (1024 * 1024)  # MB
        print(f"✅ {model_key} model already exists: {save_path}")
        print(f"   Size: {file_size:.1f} MB")
        return True
    
    print(f"\n{'='*70}")
    print(f"📦 Downloading {model_key} Model")
    print(f"{'='*70}")
    print(f"Description: {model_info['description']}")
    print(f"Size: {model_info['size']}")
    print(f"URL: {model_info['url']}")
    
    # Download based on URL type
    if 'drive.google.com' in model_info['url']:
        # Extract file ID from Google Drive URL
        if 'id=' in model_info['url']:
            file_id = model_info['url'].split('id=')[1]
            return download_from_gdrive(file_id, save_path)
        else:
            print("⚠️  Manual download required for Google Drive link")
            print(f"   1. Visit: {model_info['url']}")
            print(f"   2. Download the file")
            print(f"   3. Save to: {save_path}")
            return False
    else:
        return download_with_progress(model_info['url'], save_path)


def main():
    """Main download function"""
    print("\n" + "="*70)
    print("CRAFT/CRNN MODEL DOWNLOADER")
    print("Advanced OCR Deep Learning Models")
    print("="*70)
    
    print(f"\nModel directory: {MODEL_DIR}\n")
    
    # Try to download all models
    success_count = 0
    
    for model_key in MODELS.keys():
        if download_model(model_key):
            success_count += 1
        print()  # Blank line
    
    # Summary
    print("="*70)
    print(f"DOWNLOAD SUMMARY: {success_count}/{len(MODELS)} models downloaded")
    print("="*70)
    
    if success_count == len(MODELS):
        print("\n🎉 All models downloaded successfully!")
        print("   You can now use CRAFT+CRNN deep learning OCR.")
        print("\nNext steps:")
        print("   1. Run: python advanced_ocr_engine.py")
        print("   2. Or start the web app: python app_ml.py")
        return 0
    else:
        print("\n⚠️  Some models could not be downloaded automatically.")
        print("   The Advanced OCR Engine will use fallback methods.")
        print("\nManual download instructions:")
        
        for model_key, model_info in MODELS.items():
            save_path = os.path.join(MODEL_DIR, model_info['name'])
            if not os.path.exists(save_path):
                print(f"\n{model_key}:")
                print(f"  Download from: {model_info['url']}")
                print(f"  Save to: {save_path}")
        
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n⚠️  Download cancelled by user.")
        sys.exit(1)
