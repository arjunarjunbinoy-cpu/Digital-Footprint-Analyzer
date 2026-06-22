# 🚀 PaddleOCR Setup Guide

## Overview

PaddleOCR is an optional OCR engine that provides higher accuracy than Tesseract, especially for complex documents, rotated text, and Asian languages.

---

## Installation

### Option 1: CPU Version (Recommended for Most Users)

```bash
pip install paddlepaddle paddleocr
```

**Pros:**
- ✅ Works on any computer
- ✅ Easy setup
- ✅ No GPU required

**Cons:**
- ⏱️ Slower than GPU (4-6 seconds per image)

---

### Option 2: GPU Version (For Better Performance)

**Requirements:**
- NVIDIA GPU with CUDA support
- CUDA 11.2+ and cuDNN installed

```bash
pip install paddlepaddle-gpu paddleocr
```

**Pros:**
- ⚡ Much faster (0.5-1 second per image)
- ✅ Higher throughput

**Cons:**
- 💻 Requires compatible GPU
- 📦 Larger installation (~2GB)

---

## Verification

Test if PaddleOCR is installed correctly:

```bash
python -c "from paddleocr import PaddleOCR; print('✅ PaddleOCR installed successfully!')"
```

---

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **RAM** | 4GB | 8GB+ |
| **Storage** | 500MB | 1GB |
| **GPU (optional)** | - | NVIDIA with CUDA 11.2+ |

---

## Troubleshooting

### "No module named 'paddleocr'"

**Solution:**
```bash
pip install --upgrade paddleocr
```

### Slow Performance

**Solutions:**
1. **Use GPU version** if you have NVIDIA GPU
2. **Reduce image size** before processing
3. **Use Tesseract** for simpler documents

### "CUDA not found" (GPU version)

**Solution:**
- Install CUDA Toolkit: https://developer.nvidia.com/cuda-downloads
- Install cuDNN: https://developer.nvidia.com/cudnn
- Restart terminal after installation

### Memory Errors

**Solution:**
- Close other applications
- Use CPU version instead of GPU
- Process smaller batches of images

---

## Usage in Digital Footprint Analyzer

Once installed, PaddleOCR will be automatically available in the web interface:

1. **Open** http://localhost:5000
2. **Select OCR Engine:**
   - `Tesseract` - Fast, good for clean text
   - `PaddleOCR` - Slower, better accuracy
   - `Both` - Compare results from both engines
3. **Upload image** and analyze

---

## Performance Comparison

| OCR Engine | Speed (CPU) | Accuracy | Best For |
|------------|-------------|----------|----------|
| **Tesseract** | ~2-3s | 85-92% | Clean, simple ID cards |
| **PaddleOCR** | ~4-6s | 94-98% | Complex layouts, rotated text |
| **Both** | ~6-9s | Best of both | Maximum accuracy |

---

## Uninstallation

If you want to remove PaddleOCR:

```bash
pip uninstall paddleocr paddlepaddle
# or for GPU version:
pip uninstall paddleocr paddlepaddle-gpu
```

The app will continue to work with Tesseract only.

---

## Additional Resources

- **PaddleOCR GitHub:** https://github.com/PaddlePaddle/PaddleOCR
- **Documentation:** https://paddlepaddle.github.io/PaddleOCR/
- **CUDA Installation:** https://docs.nvidia.com/cuda/
