"""
DEEP LEARNING MODELS FOR ADVANCED OCR
CRAFT Text Detection + CRNN Text Recognition

This module implements production-ready deep learning models:
- CRAFT: Character Region Awareness for Text Detection
- CRNN: Convolutional Recurrent Neural Network for Text Recognition

Based on:
- CRAFT: https://github.com/clovaai/CRAFT-pytorch
- CRNN: https://github.com/GitYCC/crnn-pytorch, https://github.com/Lornatang/CRNN-PyTorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
import cv2
from collections import OrderedDict
import os
import urllib.request
from typing import List, Tuple, Dict

# Model weights URLs (using publicly available pre-trained models)
CRAFT_WEIGHT_URL = "https://drive.google.com/uc?id=1Jk4eGD7crsqCCg9C9VjCLkMN3ze8kutZ"  # General model
CRNN_WEIGHT_URL = "https://github.com/Lornatang/CRNN-PyTorch/releases/download/1.2/CRNN-MJSynth-e9341ede.pth.tar"

# Model cache directory
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# Charset path (MJSynth training saves this)
CHARSET_FILE = os.path.join(MODEL_DIR, "crnn_charset.pkl")


# ============================================================================
# CRAFT MODEL IMPLEMENTATION
# ============================================================================

class double_conv(nn.Module):
    """Double convolution block for CRAFT U-Net"""
    def __init__(self, in_ch, mid_ch, out_ch):
        super(double_conv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + mid_ch, mid_ch, kernel_size=1),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class CRAFT(nn.Module):
    """
    CRAFT: Character Region Awareness for Text Detection
    
    Architecture:
    - Backbone: VGG16 (pretrained on ImageNet)
    - Decoder: U-Net style with skip connections
    - Output: 2 channels (region score + affinity score)
    """
    
    def __init__(self, pretrained=False, freeze=False):
        super(CRAFT, self).__init__()

        # Base network: VGG16
        vgg16_bn = models.vgg16_bn(pretrained=pretrained)
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        self.slice4 = nn.Sequential()
        self.slice5 = nn.Sequential()

        # Split VGG16 into 5 slices
        for x in range(12):         # conv2_2
            self.slice1.add_module(str(x), vgg16_bn.features[x])
        for x in range(12, 19):      # conv3_3
            self.slice2.add_module(str(x), vgg16_bn.features[x])
        for x in range(19, 29):      # conv4_3
            self.slice3.add_module(str(x), vgg16_bn.features[x])
        for x in range(29, 39):      # conv5_3
            self.slice4.add_module(str(x), vgg16_bn.features[x])

        # Fully connected layers converted to conv
        self.slice5 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(512, 1024, kernel_size=3, padding=6, dilation=6),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.Conv2d(1024, 1024, kernel_size=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )

        if freeze:
            for param in self.slice1.parameters():
                param.requires_grad = False

        # U-Net style decoder
        self.upconv1 = double_conv(1024, 512, 256)
        self.upconv2 = double_conv(256, 256, 128)
        self.upconv3 = double_conv(128, 128, 64)
        self.upconv4 = double_conv(64, 64, 32)

        num_class = 2  # Region score + Affinity score
        self.conv_cls = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, num_class, kernel_size=1),
        )

    def forward(self, x):
        h = x
        h = self.slice1(h)
        h_f1 = h  # 1/2
        h = self.slice2(h)
        h_f2 = h  # 1/4
        h = self.slice3(h)
        h_f3 = h  # 1/8
        h = self.slice4(h)
        h_f4 = h  # 1/16
        h = self.slice5(h)
        h_f5 = h  # 1/16

        # Decoder with skip connections
        h = F.interpolate(h_f5, size=h_f4.size()[2:], mode='bilinear', align_corners=False)
        h = torch.cat([h, h_f4], dim=1)
        h = self.upconv1(h)

        h = F.interpolate(h, size=h_f3.size()[2:], mode='bilinear', align_corners=False)
        h = torch.cat([h, h_f3], dim=1)
        h = self.upconv2(h)

        h = F.interpolate(h, size=h_f2.size()[2:], mode='bilinear', align_corners=False)
        h = torch.cat([h, h_f2], dim=1)
        h = self.upconv3(h)

        h = F.interpolate(h, size=h_f1.size()[2:], mode='bilinear', align_corners=False)
        h = torch.cat([h, h_f1], dim=1)
        h = self.upconv4(h)

        h = self.conv_cls(h)

        return h.permute(0, 2, 3, 1)  # [B, H, W, 2]


# ============================================================================
# CRNN MODEL IMPLEMENTATION
# ============================================================================

class BidirectionalLSTM(nn.Module):
    """Bidirectional LSTM for sequence modeling"""
    
    def __init__(self, nIn, nHidden, nOut):
        super(BidirectionalLSTM, self).__init__()
        self.rnn = nn.LSTM(nIn, nHidden, bidirectional=True)
        self.embedding = nn.Linear(nHidden * 2, nOut)

    def forward(self, input):
        recurrent, _ = self.rnn(input)
        T, b, h = recurrent.size()
        t_rec = recurrent.view(T * b, h)
        output = self.embedding(t_rec)  # [T * b, nOut]
        output = output.view(T, b, -1)
        return output


class CRNN(nn.Module):
    """
    CRNN: Convolutional Recurrent Neural Network for Text Recognition
    Architecture matched to MJSynth training script.
    """
    def __init__(self, nc=1, nclass=37, nh=256, n_layers=2):
        super(CRNN, self).__init__()
        
        # CNN layers - EXACT MATCH to train_mjsynth.py
        self.cnn = nn.Sequential(
            nn.Conv2d(nc, 64,  3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(512, 512, 2), nn.ReLU(),
        )
        
        # RNN layers
        self.rnn = nn.LSTM(512, nh, n_layers, bidirectional=True, batch_first=True)
        
        # Final linear layer
        self.fc  = nn.Linear(nh * 2, nclass)

    def forward(self, x):
        # Feature extraction
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        assert h == 1, "the height of conv must be 1"
        
        # Prepare for RNN [B, W, C]
        feat = conv.squeeze(2).permute(0, 2, 1)
        
        # RNN sequence modeling
        out, _ = self.rnn(feat)
        
        # Final classification [B, W, nclass]
        out = self.fc(out)
        
        # Return [T, B, nclass] for CTC loss compatibility
        return out.permute(1, 0, 2)


# Character set for CRNN (0-9, a-z, blank)
# Fallback to standard lowercase alphanumeric if no pickle found
CHARS = '0123456789abcdefghijklmnopqrstuvwxyz'
_DYNAMIC_CHARS = None

def get_charset():
    """Retrieve the charset string and total class count (including blank)."""
    global _DYNAMIC_CHARS
    
    # Try loading from pickle (from MJSynth training)
    if _DYNAMIC_CHARS is None and os.path.exists(CHARSET_FILE):
        try:
            import pickle
            with open(CHARSET_FILE, 'rb') as f:
                data = pickle.load(f)
                idx2char = data.get('idx2char', {})
                # Join characters in index order
                _DYNAMIC_CHARS = "".join([idx2char[i] for i in sorted(idx2char.keys())])
                nclass = data.get('num_classes', len(_DYNAMIC_CHARS) + 1)
                print(f"Loaded dynamic charset ({len(_DYNAMIC_CHARS)} chars) from {CHARSET_FILE}")
                return _DYNAMIC_CHARS, nclass
        except Exception as e:
            print(f"FAILED to load charset file: {e}")
            _DYNAMIC_CHARS = None

    # Fallback
    chars = _DYNAMIC_CHARS if _DYNAMIC_CHARS else CHARS
    return chars, len(chars) + 1

def decode_crnn_output(preds):
    """
    CTC Decoding: Convert CRNN output to text
    
    Args:
        preds: CRNN output logits [T, B, nclass]
        
    Returns:
        String (decoded)
    """
    chars_str, _ = get_charset()
    
    _, preds = preds.max(2)  # Get argmax
    # Handle both [T, B] and [T, B, C]
    if len(preds.shape) == 2:
        # Most common: [T, B]
        # For simplicity in simplified pipeline, we usually process batch of 1
        preds = preds.transpose(1, 0).contiguous().view(-1)
    
    # CTC decoding: remove duplicates and blanks
    raw = ''
    prev_char = -1
    for p in preds:
        p = p.item()
        if p != prev_char and p != 0:  # 0 is blank
            if p - 1 < len(chars_str):
                raw += chars_str[p - 1]
        prev_char = p
    
    return raw


# ============================================================================
# MODEL LOADING AND INFERENCE
# ============================================================================

def download_model(url, save_path):
    """Download model weights from URL"""
    if os.path.exists(save_path):
        print(f"✅ Model already exists: {save_path}")
        return True
    
    print(f"📥 Downloading model to {save_path}...")
    print(f"   URL: {url}")
    
    try:
        # Note: Google Drive direct download requires special handling
        if 'drive.google.com' in url:
            print("ℹ️  Google Drive link detected.")
            print("   Please download manually from:")
            print(f"   {url}")
            print(f"   And save to: {save_path}")
            return False
        else:
            urllib.request.urlretrieve(url, save_path)
            print("✅ Download complete!")
            return True
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return False


def load_craft_model(device='cpu'):
    """Load pretrained CRAFT model"""
    model_path = os.path.join(MODEL_DIR, 'craft_mlt_25k.pth')
    
    # Try to load model
    if not os.path.exists(model_path):
        print("⚠️  CRAFT model not found. Download required.")
        print(f"   Download from: https://github.com/clovaai/CRAFT-pytorch")
        print(f"   Save to: {model_path}")
        return None
    
    # Initialize model
    net = CRAFT()
    
    try:
        print(f"Loading CRAFT model from {model_path}...")
        if device == 'cuda' and torch.cuda.is_available():
            state_dict = torch.load(model_path)
            # Load with strict=False for compatibility
            net.load_state_dict(state_dict, strict=False)
            net = net.cuda()
        else:
            state_dict = torch.load(model_path, map_location='cpu')
            # Load with strict=False for compatibility
            net.load_state_dict(state_dict, strict=False)
        
        net.eval()
        print("✅ CRAFT model loaded successfully!")
        return net
    
    except Exception as e:
        print(f"❌ Failed to load CRAFT model: {e}")
        print("\nℹ️  Model format may be incompatible.")
        print("   The Advanced OCR will use OpenCV fallback instead.")
        return None


def load_crnn_model(device='cpu'):
    """Load pretrained CRNN model"""
    model_path = os.path.join(MODEL_DIR, 'crnn.pth')
    
    # Try to download if not exists
    if not os.path.exists(model_path):
        print("INFO: CRNN model not found, attempting download...")
        download_model(CRNN_WEIGHT_URL, model_path)
    
    if not os.path.exists(model_path):
        print("WARNING: CRNN model not found. Using fallback.")
        return None
    
    # Determine class count
    chars_str, nclass = get_charset()
    
    # Initialize model
    net = CRNN(nc=1, nclass=nclass, nh=256)
    
    try:
        print(f"Loading CRNN model from {model_path}...")
        
        if device == 'cuda' and torch.cuda.is_available():
            checkpoint = torch.load(model_path)
        else:
            checkpoint = torch.load(model_path, map_location='cpu')
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
        
        try:
            net.load_state_dict(state_dict, strict=True)
        except RuntimeError as e:
            print("WARNING: Direct loading failed, trying compatibility mode...")
            # Load with strict=False (ignore mismatched keys)
            net.load_state_dict(state_dict, strict=False)
            print("OK: Loaded model in compatibility mode (some layers may be randomly initialized)")
        
        if device == 'cuda' and torch.cuda.is_available():
            net = net.cuda()
            
        net.eval()
        print("OK: CRNN model loaded successfully!")
        return net
    
    except Exception as e:
        print(f"❌ Failed to load CRNN model: {e}")
        print("\nℹ️  This might be due to model format incompatibility.")
        print("   The Advanced OCR will use Tesseract fallback instead.")
        import traceback
        traceback.print_exc()
        return None


def get_device():
    """Get available device (CUDA if available, else CPU)"""
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"🎮 GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        device = 'cpu'
        print("💻 Using CPU (GPU recommended for faster inference)")
    return device


# Test module
if __name__ == "__main__":
    print("\n" + "="*70)
    print("DEEP LEARNING MODELS - CRAFT + CRNN")
    print("="*70 + "\n")
    
    device = get_device()
    
    print("1. Testing CRAFT Model...")
    print("-" * 70)
    craft_model = load_craft_model(device)
    if craft_model:
        print("OK: CRAFT model ready for text detection")
    else:
        print("INFO: CRAFT model not available (download required)")
    
    print("2. Testing CRNN Model...")
    print("-" * 70)
    crnn_model = load_crnn_model(device)
    if crnn_model:
        print("OK: CRNN model ready for text recognition")
    else:
        print("INFO: CRNN model not available (download required)")
    
    print("\n" + "="*70)
    if craft_model and crnn_model:
        print("SUCCESS: All models loaded successfully!")
        print("   Deep learning OCR pipeline is ready to use.")
    else:
        print("INFO: Some models missing. Fallback to lightweight version.")
    print("="*70 + "\n")
