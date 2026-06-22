# 🔍 Digital Footprint Analyzer

**AI-Powered Privacy, Phishing & Reputation Risk Assessment**

A comprehensive system that analyzes publicly available digital content using advanced image processing and NLP to identify privacy risks, phishing vulnerabilities, and reputation threats.

---

## 🌟 Features

### Complete Processing Pipeline
```
Image → Resize → Grayscale → Noise Removal → Thresholding → OCR → NLP Correction → Risk Analysis
```

### Multi-Dimensional Risk Analysis
- **🔒 Privacy Risk**: Detects PII (phone numbers, emails, Aadhar, PAN, addresses, locations)
- **🎣 Phishing Risk**: Identifies vulnerability patterns and repeated identifiers
- **💬 Reputation Risk**: Analyzes toxic language and aggressive tone

### Modern Web Interface
- Beautiful dark mode design with glassmorphism
- Drag-and-drop image upload
- Real-time pipeline visualization
- Interactive risk score cards
- Actionable recommendations

---

## 🚀 Installation

### 1. Install Tesseract OCR (Required)

**Windows:**
```bash
winget install UB-Mannheim.TesseractOCR
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

---

## 💻 Usage

### Start the Server

```bash
python app.py
```

The server will start on **http://localhost:5000**

### Using the Web Interface

1. Open your browser and navigate to `http://localhost:5000`
2. **Upload an image** containing text (ID cards, screenshots, social media posts, etc.)
3. Click **"Analyze Image"**
4. View the **multi-dimensional risk analysis** with:
   - Privacy risk score
   - Phishing vulnerability assessment
   - Reputation risk evaluation
   - Detected PII details
   - Actionable recommendations

---

## 📊 How It Works

### Stage 1-5: Image Processing + OCR
```python
from image_processor import ImageProcessor

processor = ImageProcessor()
text, pipeline_stages = processor.process_image('image.jpg')
```

**Pipeline Steps:**
1. **Resize**: Optimize image size for OCR
2. **Grayscale**: Convert to single channel
3. **Noise Removal**: Bilateral and Gaussian filtering
4. **Thresholding**: Adaptive thresholding for text clarity
5. **OCR**: Multi-PSM Tesseract extraction

### Stage 6: NLP Correction
```python
from nlp_corrector import NLPCorrector

corrector = NLPCorrector()
cleaned_text = corrector.correct_text(raw_ocr_text)
```

Removes OCR artifacts, fixes spacing, corrects obvious errors.

### Stage 7: Risk Analysis
```python
from risk_analyzer import RiskAnalyzer

analyzer = RiskAnalyzer()
report = analyzer.analyze(text)
```

Analyzes three risk dimensions with scoring and recommendations.

---

## 🏗️ Project Structure

```
digital-footprint-analyzer/
├── app.py                  # Flask web server
├── image_processor.py      # Image processing pipeline (Stages 1-5)
├── nlp_corrector.py        # NLP text correction (Stage 6)
├── risk_analyzer.py        # Multi-dimensional risk analysis (Stage 7)
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html         # Web interface
├── static/
│   ├── style.css          # Modern UI styles
│   └── script.js          # Interactive functionality
└── uploads/               # (Auto-created) Uploaded images
```

---

## 🎓 Academic Use

### One-Line Explanation (For Viva)

> "Our project analyzes publicly available online content using AI to estimate privacy, phishing, and reputation risks, helping users understand and reduce their digital footprint."

### Key Points
- ✅ Uses **only public data** (ethical AI)
- ✅ **Educational tool** for cybersecurity awareness
- ✅ **Multi-dimensional analysis** (not just one metric)
- ✅ **Actionable recommendations** (not just warnings)
- ✅ **Advanced pipeline** with 7 processing stages

### Why This Is Important
- Everyone has a digital footprint
- Few understand the risks
- Prevents future cyber crimes through awareness
- Turns cybersecurity into self-reflection

---

## 🔐 Privacy & Ethics

- ✅ **No login required** - analyzes public content only
- ✅ **No data storage** - images processed and discarded
- ✅ **No tracking** - completely anonymous
- ✅ **Educational purpose** - raises awareness

---

## 🛠️ Technical Details

### Technologies Used
- **Backend**: Python 3.8+, Flask
- **Image Processing**: OpenCV, Pillow
- **OCR**: Tesseract 5.0+
- **NLP**: PySpellChecker, Regex
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)

### Performance
- Average processing time: 3-5 seconds
- Supports images up to 16MB
- Multi-PSM OCR for accuracy
- Adaptive preprocessing for varied image quality

---

## 📝 Example Use Cases

1. **ID Card Analysis**: Upload a photo of an ID card to see what information is exposed
2. **Social Media Screenshots**: Analyze posts to identify privacy leaks
3. **Profile Bio Review**: Check if your bio reveals too much information
4. **Document Redaction**: Identify sensitive information before sharing

---

## 🎨 Sample Output

```
RISK ANALYSIS REPORT
============================================================

🔐 Privacy Risk: HIGH
   PII Found: 7 items
   - phone_numbers: ['+91-9876543210']
   - emails: ['user@example.com']
   - locations: ['Mumbai', 'Maharashtra']
   - aadhar_numbers: ['1234-5678-9012']

🎣 Phishing Risk: MEDIUM
   Risk Factors: 2
   - Email and phone number exposed together
   - Repeated identifiers detected

💬 Reputation Risk: LOW
   Issues: 0

⚡ Overall Risk: HIGH

📋 RECOMMENDATIONS:
1. 🔒 Remove phone numbers from public posts
2. 📧 Avoid posting email addresses publicly
3. ⚠️ CRITICAL: Remove Aadhar numbers immediately
4. 🎣 Your exposed info may attract phishing attempts
```

---

## 🤝 Contributing

This is an educational project. Suggestions for improvement are welcome!

---

## 📜 License

Educational use only. Not for commercial purposes.

---

## ⚠️ Troubleshooting

### "Tesseract not found"
- Make sure Tesseract is installed: `winget install UB-Mannheim.TesseractOCR`
- The system auto-detects common installation paths

### "No text detected"
- Ensure the image has clear, readable text
- Try a higher resolution image
- Check that the text is not too small

### Port already in use
```bash
# Run on a different port
flask run --port 5001
```

---

## 📞 Support

For issues or questions, refer to the documentation or check:
- Tesseract installation: https://github.com/tesseract-ocr/tesseract
- Flask documentation: https://flask.palletsprojects.com/

---

**Built with ❤️ for Cybersecurity Awareness**
