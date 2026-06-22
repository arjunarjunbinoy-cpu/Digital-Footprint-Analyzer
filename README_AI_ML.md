# 🤖 Digital Footprint Analyzer - AI/ML Module

**College-Level AI/ML Project for Privacy Risk Assessment**

---

## 📚 Project Overview

This is a modular AI/ML system that analyzes images and text to estimate **privacy risk**, **phishing risk**, and **reputation risk** using advanced computer vision and machine learning techniques.

**Perfect for**: B.Tech/MCA AI/ML project submissions, cybersecurity awareness tools, digital privacy education.

---

## 🎯 Key Features

### 1. IMAGE ANALYSIS MODULE (`image_module.py`)
- ✅ **Face Detection** using Haar Cascade Classifier (OpenCV)
- ✅ **Text Extraction** using Tesseract OCR
- ✅ **ID Card Detection** using contour analysis
- ✅ **EXIF Metadata Extraction** (GPS, camera info, timestamps)
- ✅ **Risk Scoring** based on detected elements

### 2. TEXT ANALYSIS MODULE (`text_module.py`)
- ✅ **PII Detection** using Regex patterns
  - Phone numbers (international formats)
  - Email addresses
  - Aadhar/PAN numbers
  - Location mentions
- ✅ **ML-based Toxic Content Detection**
  - TF-IDF feature extraction
  - Logistic Regression classifier
  - Toxicity probability scoring
- ✅ **Multi-dimensional Risk Assessment**

### 3. RISK ENGINE (`risk_engine.py`)
- ✅ **Weighted Scoring** combining image and text risks
- ✅ **Confidence-based Aggregation**
- ✅ **Actionable Recommendations**
- ✅ **Structured JSON Output**

### 4. CLI INTERFACE (`main.py`)
- ✅ Command-line argument parsing
- ✅ Integrated analysis pipeline
- ✅ Formatted console output
- ✅ JSON report generation

---

## 🧠 AI/ML Techniques Used

### Computer Vision
- **Haar Cascade Classifier** - Face detection using pretrained XML model
- **Canny Edge Detection** - Object boundary detection
- **Contour Analysis** - Shape-based object detection
- **Morphological Operations** - Image preprocessing

### Natural Language Processing
- **Regex Pattern Matching** - PII extraction
- **Text Preprocessing** - Cleaning, normalization
- **TF-IDF Vectorization** - Convert text to numerical features
- **Logistic Regression** - Binary classification for toxicity

### Machine Learning
- **Supervised Learning** - Training toxic content classifier
- **Feature Engineering** - TF-IDF with unigrams and bigrams
- **Model Evaluation** - Train/test split, accuracy, precision, recall

---

## 📦 Installation

### Prerequisites

1. **Python 3.8+**
2. **Tesseract OCR**

### Install Tesseract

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

### Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- Flask (web framework - optional)
- opencv-python (computer vision)
- pytesseract (OCR)
- Pillow (image processing)
- scikit-learn (machine learning)
- numpy (numerical operations)

---

## 🚀 Quick Start

### Step 1: Train the ML Model

First, train the toxic content detection model:

```bash
python train_toxic_model.py
```

This creates:
- `toxic_model.pkl` - Trained Logistic Regression model
- `tfidf_vectorizer.pkl` - TF-IDF vectorizer

### Step 2: Run Analysis

**Analyze an image:**
```bash
python main.py --image test_image.jpg
```

**Analyze image with additional text:**
```bash
python main.py --image photo.jpg --text "Additional context to analyze"
```

**Analyze text only:**
```bash
python main.py --text "Text content to analyze"
```

**Save to custom output file:**
```bash
python main.py --image photo.jpg --output my_report.json
```

---

## 📊 Module Details

### Image Module (`image_module.py`)

**Pipeline:**
```
Image Input → Preprocessing → Face Detection → OCR → ID Card Detection → EXIF Extraction → Risk Score
```

**Key Functions:**
- `preprocess_image()` - Resize, grayscale, normalize
- `detect_faces()` - Haar Cascade face detection
- `extract_text()` - Tesseract OCR with multiple PSM modes
- `detect_id_card_objects()` - Contour-based card detection
- `extract_exif_metadata()` - GPS, camera info extraction
- `calculate_image_risk_score()` - Weighted risk calculation

**Test independently:**
```bash
python image_module.py
```

### Text Module (`text_module.py`)

**Pipeline:**
```
Text Input → Cleaning → PII Detection → Toxic Detection (ML) → Risk Scoring
```

**Key Functions:**
- `clean_text()` - Text preprocessing
- `detect_phone_numbers()` - Regex-based extraction
- `detect_emails()` - Email pattern matching
- `detect_locations()` - Keyword matching
- `detect_toxic_content()` - ML classification
- `calculate_privacy_risk_score()` - PII-based scoring
- `calculate_phishing_risk_score()` - Vulnerability assessment
- `calculate_reputation_risk_score()` - Toxicity-based scoring

**Test independently:**
```bash
python text_module.py
```

### Risk Engine (`risk_engine.py`)

**Weighted Scoring Formula:**
```
Overall Risk = (0.4 × Image Risk) + (0.25 × Privacy Risk) + 
               (0.15 × Phishing Risk) + (0.20 × Reputation Risk)
```

**Key Functions:**
- `calculate_overall_risk()` - Weighted combination
- `generate_recommendations()` - Rule-based system
- `generate_risk_report()` - Complete assessment
- `print_report()` - Formatted output
- `save_report()` - JSON export

**Test independently:**
```bash
python risk_engine.py
```

---

## 💡 Example Output

```
==================================================================
📋 DIGITAL FOOTPRINT RISK ASSESSMENT REPORT
==================================================================

⚡ OVERALL RISK: HIGH
   Score: 2.65/3.0
   Confidence: High

📊 DETAILED RISK BREAKDOWN:
   Image Analysis: MEDIUM
   Privacy Risk: HIGH
   Phishing Risk: MEDIUM
   Reputation Risk: LOW

📝 SUMMARY:
   ⚠️ HIGH RISK DETECTED - This content poses significant privacy,
   phishing, or reputation risks. Image contains 2 face(s).
   Text contains 7 pieces of personally identifiable information (PII).

💡 RECOMMENDATIONS (8):
   🔴 [Privacy] 🪪 ID card detected - NEVER share ID cards publicly
   🟠 [Privacy] 👤 Face detected - Consider blurring faces before sharing
   🟠 [Privacy] 📞 2 phone number(s) detected - Remove or redact
   🟠 [Privacy] 📧 1 email address(es) detected - Avoid sharing email
   🔴 [Privacy] ⚠️ Aadhar number detected - IMMEDIATELY remove
   🟡 [Phishing] 🎣 High phishing vulnerability
   🟡 [Phishing] 🔐 Enable two-factor authentication
   🔴 [General] ⚡ OVERALL HIGH RISK - Do not share publicly

==================================================================
```

---

## 🎓 For Academic Presentation

### One-Line Explanation
> "An AI-powered system that analyzes digital content to identify privacy risks, phishing vulnerabilities, and reputation threats using computer vision and machine learning."

### Key Selling Points
1. ✅ **Multi-modal Analysis** - Both images and text
2. ✅ **Real ML Implementation** - TF-IDF + Logistic Regression
3. ✅ **Practical Application** - Cybersecurity awareness
4. ✅ **Modular Design** - Clean, reusable code
5. ✅ **Well-Documented** - Extensive comments explaining AI concepts

### AI Concepts Demonstrated
- **Supervised Learning** (toxic content classification)
- **Feature Engineering** (TF-IDF)
- **Computer Vision** (face detection, OCR)
- **Pattern Recognition** (PII detection)
- **Risk Modeling** (weighted scoring)

### Viva Questions & Answers

**Q: What ML algorithm did you use and why?**
> A: Logistic Regression for toxic content detection. Chosen because it's interpretable, fast, works well with TF-IDF features, and suitable for binary classification.

**Q: How does Haar Cascade work?**
> A: It uses a cascade of simple features (Haar-like features) that detect edges, lines, and rectangles. Multiple stages filter out non-face regions quickly, making it efficient for real-time detection.

**Q: What is TF-IDF?**
> A: Term Frequency-Inverse Document Frequency. It converts text to numerical features by weighing how important a word is relative to the entire corpus. Common words get lower weights.

**Q: How can you improve the toxic detection model?**
> A: Use larger datasets (e.g., Kaggle Toxic Comments), try deep learning (LSTM, BERT), add more features, handle imbalanced data, use ensemble methods.

---

## 📁 Project Structure

```
digital-footprint-analyzer/
├── main.py                     # CLI interface (main driver)
├── image_module.py             # Image analysis (CV + OCR)
├── text_module.py              # Text analysis (NLP + ML)
├── risk_engine.py              # Risk assessment engine
├── train_toxic_model.py        # ML model training script
├── requirements.txt            # Python dependencies
├── README_AI_ML.md            # This documentation
│
├── toxic_model.pkl            # Trained ML model (generated)
├── tfidf_vectorizer.pkl       # TF-IDF vectorizer (generated)
├── analysis_report.json       # Analysis output (generated)
│
└── test_image.jpg             # Sample test image (optional)
```

---

## 🔬 Testing

### Test Individual Modules

**Train ML Model:**
```bash
python train_toxic_model.py
```
Expected: Model files created with ~90%+ accuracy

**Test Image Analysis:**
```bash
python image_module.py
```
Expected: Face detection, text extraction works on test_image.jpg

**Test Text Analysis:**
```bash
python text_module.py
```
Expected: PII detected, toxic content classification works

**Test Risk Engine:**
```bash
python risk_engine.py
```
Expected: Weighted scoring and recommendations generated

### Test Complete Pipeline

```bash
python main.py --image test_image.jpg
```

Expected output:
- ✅ All modules initialized
- ✅ Image analyzed
- ✅ Text analyzed
- ✅ Risk report generated
- ✅ JSON file created

---

## 🛠️ Customization

### Adjust Risk Weights

Edit `risk_engine.py`:
```python
self.weights = {
    'image_analysis': 0.4,   # Adjust these values
    'text_privacy': 0.25,
    'text_phishing': 0.15,
    'text_reputation': 0.20
}
```

### Add New PII Patterns

Edit `text_module.py`:
```python
self.patterns = {
    'phone': [...],
    'email': [...],
    'custom': [r'YOUR_REGEX_PATTERN']
}
```

### Improve ML Model

Use larger dataset in `train_toxic_model.py`:
```python
# Replace sample dataset with:
# - Kaggle Toxic Comment Classification
# - Wikipedia Talk Page dataset
# - Custom labeled data
```

---

## ⚠️ Limitations & Future Work

### Current Limitations
- **Small training dataset** - Only 60 samples for toxic detection
- **Simple ID card detection** - Uses heuristics, not deep learning
- **English-only** - PII patterns are English/Indian specific
- **No real-time processing** - Not optimized for speed

### Future Enhancements
1. **Deep Learning Models**
   - Use YOLO/SSD for object detection
   - Use BERT for toxic content detection
   - Use facial recognition (not just detection)

2. **Larger Datasets**
   - Train on 10,000+ toxic/non-toxic samples
   - Use transfer learning (pretrained models)

3. **Additional Features**
   - Logo detection (company logos in images)
   - Emotion detection (facial expressions)
   - Sentiment analysis (positive/negative text)

4. **Web Interface**
   - Integrate with existing Flask app
   - Real-time analysis
   - Visual pipeline display

---

## 📝 Academic Deliverables

✅ **Source Code** - All modules with extensive comments
✅ **Documentation** - This README + inline comments
✅ **Test Data** - Sample images and text
✅ **Results** - JSON output files
✅ **Trained Model** - Pickle files with ML model
✅ **Requirements** - Complete dependency list

---

## 🔐 Ethics & Privacy

- ✅ **No data collection** - All processing is local
- ✅ **No storage** - Results saved only if user requests
- ✅ **Educational purpose** - For awareness, not surveillance
- ✅ **Public data only** - Analyzes user-provided content

---

## 📚 References

### Computer Vision
- Viola, P., & Jones, M. (2001). "Haar Cascade Classifier"
- OpenCV Documentation: https://opencv.org/
- Tesseract OCR: https://github.com/tesseract-ocr/tesseract

### Machine Learning
- Scikit-learn Documentation: https://scikit-learn.org/
- Logistic Regression: https://en.wikipedia.org/wiki/Logistic_regression
- TF-IDF: https://en.wikipedia.org/wiki/Tf%E2%80%93idf

### Datasets
- Toxic Comment Classification: https://kaggle.com/c/jigsaw-toxic-comment-classification-challenge
- Wikipedia Talk Page: https://figshare.com/articles/dataset/Wikipedia_Talk_Labels_Personal_Attacks/4054689

---

## 📞 Support

For issues or questions:
- Check module documentation (comments in source files)
- Review error messages carefully
- Ensure all dependencies are installed
- Verify Tesseract is in PATH

---

**Built with ❤️ for AI/ML Education & Cybersecurity Awareness**

*This project is for educational purposes only.*
