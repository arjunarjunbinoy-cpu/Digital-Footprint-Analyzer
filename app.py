from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
import base64
from image_processor import ImageProcessor
from nlp_corrector import NLPCorrector
from risk_analyzer import RiskAnalyzer

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}

# Initialize pipeline components
image_processor = ImageProcessor()
nlp_corrector = NLPCorrector()
risk_analyzer = RiskAnalyzer()

# Create upload directory
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def image_to_base64(image_path):
    """Convert image to base64 for web display"""
    try:
        with open(image_path, 'rb') as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except:
        return None

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Main analysis endpoint
    Processes uploaded image through complete pipeline
    """
    try:
        # Check if file was uploaded
        if 'image' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: PNG, JPG, JPEG, GIF, BMP, TIFF'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        print(f"\n{'='*60}")
        print(f"📁 Processing: {filename}")
        print(f"{'='*60}")
        
        # PIPELINE EXECUTION
        
        # Stages 1-5: Image Processing + OCR
        extracted_text, pipeline_stages = image_processor.process_image(filepath)
        
        # Stage 6: NLP Correction
        corrected_text = nlp_corrector.correct_text(extracted_text)
        
        # Stage 7: Risk Analysis
        risk_report = risk_analyzer.analyze(corrected_text)
        
        # Convert pipeline stage images to base64 for display
        pipeline_images = {}
        for stage_name, image_array in pipeline_stages.items():
            # Save to temp file
            temp_path = os.path.join(app.config['UPLOAD_FOLDER'], f'temp_{stage_name}.png')
            import cv2
            cv2.imwrite(temp_path, image_array)
            
            # Convert to base64
            b64_img = image_to_base64(temp_path)
            if b64_img:
                pipeline_images[stage_name] = b64_img
            
            # Clean up temp file
            try:
                os.remove(temp_path)
            except:
                pass
        
        # Original image as base64
        original_b64 = image_to_base64(filepath)
        
        # Prepare response
        response = {
            'success': True,
            'filename': filename,
            'original_image': original_b64,
            'pipeline_stages': pipeline_images,
            'extracted_text': extracted_text,
            'corrected_text': corrected_text,
            'risk_report': risk_report
        }
        
        print(f"\n✅ Analysis complete for: {filename}\n")
        
        return jsonify(response)
    
    except Exception as e:
        print(f"\n❌ Error: {str(e)}\n")
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/analyze-text', methods=['POST'])
def analyze_text():
    """
    Text-only analysis endpoint
    For analyzing social media posts, bios, etc.
    """
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text.strip():
            return jsonify({'error': 'No text provided'}), 400
        
        print(f"\n{'='*60}")
        print(f"📝 Analyzing text input")
        print(f"{'='*60}")
        
        # Stage 6: NLP Correction
        corrected_text = nlp_corrector.correct_text(text)
        
        # Stage 7: Risk Analysis
        risk_report = risk_analyzer.analyze(corrected_text)
        
        response = {
            'success': True,
            'original_text': text,
            'corrected_text': corrected_text,
            'risk_report': risk_report
        }
        
        print(f"\n✅ Text analysis complete\n")
        
        return jsonify(response)
    
    except Exception as e:
        print(f"\n❌ Error: {str(e)}\n")
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'pipeline': 'operational',
        'components': {
            'image_processor': 'ready',
            'nlp_corrector': 'ready',
            'risk_analyzer': 'ready'
        }
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 DIGITAL FOOTPRINT ANALYZER")
    print("="*60)
    print("📊 Pipeline: Image → Resize → Grayscale → Noise Removal →")
    print("            Thresholding → OCR → NLP Correction → Risk Analysis")
    print("="*60)
    print("\n🌐 Server starting on http://localhost:5001")
    print("   Press Ctrl+C to stop\n")
    
    app.run(debug=True, host='0.0.0.0', port=5001)
