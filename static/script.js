// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const imageInput = document.getElementById('imageInput');
const browseBtn = document.getElementById('browseBtn');
const selectedFile = document.getElementById('selectedFile');
const previewImage = document.getElementById('previewImage');
const fileName = document.getElementById('fileName');
const changeBtn = document.getElementById('changeBtn');
const uploadForm = document.getElementById('uploadForm');
const analyzeBtn = document.getElementById('analyzeBtn');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingStep = document.getElementById('loadingStep');
const pipelineSection = document.getElementById('pipelineSection');
const resultsSection = document.getElementById('resultsSection');

let selectedImageFile = null;

// Upload Area Click
uploadArea.addEventListener('click', () => {
    imageInput.click();
});

browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    imageInput.click();
});

// Drag and Drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('drag-over');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('drag-over');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('drag-over');

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelect(files[0]);
    }
});

// File Input Change
imageInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

// Change Button
changeBtn.addEventListener('click', () => {
    imageInput.click();
});

// Handle File Selection
function handleFileSelect(file) {
    // Validate file type
    const validTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/gif', 'image/bmp', 'image/tiff'];
    if (!validTypes.includes(file.type)) {
        alert('Invalid file type. Please upload an image (PNG, JPG, GIF, BMP, TIFF).');
        return;
    }

    // Validate file size (max 16MB)
    if (file.size > 16 * 1024 * 1024) {
        alert('File too large. Maximum size is 16MB.');
        return;
    }

    selectedImageFile = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        fileName.textContent = file.name;

        // Hide upload area, show preview
        uploadArea.style.display = 'none';
        selectedFile.style.display = 'flex';
        analyzeBtn.disabled = false;
    };
    reader.readAsDataURL(file);
}

// Form Submission
uploadForm.addEventListener('submit', async (e) => {
    e.preventDefault();

    if (!selectedImageFile) {
        alert('Please select an image first.');
        return;
    }

    // Show loading overlay
    loadingOverlay.style.display = 'flex';
    pipelineSection.style.display = 'none';
    resultsSection.style.display = 'none';

    // Prepare form data
    const formData = new FormData();
    formData.append('image', selectedImageFile);

    try {
        // Update loading text
        loadingStep.textContent = 'Uploading image...';

        // Animate pipeline steps
        animatePipeline();

        // Send request
        const response = await fetch('/analyze', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error('Analysis failed');
        }

        const result = await response.json();

        // Hide loading
        loadingOverlay.style.display = 'none';

        // Display results
        displayResults(result);

    } catch (error) {
        console.error('Error:', error);
        loadingOverlay.style.display = 'none';
        alert('Analysis failed. Please make sure Tesseract OCR is installed and try again.');
    }
});

// Animate Pipeline Steps
function animatePipeline() {
    pipelineSection.style.display = 'block';
    pipelineSection.scrollIntoView({ behavior: 'smooth' });

    const steps = [
        { id: 'step-resize', name: 'Resizing image...', delay: 500 },
        { id: 'step-grayscale', name: 'Converting to grayscale...', delay: 1000 },
        { id: 'step-denoise', name: 'Removing noise...', delay: 1500 },
        { id: 'step-threshold', name: 'Applying thresholding...', delay: 2000 },
        { id: 'step-ocr', name: 'Extracting text with OCR...', delay: 2500 },
        { id: 'step-nlp', name: 'Correcting text with NLP...', delay: 3500 },
        { id: 'step-risk', name: 'Analyzing risks...', delay: 4000 }
    ];

    steps.forEach(step => {
        setTimeout(() => {
            const element = document.getElementById(step.id);
            element.classList.add('active');
            loadingStep.textContent = step.name;

            // Mark as completed after a short delay
            setTimeout(() => {
                element.classList.remove('active');
                element.classList.add('completed');
            }, 400);
        }, step.delay);
    });
}

// Display Results
function displayResults(result) {
    const { risk_report, extracted_text, corrected_text } = result;

    // Show results section
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Update risk scores
    updateRiskCard('privacy', risk_report.privacy);
    updateRiskCard('phishing', risk_report.phishing);
    updateRiskCard('reputation', risk_report.reputation);

    // Display extracted text
    const extractedTextEl = document.getElementById('extractedText');
    extractedTextEl.textContent = corrected_text || extracted_text || 'No text detected';

    // Display PII findings
    displayPIIFindings(risk_report.privacy.findings);

    // Display recommendations
    displayRecommendations(risk_report.recommendations);
}

// Update Risk Card
function updateRiskCard(type, data) {
    const scoreEl = document.getElementById(`${type}Score`);
    const detailsEl = document.getElementById(`${type}Details`);

    const score = data.score.toLowerCase();
    scoreEl.textContent = data.score;
    scoreEl.className = `risk-score ${score}`;

    // Add details
    let details = '';
    if (type === 'privacy') {
        details = `${data.total_pii_count} PII items detected`;
    } else if (type === 'phishing') {
        details = `${data.risk_count} risk factors identified`;
    } else if (type === 'reputation') {
        details = `${data.issue_count} issues found`;
    }

    detailsEl.textContent = details;
}

// Display PII Findings
function displayPIIFindings(findings) {
    const piiList = document.getElementById('piiList');
    piiList.innerHTML = '';

    const icons = {
        phone_numbers: '📞',
        emails: '📧',
        aadhar_numbers: '🆔',
        pan_cards: '💳',
        addresses: '🏠',
        locations: '📍'
    };

    const labels = {
        phone_numbers: 'Phone Numbers',
        emails: 'Email Addresses',
        aadhar_numbers: 'Aadhar Numbers',
        pan_cards: 'PAN Cards',
        addresses: 'Physical Addresses',
        locations: 'Locations'
    };

    let hasPII = false;

    for (const [key, values] of Object.entries(findings)) {
        if (values && values.length > 0) {
            hasPII = true;

            const item = document.createElement('div');
            item.className = 'pii-item';

            item.innerHTML = `
                <div class="pii-icon">${icons[key] || '⚠️'}</div>
                <div class="pii-content">
                    <div class="pii-type">${labels[key] || key}</div>
                    <div class="pii-values">${values.join(', ')}</div>
                </div>
            `;

            piiList.appendChild(item);
        }
    }

    if (!hasPII) {
        piiList.innerHTML = '<p style="color: var(--text-muted); text-align: center;">✅ No sensitive PII detected</p>';
    }
}

// Display Recommendations
function displayRecommendations(recommendations) {
    const recList = document.getElementById('recommendationsList');
    recList.innerHTML = '';

    recommendations.forEach((rec, index) => {
        const item = document.createElement('div');
        item.className = 'recommendation-item';
        item.innerHTML = `<strong>${index + 1}.</strong> ${rec}`;
        recList.appendChild(item);
    });
}
