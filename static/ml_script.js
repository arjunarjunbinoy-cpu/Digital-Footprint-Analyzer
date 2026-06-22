// Digital Footprint Analyzer - Interactive JavaScript

// DOM Elements
const analyzerForm = document.getElementById('analyzerForm');
const uploadArea = document.getElementById('uploadArea');
const imageInput = document.getElementById('imageInput');
const imagePreview = document.getElementById('imagePreview');
const previewImg = document.getElementById('previewImg');
const removeImageBtn = document.getElementById('removeImage');
const textInput = document.getElementById('textInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const loadingSection = document.getElementById('loadingSection');
const resultsSection = document.getElementById('resultsSection');
const newAnalysisBtn = document.getElementById('newAnalysisBtn');

// State
let selectedFile = null;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
});

// Setup Event Listeners
function setupEventListeners() {
    // Upload area click
    uploadArea.addEventListener('click', (e) => {
        if (e.target !== removeImageBtn) {
            imageInput.click();
        }
    });

    // File input change
    imageInput.addEventListener('change', handleFileSelect);

    // Remove image
    removeImageBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        clearImage();
    });

    // Drag and drop
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', handleDrop);

    // Form submit
    analyzerForm.addEventListener('submit', handleSubmit);

    // New analysis button
    newAnalysisBtn.addEventListener('click', resetForm);

    // Toggle buttons for detailed info
    document.getElementById('toggleText')?.addEventListener('click', function () {
        toggleSection('extractedTextSection', this);
    });

    document.getElementById('togglePII')?.addEventListener('click', function () {
        toggleSection('piiBreakdownSection', this);
    });
}

// Toggle collapsible sections
function toggleSection(sectionId, button) {
    const section = document.getElementById(sectionId);
    const icon = button.querySelector('.toggle-icon');

    if (section.style.display === 'none') {
        section.style.display = 'block';
        icon.classList.add('open');
    } else {
        section.style.display = 'none';
        icon.classList.remove('open');
    }
}

// File Selection
function handleFileSelect(e) {
    const file = e.target.files[0];
    if (file) {
        displayImage(file);
    }
}

function displayImage(file) {
    selectedFile = file;

    // Create preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImg.src = e.target.result;
        uploadArea.querySelector('.upload-content').style.display = 'none';
        imagePreview.style.display = 'block';
    };
    reader.readAsDataURL(file);
}

function clearImage() {
    selectedFile = null;
    imageInput.value = '';
    previewImg.src = '';
    uploadArea.querySelector('.upload-content').style.display = 'block';
    imagePreview.style.display = 'none';
}

// Drag and Drop
function handleDragOver(e) {
    e.preventDefault();
    uploadArea.classList.add('drag-over');
}

function handleDragLeave(e) {
    e.preventDefault();
    uploadArea.classList.remove('drag-over');
}

function handleDrop(e) {
    e.preventDefault();
    uploadArea.classList.remove('drag-over');

    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        displayImage(file);
    }
}

// Form Submission
async function handleSubmit(e) {
    e.preventDefault();

    // Validate
    if (!selectedFile && !textInput.value.trim()) {
        alert('Please provide an image or text to analyze');
        return;
    }

    // Prepare form data
    const formData = new FormData();
    if (selectedFile) {
        formData.append('image', selectedFile);
    }
    if (textInput.value.trim()) {
        formData.append('text', textInput.value.trim());
    }

    // Show loading
    showLoading();

    try {
        // Send request
        const response = await fetch('/analyze', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            // Display results
            displayResults(data.results, data.uploaded_filename || '');
        } else {
            alert('Analysis failed: ' + data.error);
            hideLoading();
        }
    } catch (error) {
        console.error('Error:', error);
        alert('An error occurred during analysis. Please try again.');
        hideLoading();
    }
}

// Loading State
function showLoading() {
    analyzerForm.parentElement.style.display = 'none';
    loadingSection.style.display = 'block';
    resultsSection.style.display = 'none';

    // Animate steps
    const steps = ['step1', 'step2', 'step3', 'step4', 'step5'];
    steps.forEach((stepId, index) => {
        setTimeout(() => {
            document.querySelectorAll('.step').forEach(s => s.classList.remove('active'));
            document.getElementById(stepId).classList.add('active');
        }, index * 800);
    });
}

function hideLoading() {
    loadingSection.style.display = 'none';
    analyzerForm.parentElement.style.display = 'block';
}

// Display Results
function displayResults(results, uploadedFilename) {
    // Hide loading, show results
    loadingSection.style.display = 'none';
    resultsSection.style.display = 'block';

    // Remove any previous blur banner/button
    const old = document.getElementById('faceBlurBanner');
    if (old) old.remove();
    const oldBtn = document.getElementById('blurDownloadBtn');
    if (oldBtn) oldBtn.remove();

    // Face + ID Blur Warning Banner
    if (results.face_blur_warning && results.face_blur_message) {
        const banner = document.createElement('div');
        banner.id = 'faceBlurBanner';
        banner.style.cssText = 'background:rgba(239,68,68,0.15);border:1.5px solid #ef4444;border-radius:12px;padding:16px 20px;margin-bottom:24px;display:flex;align-items:flex-start;gap:14px;';
        banner.innerHTML = `
            <span style="font-size:1.8rem">🚨</span>
            <div>
                <strong style="color:#ef4444;font-size:1rem;">Face Blur Warning</strong>
                <p style="color:#f1f5f9;font-size:0.92rem;margin-top:4px;line-height:1.6;">
                    ${results.face_blur_message}
                </p>
            </div>`;
        resultsSection.insertBefore(banner, resultsSection.firstChild);
    }

    // Blur & Download button (show when image was uploaded)
    if (uploadedFilename) {
        const blurBtn = document.createElement('a');
        blurBtn.id = 'blurDownloadBtn';
        blurBtn.href = `/blur/${encodeURIComponent(uploadedFilename)}`;
        blurBtn.download = '';
        blurBtn.style.cssText = [
            'display:flex', 'align-items:center', 'justify-content:center', 'gap:10px',
            'width:100%', 'padding:14px 24px', 'margin-bottom:24px',
            'background:linear-gradient(135deg,#6366f1,#8b5cf6)',
            'color:white', 'font-size:1rem', 'font-weight:700',
            'border-radius:12px', 'text-decoration:none',
            'box-shadow:0 4px 20px rgba(99,102,241,0.4)',
            'transition:transform 0.2s,box-shadow 0.2s'
        ].join(';');
        blurBtn.innerHTML = '🌫️ Download Image with Faces Blurred';
        blurBtn.addEventListener('mouseover', () => {
            blurBtn.style.transform = 'translateY(-2px)';
            blurBtn.style.boxShadow = '0 8px 30px rgba(99,102,241,0.6)';
        });
        blurBtn.addEventListener('mouseout', () => {
            blurBtn.style.transform = '';
            blurBtn.style.boxShadow = '0 4px 20px rgba(99,102,241,0.4)';
        });
        resultsSection.insertBefore(blurBtn, resultsSection.firstChild);
    }

    // Overall Risk
    const { overall_risk, image_analysis, text_analysis, detailed_scores, recommendations, summary } = results;

    document.getElementById('overallRiskLevel').textContent = overall_risk.risk_level;
    document.getElementById('overallRiskLevel').className = `risk-level ${overall_risk.risk_level}`;
    document.getElementById('overallRiskScore').textContent = overall_risk.risk_score.toFixed(2);
    document.getElementById('riskSummary').textContent = summary;

    // Risk bar
    const riskBarFill = document.getElementById('riskBarFill');
    const percentage = (overall_risk.risk_score / 3.0) * 100;
    riskBarFill.style.width = percentage + '%';

    let barColor = 'var(--gradient-success)';
    if (overall_risk.risk_level === 'MEDIUM') barColor = 'var(--gradient-warning)';
    if (overall_risk.risk_level === 'HIGH') barColor = 'var(--gradient-danger)';
    riskBarFill.style.background = barColor;

    // Image Analysis
    displayImageAnalysis(image_analysis, detailed_scores.image_analysis);

    // Privacy Risk
    displayPrivacyRisk(text_analysis, detailed_scores.text_analysis.privacy_risk);

    // Phishing Risk
    displayPhishingRisk(detailed_scores.text_analysis.phishing_risk);

    // Reputation Risk
    displayReputationRisk(text_analysis.toxic_content, detailed_scores.text_analysis.reputation_risk);

    // Recommendations
    displayRecommendations(recommendations);

    // Detailed Information
    displayDetailedInfo(results.detailed_info);
}


// Display Detailed Information
function displayDetailedInfo(detailedInfo) {
    // Extracted Text
    const textLength = document.getElementById('textLength');
    const textContent = document.getElementById('extractedTextContent');

    if (detailedInfo.extracted_text && detailedInfo.extracted_text.trim()) {
        textLength.textContent = detailedInfo.text_length;
        textContent.textContent = detailedInfo.extracted_text;
    } else {
        textLength.textContent = '0';
        textContent.textContent = 'No text extracted from image.';
    }

    // PII Breakdown
    const piiContent = document.getElementById('piiBreakdownContent');
    const pii = detailedInfo.pii_breakdown;

    const categories = [
        { key: 'names', label: 'Person Names', icon: '👤' },
        { key: 'phone_numbers', label: 'Phone Numbers', icon: '📞' },
        { key: 'emails', label: 'Email Addresses', icon: '📧' },
        { key: 'locations', label: 'Locations', icon: '📍' },
        { key: 'aadhar', label: 'Aadhar Numbers', icon: '🆔' },
        { key: 'pan', label: 'PAN Numbers', icon: '💳' },
        { key: 'dob', label: 'Date of Birth', icon: '🎂' },
        { key: 'gender', label: 'Gender', icon: '🧑' },
        { key: 'courses', label: 'Course / Program', icon: '🎓' },
        { key: 'organizations', label: 'Organization', icon: '🏫' },
        { key: 'mrz', label: 'MRZ (Passport)', icon: '🛂' },
        { key: 'bank_card_numbers', label: 'Bank Card Numbers', icon: '💳' },
        { key: 'bank_card_expiry', label: 'Card Expiry', icon: '📅' },
        { key: 'bank_card_cvv', label: 'CVV / Security Code', icon: '🔐' },
    ];

    let html = '<div class="pii-item-list">';

    categories.forEach(cat => {
        const items = pii[cat.key] || [];
        if (items.length > 0) {
            html += `
                <div class="pii-category">
                    <div class="pii-category-title">
                        ${cat.icon} ${cat.label}
                        <span class="pii-category-count">${items.length}</span>
                    </div>
                    <div class="pii-values">
                        ${items.map(item => `<span class="pii-value">${item}</span>`).join('')}
                    </div>
                </div>`;
        }
    });

    // Structured Address
    if (pii.address) {
        const comp = pii.address_components || {};
        html += `
            <div class="pii-category">
                <div class="pii-category-title">🏠 Address</div>
                <div class="pii-values">
                    <span class="pii-value">${pii.address}</span>
                </div>
                ${comp.street || comp.city || comp.state || comp.pin ? `
                <div style="margin-top:8px;font-size:0.82rem;color:var(--text-secondary);display:flex;gap:10px;flex-wrap:wrap;">
                    ${comp.street ? `<span>🛣️ ${comp.street}</span>` : ''}
                    ${comp.city ? `<span>🏙️ ${comp.city}</span>` : ''}
                    ${comp.state ? `<span>📌 ${comp.state}</span>` : ''}
                    ${comp.pin ? `<span>📮 PIN: ${comp.pin}</span>` : ''}
                </div>` : ''}
            </div>`;
    }

    // MRZ Parsed Fields
    if (pii.mrz_parsed && Object.keys(pii.mrz_parsed).length > 0) {
        const p = pii.mrz_parsed;
        html += `
            <div class="pii-category" style="border-left-color:#f59e0b">
                <div class="pii-category-title">🛂 MRZ Decoded Fields</div>
                <div style="font-size:0.85rem;color:var(--text-secondary);display:flex;flex-wrap:wrap;gap:10px;margin-top:8px;">
                    ${p.doc_type ? `<span>Type: <b>${p.doc_type}</b></span>` : ''}
                    ${p.country ? `<span>Country: <b>${p.country}</b></span>` : ''}
                    ${p.name_raw ? `<span>Name: <b>${p.name_raw}</b></span>` : ''}
                    ${p.passport_no ? `<span>Passport No: <b>${p.passport_no}</b></span>` : ''}
                    ${p.nationality ? `<span>Nationality: <b>${p.nationality}</b></span>` : ''}
                    ${p.dob_mrz ? `<span>DOB: <b>${p.dob_mrz}</b></span>` : ''}
                    ${p.sex ? `<span>Sex: <b>${p.sex}</b></span>` : ''}
                    ${p.expiry_mrz ? `<span>Expiry: <b>${p.expiry_mrz}</b></span>` : ''}
                </div>
            </div>`;
    }

    if (html === '<div class="pii-item-list">') {
        html += '<p style="color: var(--text-secondary);">No PII detected in the analyzed text.</p>';
    }

    html += '</div>';
    piiContent.innerHTML = html;
}


// Display Image Analysis
function displayImageAnalysis(imageAnalysis, detailedScores) {
    const badge = document.getElementById('imageRiskBadge');
    const details = document.getElementById('imageDetails');

    badge.textContent = detailedScores.risk_level;
    badge.className = `score-badge ${detailedScores.risk_level}`;

    const items = [
        {
            icon: '👤',
            text: 'Faces Detected',
            value: imageAnalysis.face_detected ? `Yes (${imageAnalysis.face_count})` : 'No'
        },
        {
            icon: '📝',
            text: 'Text Extracted',
            value: imageAnalysis.text_found ? 'Yes' : 'No'
        },
        {
            icon: '🪪',
            text: 'ID Card Detected',
            value: imageAnalysis.id_card_detected ? 'Yes' : 'No'
        },
        {
            icon: '📊',
            text: 'Metadata Found',
            value: imageAnalysis.metadata_found ? 'Yes' : 'No'
        },
        {
            icon: '📍',
            text: 'GPS Data',
            value: imageAnalysis.gps_data_present ? 'Yes' : 'No'
        }
    ];

    details.innerHTML = items.map(item => `
        <div class="detail-item">
            <span class="detail-icon">${item.icon}</span>
            <span class="detail-text">${item.text}</span>
            <span class="detail-value">${item.value}</span>
        </div>
    `).join('');
}

// Display Privacy Risk
function displayPrivacyRisk(textAnalysis, privacyRisk) {
    const badge = document.getElementById('privacyRiskBadge');
    const details = document.getElementById('privacyDetails');

    badge.textContent = privacyRisk.risk_level;
    badge.className = `score-badge ${privacyRisk.risk_level}`;

    const pii = textAnalysis.pii_detected;
    const items = [
        {
            icon: '👤',
            text: 'Person Names',
            value: pii.names?.length || 0
        },
        {
            icon: '📞',
            text: 'Phone Numbers',
            value: pii.phone_numbers?.length || 0
        },
        {
            icon: '📧',
            text: 'Email Addresses',
            value: pii.emails?.length || 0
        },
        {
            icon: '🆔',
            text: 'Aadhar Numbers',
            value: pii.aadhar?.length || 0
        },
        {
            icon: '💳',
            text: 'PAN Numbers',
            value: pii.pan?.length || 0
        },
        {
            icon: '📍',
            text: 'Locations',
            value: pii.locations?.length || 0
        },
        {
            icon: '🎓',
            text: 'Courses/Programs',
            value: pii.courses?.length || 0
        },
        {
            icon: '🏫',
            text: 'Organizations',
            value: pii.organizations?.length || 0
        }
    ];

    details.innerHTML = items.map(item => `
        <div class="detail-item">
            <span class="detail-icon">${item.icon}</span>
            <span class="detail-text">${item.text}</span>
            <span class="detail-value" style="color:${item.value > 0 ? 'var(--success)' : 'var(--text-secondary)'}">
                ${item.value > 0 ? 'Detected' : 'Not Detected'}
            </span>
        </div>
    `).join('');
}


// Display Phishing Risk
function displayPhishingRisk(phishingRisk) {
    const badge = document.getElementById('phishingRiskBadge');
    const details = document.getElementById('phishingDetails');

    badge.textContent = phishingRisk.risk_level;
    badge.className = `score-badge ${phishingRisk.risk_level}`;

    details.innerHTML = `
        <div class="detail-item">
            <span class="detail-icon">🎣</span>
            <span class="detail-text">Vulnerability Level</span>
            <span class="detail-value">${phishingRisk.risk_level}</span>
        </div>
        <div class="detail-item">
            <span class="detail-icon">ℹ️</span>
            <span class="detail-text">Exposed information may attract phishing attempts. Enable two-factor authentication.</span>
        </div>
    `;
}

// Display Reputation Risk
function displayReputationRisk(toxicContent, reputationRisk) {
    const badge = document.getElementById('reputationRiskBadge');
    const details = document.getElementById('reputationDetails');

    badge.textContent = reputationRisk.risk_level;
    badge.className = `score-badge ${reputationRisk.risk_level}`;

    const toxicityPercentage = (toxicContent.toxicity_score * 100).toFixed(1);

    details.innerHTML = `
        <div class="detail-item">
            <span class="detail-icon">💬</span>
            <span class="detail-text">Toxic Content</span>
            <span class="detail-value">${toxicContent.is_toxic ? 'Detected' : 'Not Detected'}</span>
        </div>
        <div class="detail-item">
            <span class="detail-icon">📊</span>
            <span class="detail-text">Toxicity Score</span>
            <span class="detail-value">${toxicityPercentage}%</span>
        </div>
        <div class="detail-item">
            <span class="detail-icon">🎯</span>
            <span class="detail-text">Confidence</span>
            <span class="detail-value">${toxicContent.confidence}</span>
        </div>
    `;
}

// Display Recommendations
function displayRecommendations(recommendations) {
    const list = document.getElementById('recommendationsList');

    if (recommendations.length === 0) {
        list.innerHTML = '<p class="detail-text">No recommendations at this time.</p>';
        return;
    }

    list.innerHTML = recommendations.map(rec => {
        const severityClass = rec.severity.toLowerCase();
        return `
            <div class="recommendation-item ${severityClass}">
                <div>
                    <div class="recommendation-severity">${rec.severity}</div>
                    <div class="recommendation-category" style="font-size: 0.85rem; color: var(--text-secondary); margin-top: 4px;">${rec.category}</div>
                </div>
                <div class="recommendation-message">${rec.message}</div>
            </div>
        `;
    }).join('');
}

// Reset Form
function resetForm() {
    clearImage();
    textInput.value = '';
    analyzerForm.parentElement.style.display = 'block';
    resultsSection.style.display = 'none';
    window.scrollTo({ top: 0, behavior: 'smooth' });
}
