"""
TEXT ANALYSIS MODULE
Digital Footprint Analyzer - AI/ML Component

AI Techniques Used:
1. Text Preprocessing (NLP basics)
2. Regex Pattern Matching (PII detection)
3. TF-IDF Vectorization
4. Logistic Regression (ML classifier for toxic content)
5. BERT NER (fine-tuned bert-base-uncased for Indian PII entity recognition)

This module analyzes text to detect PII and assess privacy, phishing, and reputation risks.
"""

import re
import pickle
import os
import json
from collections import defaultdict


class TextAnalyzer:
    """
    Complete text analysis for privacy, phishing, and reputation risk assessment.
    
    Features:
    - Text cleaning and preprocessing
    - PII detection (phone, email, location)
    - ML-based toxic content detection
    - Multi-dimensional risk scoring
    """
    
    def __init__(self):
        """Initialize the text analyzer with ML models and patterns."""

        # Load ML model for toxic content detection
        self.toxic_model = None
        self.vectorizer = None
        self.load_toxic_model()

        # Define PII detection patterns (Regex)
        self.setup_patterns()

        # Location keywords for Indian context
        self.setup_location_keywords()

        # Lazy-load BERT NER (only when available)
        self._bert_ner = None

    def _get_bert_ner(self):
        """Return shared BERT NER instance (loads on first call)."""
        if self._bert_ner is None:
            try:
                from bert_ner_module import get_bert_ner
                self._bert_ner = get_bert_ner()
            except Exception as e:
                print(f"[TextAnalyzer] BERT NER unavailable: {e}")
                self._bert_ner = False   # mark as unavailable
        return self._bert_ner if self._bert_ner else None

    def load_toxic_model(self):
        """
        Load the pretrained toxic content detection model.
        
        The model should be trained using train_toxic_model.py first.
        If model files don't exist, toxic detection will be skipped.
        """
        try:
            if os.path.exists('toxic_model.pkl') and os.path.exists('tfidf_vectorizer.pkl'):
                with open('toxic_model.pkl', 'rb') as f:
                    self.toxic_model = pickle.load(f)
                
                with open('tfidf_vectorizer.pkl', 'rb') as f:
                    self.vectorizer = pickle.load(f)
                
                print("✅ Loaded toxic content detection model")
            else:
                print("⚠️  Toxic model not found. Run train_toxic_model.py first.")
                print("   Toxic detection will be skipped.")
        
        except Exception as e:
            print(f"⚠️  Error loading toxic model: {e}")
    
    def setup_patterns(self):
        """
        Setup regex patterns for PII detection.
        
        Regex (Regular Expressions):
        - Pattern matching language
        - Used to find specific text patterns
        - Common in data extraction and validation
        
        PII (Personally Identifiable Information):
        - Phone numbers, emails, addresses, IDs, etc.
        - Privacy-sensitive data that can identify individuals
        """
        self.patterns = {
            'phone': [
                r'\+?91[-.\s]?\d{10}',  # Indian numbers with country code
                r'\b0\d{2,4}[-.\s]\d{6,8}(?:/\d+)?\b',  # Landline: 0480-2781897/8 or 011-23456789
                r'Ph\.?\s*[:\-]?\s*[0-9][0-9\-/]{8,}',   # Ph: 0480-2781897/8 style
                r'Phone\s*[:\-]?\s*[\+0-9][0-9\-\s\.]{8,}',
                r'\+?\d{1,3}[-.\s]?\(?\d{1,4}\)?[-.\s]?\d{1,4}[-.\s]?\d{1,9}',
                r'\b\d{10}\b',
                r'\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b',
                r'\b\d{5}[-.\s]?\d{5}\b',
            ],
            'email': [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            ],
            # Enhanced Aadhar patterns to handle OCR variations
            'aadhar': [
                # Standard 12-digit format with various separators
                r'\b\d{4}[-.\s]\d{4}[-.\s]\d{4}\b',
                r'\b\d{4}\s+\d{4}\s+\d{4}\b',
                # Continuous 12 digits
                r'\b\d{12}\b',
                # Partial patterns (OCR might split them)
                r'\b\d{4}[-.\s]?\d{4}[-.\s]?\d{4}\b',
                # With inconsistent spacing
                r'\d{4}\s?\d{4}\s?\d{4}',
            ],
            'pan': [
                # PAN format: AAAAA9999A (5 uppercase letters, 4 digits, 1 uppercase letter)
                # 4th letter encodes entity type: C,P,H,F,A,T,B,L,J,G
                r'\b[A-Z]{5}[0-9]{4}[A-Z]\b',
            ],
            'address': [
                r'\b\d+[,.\s]+[A-Za-z\s]+(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Building|Apartment|Flat|Floor)\b',
                r'Pin\s*[:\-]?\s*\d{6}',   # Pin code from ID cards
                r'\bP\.?O\.?\s+[A-Za-z]+',  # P.O. (Post Office) address
            ],
            'names': [
                # Labeled name fields
                r'(?:Name|Student Name|Employee Name|Holder Name)\s*[:\-]\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',
                # All caps names (like on ID cards: ABHI PAUL)
                r'\b([A-Z]{2,}(?:\s+[A-Z]{2,})+)\b',
            ],
            'organizations': [
                # Specific college patterns
                r'([A-Z][A-Za-z\s]+(?:College|University|Institute|School|ICCS)[A-Za-z\s]*)',
                r'(?:College|Institute|University|School|Company|Government)\s+(?:of\s+)?([A-Za-z&\s]+)',
            ],
            'courses': [
                # Student courses from ID cards - require full degree keyword
                r'(?:B\.?Tech|M\.?Tech|BCA|MCA|B\.Sc|M\.Sc|BBA|MBA|B\.E|M\.E|Ph\.?D)[\.\s]*[-\u2013]?[\s]*(?:CSE|ECE|ME|CE|EE|IT|AI|MBA|CS|[A-Z]{2,3})',
            ],
            # Date of birth patterns (common in Aadhar)
            'dob': [
                r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
                r'\b(?:DOB|Date of Birth|Born)\s*[:\-]?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
            ],
            # Gender detection — require label to avoid standalone 'M'/'F' false positives
            'gender': [
                r'\b(?:Gender|Sex)\s*[:\-]?\s*(Male|Female|MALE|FEMALE|M|F)\b',
                r'\b(Male|Female|MALE|FEMALE)\b',
            ],
            # MRZ - Machine Readable Zone on passports (STRICT: only exact 44-char lines)
            'mrz': [
                r'[A-Z0-9<]{44}',
            ],
            # Bank card patterns
        'bank_card': [
            # 16-digit card number with optional spaces/dashes (Visa/MC/Rupay)
            r'\b(?:\d{4}[\s\-]?){3}\d{4}\b',
            # Expiry MM/YY or MM/YYYY
            r'\b(?:Exp(?:iry)?|Valid(?:\s+Thru)?|Expiration)\s*[:\-]?\s*(\d{2}[/\-]\d{2,4})\b',
            r'\b(0[1-9]|1[0-2])[/\-]\d{2,4}\b',
            # CVV/CVC
            r'\b(?:CVV|CVC|CCV|Security\s+Code)\s*[:\-]?\s*(\d{3,4})\b',
        ],
        # Indian Driving Licence number patterns
        # Format: SS-RR-YYYY-NNNNNNN  (e.g. KL10-2024-0123456 or DL0120230012345)
        'driving_license': [
            r'\b[A-Z]{2}[\s\-]?\d{2}[\s\-]?\d{4}[\s\-]?\d{7}\b',
            r'\b[A-Z]{2}\d{13}\b',
            r'(?:DL|Driving Licen[sc]e|Licence No\.?)\s*[:\-]?\s*([A-Z0-9\-\s]{10,20})',
        ],
        # Bank Account number patterns
        # Indian account numbers are 9-18 digits; require a label to avoid false positives
        'bank_account': [
            r'(?:A/c|Acc(?:ount)?|A\.C\.)\s*(?:No\.?|Number|Num\.?)?\s*[:\-]?\s*(\d[\d\s]{8,17}\d)',
            r'(?:Bank\s+Account|Savings\s+Account|Current\s+Account)\s*(?:No\.?|Number)?\s*[:\-]?\s*([\d\s]{9,18})',
        ],
        # IFSC Code (Indian bank branch identifier)  — exactly 11 chars: 4 alpha + 0 + 6 digit/alpha
        'ifsc': [
            r'\b(?:IFSC|IFSC\s+Code)\s*[:\-]?\s*([A-Z]{4}0[A-Z0-9]{6})\b',
            r'\b[A-Z]{4}0[A-Z0-9]{6}\b',
        ],
    }

    
    def setup_location_keywords(self):
        """
        Setup location keywords for privacy risk detection.
        
        Location mentions can reveal:
        - Home city/state
        - Workplace
        - Educational institution
        - Frequently visited places
        """
        self.location_keywords = [
            # Major Indian cities
            'mumbai', 'delhi', 'bangalore', 'kolkata', 'chennai', 'hyderabad',
            'pune', 'ahmedabad', 'jaipur', 'surat', 'lucknow', 'kanpur',
            'nagpur', 'visakhapatnam', 'bhopal', 'patna', 'vadodara', 'ghaziabad',
            'thiruvananthapuram', 'kochi', 'ernakulam', 'kottayam',
            'thrissur', 'kozhikode', 'palakkad', 'malappuram',
            
            # States
            'maharashtra', 'karnataka', 'tamil nadu', 'gujarat', 'rajasthan',
            'uttar pradesh', 'west bengal', 'andhra pradesh', 'telangana',
            'kerala',
            
            # General
            'india', 'indian'
            # NOTE: removed 'college', 'university', 'institute' — not actual locations
        ]
    
    def clean_text(self, text):
        """
        Stage 1: Text Preprocessing and Cleaning
        
        Steps:
        1. Convert to lowercase (normalization)
        2. Remove extra whitespace
        3. Preserve special characters for PII detection
        
        Note: We don't remove special characters because:
        - Phone numbers have -, +, ()
        - Emails have @, .
        - Addresses have commas, periods
        
        Args:
            text (str): Raw input text
            
        Returns:
            str: Cleaned text
        """
        if not text:
            return ""
        
        # Convert to lowercase for consistency
        text = text.lower()
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def is_valid_phone_number(self, phone_str):
        """
        Validate if a phone number is likely real (not a false positive).
        Strict mode: reduces 16-number results down to real phones.
        """
        # Remove all non-digits
        digits_only = re.sub(r'\D', '', phone_str)

        # Must have exactly 7-12 digits
        if len(digits_only) < 7 or len(digits_only) > 12:
            return False

        # All same digit (e.g., 0000000000)
        if len(set(digits_only)) == 1:
            return False

        # Too few unique digits (likely account number or code)
        if len(set(digits_only)) < 3:
            return False

        # Reject year-range patterns like 2024, 2025, 2026, 2027
        if re.match(r'^20\d{2}$', digits_only):
            return False

        # Reject sequences that look like year ranges e.g. 20242027
        if re.match(r'^(19|20)\d{2}(19|20)\d{2}$', digits_only):
            return False

        # Reject pure sequential (ascending or descending)
        if digits_only in ('0123456789', '1234567890', '9876543210',
                           '1234567', '9876543', '12345678', '87654321'):
            return False

        # 10-digit Indian mobile: must start with 6-9
        if len(digits_only) == 10 and digits_only[0] not in '6789':
            # Only allow if it's an STD landline (starts with 0 after country strip)
            # Raw 10-digit not starting with 6-9 is likely not a mobile
            return False

        # 12-digit: likely Aadhar unless starts with 91 (country code)
        if len(digits_only) == 12:
            if digits_only[:2] == '91' and digits_only[2] in '6789':
                return True   # +91 mobile
            return False      # probably Aadhar

        # Landline patterns (India): start with 0, length 10-11
        if digits_only.startswith('0') and 10 <= len(digits_only) <= 11:
            return True

        # 7-8 digit local landlines (without STD code)
        if 7 <= len(digits_only) <= 8:
            return True

        return True
    
    def detect_phone_numbers(self, text):
        """
        Detect phone numbers using regex patterns with validation.
        """
        found = []
        seen_digits = set()
        for pattern in self.patterns['phone']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                # Strip label prefixes like 'Ph: ' or 'Phone: '
                clean = re.sub(r'^(?:Ph\.?|Phone)[:\-\s]*', '', match, flags=re.IGNORECASE).strip()
                digits = re.sub(r'\D', '', clean)
                if digits and digits not in seen_digits and self.is_valid_phone_number(clean):
                    seen_digits.add(digits)
                    found.append(clean)
        
        return found
    
    def detect_emails(self, text):
        """
        Detect email addresses using regex.
        
        Pattern matches: username@domain.com
        
        Args:
            text (str): Input text
            
        Returns:
            list: Found email addresses
        """
        found = []
        for pattern in self.patterns['email']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            found.extend(matches)
        
        return list(set(found))
    
    def detect_locations(self, text):
        """
        Detect location mentions using keyword matching.
        
        Args:
            text (str): Input text (should be lowercase)
            
        Returns:
            list: Found location keywords
        """
        found = []
        text_lower = text.lower()
        
        for location in self.location_keywords:
            if location in text_lower:
                found.append(location.title())
        
        return list(set(found))
    
    def _is_valid_pan(self, pan_str):
        """
        Validate a PAN number string.
        Indian PAN format: AAAAA9999A
          - positions 0-4: uppercase letters
          - positions 5-8: digits only
          - position 9:   uppercase letter
          - position 3:   entity type (C/P/H/F/A/T/B/L/J/G)
        Returns True only if ALL constraints are satisfied.
        """
        s = pan_str.strip()
        if len(s) != 10:
            return False
        if not s[:5].isupper() or not s[:5].isalpha():
            return False
        if not s[5:9].isdigit():
            return False
        if not s[9].isupper() or not s[9].isalpha():
            return False
        # 4th character must be a valid entity code
        if s[3].upper() not in set('CPHFATBLJG'):
            return False
        return True

    def detect_sensitive_ids(self, text):
        """
        Detect sensitive Indian ID numbers (Aadhar, PAN), DOB, and Gender.
        """
        result = {
            'aadhar': [],
            'pan': [],
            'dob': [],
            'gender': []
        }
        
        # Detect Aadhar
        for pattern in self.patterns['aadhar']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                clean_match = re.sub(r'[^\d]', '', match)
                if len(clean_match) == 12:
                    if clean_match != '0' * 12 and clean_match != clean_match[0] * 12:
                        if clean_match[0] in '23456789':
                            result['aadhar'].append(match)
        
        def is_valid_pan(pan_str):
            return self._is_valid_pan(pan_str)

        # Detect PAN — do NOT use IGNORECASE (PAN is always uppercase)
        for pattern in self.patterns['pan']:
            matches = re.findall(pattern, text)   # no re.IGNORECASE
            for m in matches:
                m = m.strip()
                if is_valid_pan(m):
                    result['pan'].append(m)
        
        # Detect DOB (Date of Birth)
        for pattern in self.patterns.get('dob', []):
            matches = re.findall(pattern, text, re.IGNORECASE)
            result['dob'].extend(matches)
        
        # Detect Gender - normalize and deduplicate case-insensitively
        gender_seen = set()
        for pattern in self.patterns.get('gender', []):
            matches = re.findall(pattern, text, re.IGNORECASE)
            for m in matches:
                # re.findall returns tuples when there are groups; flatten
                val = m if isinstance(m, str) else (m[0] or m[1] if m else '')
                val = val.strip()
                key = val.upper()
                # Only accept clear gender words, not standalone M/F unless labelled
                if val and key in ('MALE', 'FEMALE', 'M', 'F') and key not in gender_seen:
                    gender_seen.add(key)
                    # Normalize to readable form
                    normalized = 'Male' if key in ('MALE', 'M') else 'Female'
                    result['gender'].append(normalized)
        
        # Deduplicate
        result['aadhar'] = list(set(result['aadhar']))
        result['pan'] = list(set(result['pan']))
        result['dob'] = list(set(result['dob']))
        # Gender is already deduplicated and normalized by the new logic
        
        return result
    
    def detect_names(self, text):
        """
        Detect person names from text, especially from ID cards.
        Matches labeled fields (Name: ...) and all-caps names (ABHI PAUL).
        Excludes organization/institution/document text.
        """
        # Words that indicate the match is an org/institution/document, not a person name
        ORG_WORDS = {
            # Institutions
            'COLLEGE', 'UNIVERSITY', 'INSTITUTE', 'SCHOOL', 'ENGINEERING',
            'MANAGEMENT', 'TECHNOLOGY', 'SCIENCES', 'SCIENCE',
            'AFFILIATED', 'APPROVED', 'AICTE', 'UGC', 'NAAC', 'NBA',
            'AUTONOMOUS', 'DEEMED', 'GOVERNMENT',
            'DEPARTMENT', 'FACULTY', 'DIVISION', 'SECTION', 'BRANCH',
            'CEP', 'DLAC', 'CSE', 'ECE', 'EEE', 'BTECH', 'MTECH',
            # Cities / States
            'KERALA', 'INDIA', 'THRISSUR', 'MUMBAI', 'DELHI', 'SURAT',
            'CALICUT', 'KOZHIKODE', 'KOCHI', 'ERNAKULAM',
            'PALAKKAD', 'MALAPPURAM', 'KANNUR', 'WAYANAD', 'IDUKKI',
            'BANGALORE', 'CHENNAI', 'HYDERABAD', 'PUNE', 'KOLKATA',
            # Institutional abbreviations
            'APJ', 'ABDUL', 'KALAM', 'KTU', 'SBTE', 'GSAAA', 'ISO',
            'ICCS', 'NIT', 'IIT', 'IIM', 'CUSAT', 'MGU',
            'ACCREDITED', 'CERTIFIED', 'ACCREDITATION',
            'PO', 'PIN', 'PH', 'INFO', 'WWW', 'HTTP', 'HTTPS',
            'INCHAKUNDU', 'MUPLIYAM',
            # ── Document / stationery titles ──────────────────────────────
            # These appear as ALL-CAPS headings on notebooks, records, reports
            'PRACTICAL', 'RECORD', 'RECORDS',
            'JOURNAL', 'NOTEBOOK', 'REPORT', 'REPORTS',
            'LAB', 'LABORATORY', 'MANUAL', 'HANDBOOK', 'GUIDE',
            'REGISTER', 'LOG', 'LOGBOOK', 'FILE', 'COPY', 'NOTES',
            'EXAM', 'EXAMINATION', 'TEST', 'ASSIGNMENT', 'PROJECT',
            'OBSERVATION', 'EXPERIMENT', 'EXPERIMENTS',
            'THEORY', 'WORKSHOP', 'SEMINAR', 'THESIS', 'DISSERTATION',
            'ANSWER', 'QUESTION', 'PAPER', 'SHEET', 'WORKBOOK',
            'CERTIFICATE', 'MARKSHEET', 'TRANSCRIPT', 'LEDGER',
            'ATTENDANCE', 'ADMISSION', 'APPLICATION', 'FORM',
            'INVOICE', 'RECEIPT', 'VOUCHER', 'BILL',
            # Common ALL-CAPS words on covers/headers that are not names
            'OF', 'AND', 'THE', 'FOR', 'TO', 'BY', 'IN', 'AT',
        }
        found = set()
        for pattern in self.patterns['names']:
            matches = re.findall(pattern, text)
            for m in matches:
                name = m.strip() if isinstance(m, str) else m
                if not name or name.isdigit() or len(name) < 4:
                    continue
                words = name.split()
                # Skip if ANY word is an org/document keyword
                if any(w.upper() in ORG_WORDS for w in words):
                    continue
                # Skip if more than 3 words (unlikely to be a person name)
                if len(words) > 3:
                    continue
                # For all-caps matches: skip if ALL words are short abbreviations (≤3 chars)
                # e.g. "APJ KTU" or "ISO SBTE" are not person names
                if all(len(w) <= 3 for w in words):
                    continue
                found.add(name)
        return list(found)[:3]   # cap at 3

    
    def detect_courses(self, text):
        """
        Detect student courses / year from ID cards.
        Normalizes OCR variants so 'B.TECH-CSE' and 'DTECH ses' collapse to one result.
        """
        found_raw = []
        for pattern in self.patterns.get('courses', []):
            matches = re.findall(pattern, text, re.IGNORECASE)
            for m in matches:
                m = m.strip()
                if m:
                    found_raw.append(m)

        # Normalize: uppercase, remove dots/spaces/hyphens for dedup key
        seen_keys = set()
        deduped = []
        for raw in found_raw:
            key = re.sub(r'[\s\.\-–]', '', raw).upper()
            if key not in seen_keys:
                seen_keys.add(key)
                deduped.append(raw)   # keep original casing
        return deduped[:3]            # cap at 3 results

    def detect_organizations(self, text):
        """
        Detect college/university/organization names from text.
        Filters out short fragments to reduce noise.
        """
        orgs = []
        for pattern in self.patterns['organizations']:
            matches = re.findall(pattern, text)
            orgs.extend(matches)
        # Deduplicate, require at least 10 chars, remove partial words
        clean = []
        seen = set()
        for o in orgs:
            o = o.strip()
            key = o.lower()
            if o and len(o) >= 10 and key not in seen:
                seen.add(key)
                clean.append(o)
        return clean[:5]   # cap at 5 to avoid noise

    def detect_mrz(self, text):
        """
        Detect Machine Readable Zone (MRZ) lines from passports.

        MRZ consists of two 44-character lines containing:
        - Document type, country, name
        - Passport number, nationality, DOB, expiry, personal number

        Returns:
            dict with mrz_detected (bool), lines (list), parsed fields (dict)
        """
        result = {'mrz_detected': False, 'lines': [], 'parsed': {}}

        lines = text.split('\n')
        mrz_lines = []

        for line in lines:
            clean = line.strip().replace(' ', '')
            # MRZ lines: 44 uppercase A-Z, 0-9, < characters
            if re.match(r'^[A-Z0-9<]{44}$', clean):
                mrz_lines.append(clean)

        # Also check for partial matches if no full lines found
        if not mrz_lines:
            # Assuming self.patterns['mrz'] is defined with regex for MRZ lines
            # Example: r'[A-Z0-9<]{44}'
            for pattern in self.patterns.get('mrz', []):
                matches = re.findall(pattern, text)
                if matches:
                    mrz_lines.extend(matches[:2])

        if mrz_lines:
            result['mrz_detected'] = True
            result['lines'] = mrz_lines

            # Try to parse first MRZ line (TD3 format - passport)
            if len(mrz_lines) >= 1 and len(mrz_lines[0]) == 44:
                line1 = mrz_lines[0]
                result['parsed']['doc_type']  = line1[0]         # P for passport
                result['parsed']['country']   = line1[2:5].replace('<', '')  # Issuing country
                # Name: everything after position 5, split by <<
                name_part = line1[5:].replace('<', ' ').strip()
                result['parsed']['name_raw']  = name_part

            if len(mrz_lines) >= 2 and len(mrz_lines[1]) == 44:
                line2 = mrz_lines[1]
                result['parsed']['passport_no'] = line2[0:9].replace('<', '')
                result['parsed']['nationality']  = line2[10:13].replace('<', '')
                dob = line2[13:19]  # YYMMDD
                if re.match(r'\d{6}', dob):
                    result['parsed']['dob_mrz'] = f"{dob[4:6]}/{dob[2:4]}/{dob[0:2]}"
                result['parsed']['sex']          = line2[20]
                expiry = line2[21:27]
                if re.match(r'\d{6}', expiry):
                    result['parsed']['expiry_mrz'] = f"{expiry[4:6]}/{expiry[2:4]}/20{expiry[0:2]}"

        return result

    def detect_bank_card(self, text):
        """
        Detect bank/credit/debit card information.

        Detects:
        - Card number (16-digit Visa/MC/Rupay/Maestro)
        - Expiry date (MM/YY)
        - CVV/CVC

        Returns:
            dict with card_detected (bool), numbers, expiry, cvv lists
        """
        result = {'card_detected': False, 'card_numbers': [], 'expiry': [], 'cvv': []}

        # Card numbers: 4x4 digit groups
        card_pattern = r'\b(\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4})\b'
        for match in re.finditer(card_pattern, text):
            raw = match.group(1)
            digits = re.sub(r'\D', '', raw)
            if len(digits) == 16:
                # Luhn check (basic card validation)
                if self._luhn_check(digits):
                    # Mask middle digits for safety
                    masked = f"{digits[:4]} **** **** {digits[12:]}"
                    result['card_numbers'].append(masked)

        # Expiry date
        expiry_pattern = r'\b(0[1-9]|1[0-2])[/\-](\d{2}|\d{4})\b'
        for match in re.finditer(expiry_pattern, text):
            result['expiry'].append(match.group(0))

        # CVV (look for labeled CVV only to avoid false positives)
        cvv_pattern = r'\b(?:CVV|CVC|CCV|Security\s+Code)\s*[:\-]?\s*(\d{3,4})\b'
        for match in re.finditer(cvv_pattern, text, re.IGNORECASE):
            result['cvv'].append(match.group(1))

        if result['card_numbers'] or result['expiry'] or result['cvv']:
            result['card_detected'] = True

        return result

    def _luhn_check(self, number_str):
        """Validate card number using Luhn algorithm."""
        try:
            digits = [int(d) for d in number_str]
            # Double every second digit from right
            for i in range(len(digits) - 2, -1, -2):
                digits[i] *= 2
                if digits[i] > 9:
                    digits[i] -= 9
            return sum(digits) % 10 == 0
        except Exception:
            return False

    def detect_driving_license(self, text):
        """
        Detect Indian Driving Licence numbers.

        Indian DL format: SS-RR-YYYY-NNNNNNN
          SS = State code (2 alpha), RR = RTO code (2 digit),
          YYYY = year, NNNNNNN = 7-digit serial
        Examples: KL10-2024-0123456, MH01-20200012345, DL0120230012345

        Returns:
            list of detected DL numbers
        """
        found = set()
        for pattern in self.patterns.get('driving_license', []):
            matches = re.findall(pattern, text, re.IGNORECASE)
            for m in matches:
                val = (m if isinstance(m, str) else m[0]).strip()
                if val and len(val) >= 10:
                    found.add(val.upper())
        return list(found)

    def detect_bank_account(self, text):
        """
        Detect Indian bank account numbers and IFSC codes.

        Account numbers: 9-18 digits (SBI, HDFC, ICICI formats differ)
        IFSC: 4-letter bank code + '0' + 6-char branch code

        Returns:
            dict with account_numbers (list) and ifsc_codes (list)
        """
        result = {'account_numbers': [], 'ifsc_codes': []}

        # Bank account numbers — require a label to avoid digit false-positives
        acct_seen = set()
        for pattern in self.patterns.get('bank_account', []):
            for m in re.finditer(pattern, text, re.IGNORECASE):
                # Group 1 has the number; strip whitespace
                val = m.group(1).replace(' ', '').strip()
                digits = re.sub(r'\D', '', val)
                if 9 <= len(digits) <= 18 and digits not in acct_seen:
                    acct_seen.add(digits)
                    # Mask middle digits for display (show first 4 and last 4)
                    masked = digits[:4] + '*' * (len(digits) - 8) + digits[-4:]
                    result['account_numbers'].append(masked)

        # IFSC codes
        ifsc_seen = set()
        for pattern in self.patterns.get('ifsc', []):
            for m in re.finditer(pattern, text, re.IGNORECASE):
                raw = m.group(0)
                # Extract just the IFSC code (11 chars)
                ifsc_match = re.search(r'[A-Z]{4}0[A-Z0-9]{6}', raw, re.IGNORECASE)
                if ifsc_match:
                    code = ifsc_match.group(0).upper()
                    if code not in ifsc_seen:
                        ifsc_seen.add(code)
                        result['ifsc_codes'].append(code)

        return result

    def detect_structured_address(self, text):
        """
        Extract a structured address with Street, City, State, PIN components.

        Returns:
            dict with address_found (bool), components (dict with street/city/state/pin),
            full_address (str)
        """
        result = {
            'address_found': False,
            'full_address': '',
            'components': {
                'street': '',
                'city': '',
                'state': '',
                'pin': ''
            }
        }

        # Indian PIN code
        pin_match = re.search(r'\b(\d{6})\b', text)
        if pin_match:
            result['components']['pin'] = pin_match.group(1)

        # Indian states list for matching
        indian_states = [
            'Andhra Pradesh', 'Arunachal Pradesh', 'Assam', 'Bihar', 'Chhattisgarh',
            'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh', 'Jharkhand', 'Karnataka',
            'Kerala', 'Madhya Pradesh', 'Maharashtra', 'Manipur', 'Meghalaya', 'Mizoram',
            'Nagaland', 'Odisha', 'Punjab', 'Rajasthan', 'Sikkim', 'Tamil Nadu',
            'Telangana', 'Tripura', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal',
            'Delhi', 'Jammu and Kashmir', 'Ladakh', 'Puducherry', 'Chandigarh'
        ]
        for state in indian_states:
            if re.search(r'\b' + re.escape(state) + r'\b', text, re.IGNORECASE):
                result['components']['state'] = state
                break

        # Street detection
        street_match = re.search(
            r'(\d+[A-Za-z]?[,\s]+[A-Za-z0-9\s,\.-]+?'
            r'(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Nagar|Colony|Sector|Phase|Block|Ward))',
            text, re.IGNORECASE
        )
        if street_match:
            result['components']['street'] = street_match.group(1).strip()

        # Address label detection (S/O, W/O, C/O, Address:)
        addr_match = re.search(
            r'(?:Address|Addr|S/O|W/O|C/O|House No\.?|H\.?No\.?)\s*[:\-]?\s*([A-Za-z0-9,\s\.-]{10,80})',
            text, re.IGNORECASE
        )
        if addr_match:
            full_addr = addr_match.group(1).strip()
            result['full_address'] = full_addr

            # Try to extract city from the address
            # Usually the last meaningful token before PIN
            tokens = [t.strip() for t in re.split(r'[,\n]', full_addr) if t.strip()]
            if tokens and not result['components']['city']:
                # City is usually second to last or last word group before pin
                city_candidate = tokens[-1] if not result['components']['pin'] else tokens[-1]
                if len(city_candidate) > 2 and not re.match(r'^\d+$', city_candidate):
                    result['components']['city'] = city_candidate

        # Build full address from components if not already set
        if not result['full_address']:
            parts = [v for v in result['components'].values() if v]
            if parts:
                result['full_address'] = ', '.join(parts)

        if result['full_address'] or result['components']['pin']:
            result['address_found'] = True

        return result
    
    def detect_toxic_content(self, text):
        """
        Stage 2: ML-based Toxic Content Detection
        
        Uses the trained Logistic Regression model to predict toxicity.
        
        How it works:
        1. Text is converted to TF-IDF features
        2. Model predicts probability of toxicity
        3. Threshold of 0.5 determines toxic/non-toxic
        
        Args:
            text (str): Input text
            
        Returns:
            dict: {
                'is_toxic': bool,
                'toxicity_score': float,
                'confidence': str
            }
        """
        if self.toxic_model is None or self.vectorizer is None:
            return {
                'is_toxic': False,
                'toxicity_score': 0.0,
                'confidence': 'Model not loaded'
            }
        
        try:
            # Transform text to TF-IDF features
            text_tfidf = self.vectorizer.transform([text])
            
            # Predict toxicity probability
            # predict_proba returns [prob_non_toxic, prob_toxic]
            toxicity_prob = self.toxic_model.predict_proba(text_tfidf)[0][1]
            
            # Determine if toxic (threshold = 0.5)
            is_toxic = toxicity_prob >= 0.5
            
            # Confidence level
            if toxicity_prob >= 0.8:
                confidence = 'High'
            elif toxicity_prob >= 0.5:
                confidence = 'Medium'
            elif toxicity_prob >= 0.3:
                confidence = 'Low'
            else:
                confidence = 'Very Low'
            
            return {
                'is_toxic': is_toxic,
                'toxicity_score': float(toxicity_prob),
                'confidence': confidence
            }
        
        except Exception as e:
            print(f"⚠️  Error in toxic detection: {e}")
            return {
                'is_toxic': False,
                'toxicity_score': 0.0,
                'confidence': 'Error'
            }
    
    def calculate_privacy_risk_score(self, pii_data):
        """
        Calculate privacy risk based on PII detected.
        
        Scoring logic:
        - Each phone/email adds 1 point
        - Each Aadhar/PAN adds 2 points (critical)
        - Each location adds 0.5 points
        - Driving License adds 2.5 points (critical gov ID)
        - Bank Account / IFSC adds 2.5 / 1 point
        """
        points = 0
        
        points += len(pii_data.get('phone_numbers', [])) * 1
        points += len(pii_data.get('emails', [])) * 1
        points += len(pii_data.get('aadhar', [])) * 2
        points += len(pii_data.get('pan', [])) * 2
        points += len(pii_data.get('locations', [])) * 0.5
        points += len(pii_data.get('driving_license', [])) * 2.5
        points += len(pii_data.get('bank_account_numbers', [])) * 2.5
        points += len(pii_data.get('ifsc_codes', [])) * 1
        points += len(pii_data.get('bank_card_numbers', [])) * 3   # highest risk
        
        if points >= 4:
            return 'HIGH'
        elif points >= 2:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def calculate_phishing_risk_score(self, pii_data, text):
        """
        Calculate phishing vulnerability risk.
        
        Risk factors:
        - Email + Phone together (easy to phish)
        - Repeated personal identifiers
        - Date patterns (potential DOB)
        
        Args:
            pii_data (dict): Detected PII
            text (str): Original text
            
        Returns:
            str: 'LOW', 'MEDIUM', or 'HIGH'
        """
        risk_factors = 0
        
        # Email + phone combination
        if pii_data['emails'] and pii_data['phone_numbers']:
            risk_factors += 2
        
        # Has sensitive IDs
        if pii_data['aadhar'] or pii_data['pan']:
            risk_factors += 1
        
        # Date patterns (potential DOB)
        date_patterns = re.findall(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', text)
        if date_patterns:
            risk_factors += 1
        
        if risk_factors >= 3:
            return 'HIGH'
        elif risk_factors >= 1:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def calculate_reputation_risk_score(self, toxic_result):
        """
        Calculate reputation risk based on toxic content.
        
        Args:
            toxic_result (dict): Toxic detection results
            
        Returns:
            str: 'LOW', 'MEDIUM', or 'HIGH'
        """
        if toxic_result['is_toxic']:
            if toxic_result['toxicity_score'] >= 0.8:
                return 'HIGH'
            elif toxic_result['toxicity_score'] >= 0.5:
                return 'MEDIUM'
            else:
                return 'LOW'
        else:
            return 'LOW'
    
    def analyze_text(self, text):
        """
        Complete text analysis pipeline.
        
        Pipeline:
        1. Clean and preprocess text
        2. Detect PII (phone, email, location, IDs)
        3. Detect toxic content (ML)
        4. Calculate risk scores
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            dict: Complete analysis results with all risk scores
        """
        print(f"\n{'='*70}")
        print("TEXT ANALYSIS - AI/ML MODULE")
        print(f"{'='*70}")
        print(f"Analyzing {len(text)} characters of text\n")
        
        if not text or not text.strip():
            print("⚠️  No text provided for analysis\n")
            return self._empty_report()
        
        # Stage 1: Clean text
        print("🧹 Stage 1: Cleaning and preprocessing text...")
        cleaned_text = self.clean_text(text)
        print("   ✅ Text cleaned\n")
        
        # Stage 2: PII Detection
        print("🔍 Stage 2: Detecting PII (Personally Identifiable Information)...")
        
        phone_numbers = self.detect_phone_numbers(text)
        emails = self.detect_emails(text)
        locations = self.detect_locations(cleaned_text)
        sensitive_ids = self.detect_sensitive_ids(text)
        names = self.detect_names(text)
        courses = self.detect_courses(text)
        organizations = self.detect_organizations(text)
        mrz = self.detect_mrz(text)
        bank_card = self.detect_bank_card(text)
        bank_account = self.detect_bank_account(text)
        driving_license = self.detect_driving_license(text)
        address = self.detect_structured_address(text)
        
        pii_data = {
            'phone_numbers': phone_numbers,
            'emails': emails,
            'locations': locations,
            'aadhar': sensitive_ids['aadhar'],
            'pan': sensitive_ids['pan'],
            'dob': sensitive_ids.get('dob', []),
            'gender': sensitive_ids.get('gender', []),
            'names': names,
            'courses': courses,
            'organizations': organizations,
            'mrz': mrz['lines'] if mrz['mrz_detected'] else [],
            'mrz_parsed': mrz['parsed'] if mrz['mrz_detected'] else {},
            'bank_card_numbers': bank_card['card_numbers'],
            'bank_card_expiry': bank_card['expiry'],
            'bank_card_cvv': bank_card['cvv'],
            'bank_account_numbers': bank_account['account_numbers'],
            'ifsc_codes': bank_account['ifsc_codes'],
            'driving_license': driving_license,
            'address': address['full_address'],
            'address_components': address['components'],
        }

        # Stage 2b: BERT NER — contextual entity recognition (augments regex)
        bert_ner_entities = []
        ner = self._get_bert_ner()
        if ner and ner.is_available():
            print("Stage 2b: BERT NER contextual PII detection...")
            bert_ner_entities = ner.predict(text)
            # Merge BERT findings into pii_data (avoid duplicates)
            for ent in bert_ner_entities:
                et   = ent['entity']
                etxt = ent['text'].strip()
                if not etxt:
                    continue
                if et == 'NAME'     and etxt not in pii_data['names']:
                    pii_data['names'].append(etxt)
                elif et == 'AADHAR' and etxt not in pii_data['aadhar']:
                    pii_data['aadhar'].append(etxt)
                elif et == 'PAN' and etxt not in pii_data['pan']:
                    # BERT NER can be noisy — only accept if it passes the strict PAN format
                    if self._is_valid_pan(etxt):
                        pii_data['pan'].append(etxt)
                elif et == 'PHONE'  and etxt not in pii_data['phone_numbers']:
                    pii_data['phone_numbers'].append(etxt)
                elif et == 'EMAIL'  and etxt not in pii_data['emails']:
                    pii_data['emails'].append(etxt)
                elif et == 'DOB'    and etxt not in pii_data['dob']:
                    pii_data['dob'].append(etxt)
                elif et == 'ADDRESS' and not pii_data['address']:
                    pii_data['address'] = etxt
                elif et == 'ORG'    and etxt not in pii_data['organizations']:
                    pii_data['organizations'].append(etxt)
            print(f"   BERT NER found {len(bert_ner_entities)} entities\n")

        total_pii = sum(len(v) for v in pii_data.values() if isinstance(v, list)) + \
                    (1 if pii_data['mrz_parsed'] else 0) + \
                    (1 if pii_data['address'] else 0) + \
                    (1 if pii_data['address_components']['pin'] else 0)
        print(f"   PII detected: {total_pii} items\n")

        # Stage 3: Toxic Content Detection (ML)
        print("Stage 3: Detecting toxic content (ML Model)...")
        toxic_result = self.detect_toxic_content(text)
        print(f"   Toxic: {toxic_result['is_toxic']} (Score: {toxic_result['toxicity_score']:.2%})\n")

        # Stage 4: Risk Scoring
        print("Stage 4: Calculating risk scores...")

        privacy_risk    = self.calculate_privacy_risk_score(pii_data)
        phishing_risk   = self.calculate_phishing_risk_score(pii_data, text)
        reputation_risk = self.calculate_reputation_risk_score(toxic_result)

        print(f"   Privacy Risk: {privacy_risk}")
        print(f"   Phishing Risk: {phishing_risk}")
        print(f"   Reputation Risk: {reputation_risk}\n")

        print(f"{'='*70}")
        print("TEXT ANALYSIS COMPLETE")
        print(f"{'='*70}\n")

        # Return complete results
        return {
            'pii_detected':          pii_data,
            'total_pii_count':       total_pii,
            'bert_ner_entities':     bert_ner_entities,
            'toxic_content':         toxic_result,
            'privacy_risk_score':    privacy_risk,
            'phishing_risk_score':   phishing_risk,
            'reputation_risk_score': reputation_risk,
            'risk_summary': {
                'privacy':    privacy_risk,
                'phishing':   phishing_risk,
                'reputation': reputation_risk,
            }
        }


    def _empty_report(self):
        """Return empty analysis report for no text."""
        return {
            'pii_detected': {
                'phone_numbers': [],
                'emails': [],
                'locations': [],
                'aadhar': [],
                'pan': [],
                'dob': [],
                'gender': [],
                'names': [],
                'courses': [],
                'organizations': [],
                'driving_license': [],
                'bank_account_numbers': [],
                'ifsc_codes': [],
                'bank_card_numbers': [],
                'bank_card_expiry': [],
                'bank_card_cvv': [],
                'mrz': [],
                'mrz_parsed': {},
                'address': '',
                'address_components': {'street': '', 'city': '', 'state': '', 'pin': ''},
            },
            'total_pii_count': 0,
            'toxic_content': {
                'is_toxic': False,
                'toxicity_score': 0.0,
                'confidence': 'N/A'
            },
            'privacy_risk_score': 'LOW',
            'phishing_risk_score': 'LOW',
            'reputation_risk_score': 'LOW',
            'risk_summary': {
                'privacy': 'LOW',
                'phishing': 'LOW',
                'reputation': 'LOW'
            }
        }


# Test the module when run directly
if __name__ == "__main__":
    analyzer = TextAnalyzer()
    
    # Test with sample text
    test_text = """
    Name: Rahul Sharma
    Phone: +91-9876543210
    Email: rahul.sharma@gmail.com
    College: IIT Mumbai, Maharashtra
    Aadhar: 1234-5678-9012
    PAN: ABCDE1234F
    
    Address: 123, MG Road, Apartment 4B, Mumbai
    
    Follow me @rahulsharma on all platforms!
    My birthday is 15/08/2000
    
    I hate this product! Worst experience ever!!!
    """
    
    result = analyzer.analyze_text(test_text)
    
    # Display results
    print("\n📋 ANALYSIS RESULTS:")
    print("=" * 70)
    
    print("\n🔍 PII DETECTED:")
    for category, items in result['pii_detected'].items():
        if items:
            print(f"  - {category}: {items}")
    
    print(f"\n🤖 TOXIC CONTENT:")
    print(f"  - Is Toxic: {result['toxic_content']['is_toxic']}")
    print(f"  - Toxicity Score: {result['toxic_content']['toxicity_score']:.2%}")
    print(f"  - Confidence: {result['toxic_content']['confidence']}")
    
    print(f"\n⚖️  RISK SCORES:")
    print(f"  - Privacy Risk: {result['privacy_risk_score']}")
    print(f"  - Phishing Risk: {result['phishing_risk_score']}")
    print(f"  - Reputation Risk: {result['reputation_risk_score']}")
    
    # Save to JSON
    with open('text_analysis_result.json', 'w') as f:
        json.dump(result, f, indent=2)
    print("\n💾 Results saved to: text_analysis_result.json")
