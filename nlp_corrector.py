import re
from spellchecker import SpellChecker

class NLPCorrector:
    """
    Stage 6: NLP-based text correction
    Cleans and corrects OCR output
    """
    
    def __init__(self):
        self.spell = SpellChecker()
        
    def correct_text(self, raw_text):
        """
        Apply NLP corrections to OCR output
        """
        print("  6️⃣ Applying NLP Corrections...")
        
        if not raw_text or not raw_text.strip():
            return raw_text
        
        # Step 1: Remove common OCR artifacts
        cleaned = self.remove_artifacts(raw_text)
        
        # Step 2: Fix spacing issues
        cleaned = self.fix_spacing(cleaned)
        
        # Step 3: Spell correction (careful with this as it might change PII)
        # We'll only correct obvious OCR errors
        cleaned = self.correct_obvious_errors(cleaned)
        
        # Step 4: Normalize whitespace
        cleaned = self.normalize_whitespace(cleaned)
        
        print("  ✅ Text correction complete")
        
        return cleaned
    
    def remove_artifacts(self, text):
        """Remove common OCR artifacts"""
        
        # Remove multiple consecutive special characters (OCR noise)
        text = re.sub(r'[^\w\s]{3,}', ' ', text)
        
        # Remove isolated single characters (except common ones)
        words = text.split()
        cleaned_words = []
        for word in words:
            # Keep single letters that make sense (I, A) and numbers
            if len(word) == 1 and word not in 'IAa123456789':
                continue
            cleaned_words.append(word)
        
        text = ' '.join(cleaned_words)
        
        # Remove weird character combinations
        text = re.sub(r'[|\\/_]{2,}', ' ', text)
        
        return text
    
    def fix_spacing(self, text):
        """Fix common spacing issues"""
        
        # Fix missing space after punctuation
        text = re.sub(r'([.!?,;:])([A-Za-z])', r'\1 \2', text)
        
        # Fix multiple spaces
        text = re.sub(r' {2,}', ' ', text)
        
        # Fix space before punctuation
        text = re.sub(r' ([.!?,;:])', r'\1', text)
        
        return text
    
    def correct_obvious_errors(self, text):
        """
        Correct only obvious OCR errors
        Be careful not to "fix" actual PII
        """
        
        # Common OCR misreads
        replacements = {
            r'\b0(?=[A-Za-z])': 'O',  # 0 -> O at start of words
            r'(?<=[A-Za-z])0\b': 'O',  # 0 -> O at end of words
            r'\bl(?=[0-9])': '1',      # l -> 1 before numbers
            r'(?<=[0-9])l\b': '1',     # l -> 1 after numbers
            r'\bS(?=[0-9])': '5',      # S -> 5 before numbers
        }
        
        for pattern, replacement in replacements.items():
            text = re.sub(pattern, replacement, text)
        
        return text
    
    def normalize_whitespace(self, text):
        """Normalize all whitespace"""
        
        # Normalize newlines (max 2 consecutive)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Trim lines
        lines = [line.strip() for line in text.split('\n')]
        
        # Remove empty lines at start/end
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()
        
        return '\n'.join(lines)
    
    def extract_keywords(self, text):
        """
        Extract potential keywords/entities
        Useful for risk analysis
        """
        
        # Extract potential entities
        words = text.split()
        
        # Capitalized words (potential names, locations)
        capitalized = [w for w in words if w and w[0].isupper() and len(w) > 1]
        
        # All-caps words (potential important terms)
        all_caps = [w for w in words if w.isupper() and len(w) > 1]
        
        return {
            'capitalized_words': capitalized,
            'all_caps_words': all_caps,
            'word_count': len(words)
        }


if __name__ == "__main__":
    # Test the corrector
    corrector = NLPCorrector()
    
    # Sample OCR output with errors
    test_text = """
    Nam3:  J0hn  D0e
    Phon3: +91-9876543210
    Email:john.doe@example.com
    
    
    ID  Card   Number:   ABCD1234567
    
    Location:Mumbai,   Maharashtra
    """
    
    print("Original Text:")
    print("=" * 50)
    print(test_text)
    print("=" * 50)
    
    corrected = corrector.correct_text(test_text)
    
    print("\nCorrected Text:")
    print("=" * 50)
    print(corrected)
    print("=" * 50)
    
    keywords = corrector.extract_keywords(corrected)
    print("\nExtracted Keywords:")
    print(keywords)
