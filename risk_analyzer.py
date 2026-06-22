import re
from collections import defaultdict

class RiskAnalyzer:
    """
    Stage 7: Multi-dimensional Risk Analysis
    Analyzes text for Privacy, Phishing, and Reputation risks
    """
    
    def __init__(self):
        # PII Patterns
        self.patterns = {
            'phone': [
                r'\+?\d{1,3}[-.\s]?\(?\d{1,4}\)?[-.\s]?\d{1,4}[-.\s]?\d{1,9}',  # International
                r'\b\d{10}\b',  # 10-digit
                r'\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b',  # XXX-XXX-XXXX
            ],
            'email': [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            ],
            'aadhar': [
                r'\b\d{4}[-.\s]?\d{4}[-.\s]?\d{4}\b',  # Aadhar format
            ],
            'pan': [
                r'\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b',  # PAN Card
            ],
            'address_keywords': [
                r'\b\d+[,.\s]+[A-Za-z\s]+(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Building|Apartment|Flat)\b',
            ],
        }
        
        # Location indicators
        self.location_keywords = [
            'mumbai', 'delhi', 'bangalore', 'kolkata', 'chennai', 'hyderabad',
            'pune', 'ahmedabad', 'jaipur', 'surat', 'india', 'maharashtra',
            'karnataka', 'tamil nadu', 'college', 'university', 'school'
        ]
        
        # Reputation risk keywords
        self.toxic_keywords = [
            'hate', 'kill', 'die', 'stupid', 'idiot', 'fool', 'dumb',
            'loser', 'useless', 'worst', 'pathetic', 'disgusting'
        ]
        
    def analyze(self, text):
        """
        Complete risk analysis
        Returns: risk_report with scores and recommendations
        """
        print("  7️⃣ Analyzing Risks...")
        
        if not text or not text.strip():
            return self._empty_report()
        
        # Analyze each dimension
        privacy_analysis = self.analyze_privacy_risk(text)
        phishing_analysis = self.analyze_phishing_risk(text)
        reputation_analysis = self.analyze_reputation_risk(text)
        
        # Calculate overall score
        risk_scores = {
            'privacy': privacy_analysis['score'],
            'phishing': phishing_analysis['score'],
            'reputation': reputation_analysis['score']
        }
        
        # Generate recommendations
        recommendations = self.generate_recommendations(
            privacy_analysis, 
            phishing_analysis, 
            reputation_analysis
        )
        
        report = {
            'privacy': privacy_analysis,
            'phishing': phishing_analysis,
            'reputation': reputation_analysis,
            'scores': risk_scores,
            'recommendations': recommendations,
            'overall_risk': self._calculate_overall_risk(risk_scores)
        }
        
        print("  ✅ Risk analysis complete\n")
        
        return report
    
    def analyze_privacy_risk(self, text):
        """Detect PII and privacy risks"""
        
        findings = defaultdict(list)
        
        # Detect phone numbers
        for pattern in self.patterns['phone']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            findings['phone_numbers'].extend(matches)
        
        # Detect emails
        for pattern in self.patterns['email']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            findings['emails'].extend(matches)
        
        # Detect Aadhar
        for pattern in self.patterns['aadhar']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            findings['aadhar_numbers'].extend(matches)
        
        # Detect PAN
        for pattern in self.patterns['pan']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            findings['pan_cards'].extend(matches)
        
        # Detect addresses
        for pattern in self.patterns['address_keywords']:
            matches = re.findall(pattern, text, re.IGNORECASE)
            findings['addresses'].extend(matches)
        
        # Detect locations
        text_lower = text.lower()
        for location in self.location_keywords:
            if location in text_lower:
                findings['locations'].append(location.title())
        
        # Deduplicate
        for key in findings:
            findings[key] = list(set(findings[key]))
        
        # Calculate score
        total_pii = sum(len(v) for v in findings.values())
        
        if total_pii >= 5:
            score = 'HIGH'
        elif total_pii >= 2:
            score = 'MEDIUM'
        else:
            score = 'LOW'
        
        return {
            'score': score,
            'findings': dict(findings),
            'total_pii_count': total_pii
        }
    
    def analyze_phishing_risk(self, text):
        """Detect phishing vulnerability patterns"""
        
        risk_factors = []
        
        # Check for username patterns
        potential_usernames = re.findall(r'@(\w+)', text)
        if potential_usernames:
            risk_factors.append(f"Username patterns detected: {', '.join(potential_usernames[:3])}")
        
        # Check for repeated personal info
        words = text.lower().split()
        word_freq = defaultdict(int)
        for word in words:
            if len(word) > 3:
                word_freq[word] += 1
        
        repeated_words = [w for w, c in word_freq.items() if c >= 3]
        if repeated_words:
            risk_factors.append(f"Repeated identifiers that could be used in phishing")
        
        # Check for DOB patterns
        dob_patterns = re.findall(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', text)
        if dob_patterns:
            risk_factors.append("Date patterns (potential DOB) detected")
        
        # Check if email + phone present (high risk combo)
        has_email = bool(re.search(self.patterns['email'][0], text))
        has_phone = bool(re.search(self.patterns['phone'][0], text))
        if has_email and has_phone:
            risk_factors.append("Email and phone number exposed together")
        
        # Calculate score
        if len(risk_factors) >= 3:
            score = 'HIGH'
        elif len(risk_factors) >= 1:
            score = 'MEDIUM'
        else:
            score = 'LOW'
        
        return {
            'score': score,
            'risk_factors': risk_factors,
            'risk_count': len(risk_factors)
        }
    
    def analyze_reputation_risk(self, text):
        """Detect reputation-damaging content"""
        
        issues = []
        text_lower = text.lower()
        
        # Check for toxic language
        toxic_found = []
        for keyword in self.toxic_keywords:
            if keyword in text_lower:
                toxic_found.append(keyword)
        
        if toxic_found:
            issues.append(f"Potentially toxic language detected")
        
        # Check for excessive caps (aggressive tone)
        words = text.split()
        caps_words = [w for w in words if w.isupper() and len(w) > 2]
        if len(caps_words) > 5:
            issues.append("Excessive capitalization (may appear aggressive)")
        
        # Check for excessive punctuation (!!!, ???)
        if re.search(r'[!?]{3,}', text):
            issues.append("Excessive punctuation detected")
        
        # Calculate score
        if len(issues) >= 2 or len(toxic_found) >= 3:
            score = 'HIGH'
        elif len(issues) >= 1 or len(toxic_found) >= 1:
            score = 'MEDIUM'
        else:
            score = 'LOW'
        
        return {
            'score': score,
            'issues': issues,
            'toxic_keywords_found': toxic_found,
            'issue_count': len(issues)
        }
    
    def generate_recommendations(self, privacy, phishing, reputation):
        """Generate actionable recommendations"""
        
        recommendations = []
        
        # Privacy recommendations
        if privacy['score'] in ['HIGH', 'MEDIUM']:
            if privacy['findings'].get('phone_numbers'):
                recommendations.append("🔒 Remove phone numbers from public posts")
            if privacy['findings'].get('emails'):
                recommendations.append("📧 Avoid posting email addresses publicly")
            if privacy['findings'].get('aadhar_numbers'):
                recommendations.append("⚠️ CRITICAL: Remove Aadhar numbers immediately")
            if privacy['findings'].get('pan_cards'):
                recommendations.append("⚠️ CRITICAL: Remove PAN card details immediately")
            if privacy['findings'].get('addresses'):
                recommendations.append("🏠 Remove detailed address information")
            if privacy['findings'].get('locations'):
                recommendations.append("📍 Limit location sharing (college/city names)")
        
        # Phishing recommendations
        if phishing['score'] in ['HIGH', 'MEDIUM']:
            recommendations.append("🎣 Your exposed info may attract phishing attempts")
            recommendations.append("🔐 Use unique usernames for different platforms")
            recommendations.append("⚡ Enable two-factor authentication on all accounts")
        
        # Reputation recommendations
        if reputation['score'] in ['HIGH', 'MEDIUM']:
            if reputation['toxic_keywords_found']:
                recommendations.append("💬 Avoid toxic/aggressive language in public posts")
            if reputation['issues']:
                recommendations.append("🎯 Review tone and content before posting")
        
        # General recommendations
        if not recommendations:
            recommendations.append("✅ Good! No major risks detected")
            recommendations.append("💡 Continue being mindful of what you share online")
        
        return recommendations
    
    def _calculate_overall_risk(self, scores):
        """Calculate overall risk level"""
        
        high_count = sum(1 for s in scores.values() if s == 'HIGH')
        medium_count = sum(1 for s in scores.values() if s == 'MEDIUM')
        
        if high_count >= 2:
            return 'HIGH'
        elif high_count >= 1 or medium_count >= 2:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _empty_report(self):
        """Return empty report for no text"""
        return {
            'privacy': {'score': 'LOW', 'findings': {}, 'total_pii_count': 0},
            'phishing': {'score': 'LOW', 'risk_factors': [], 'risk_count': 0},
            'reputation': {'score': 'LOW', 'issues': [], 'toxic_keywords_found': [], 'issue_count': 0},
            'scores': {'privacy': 'LOW', 'phishing': 'LOW', 'reputation': 'LOW'},
            'recommendations': ['No text to analyze'],
            'overall_risk': 'LOW'
        }


if __name__ == "__main__":
    # Test the analyzer
    analyzer = RiskAnalyzer()
    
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
    
    report = analyzer.analyze(test_text)
    
    print("\n" + "=" * 60)
    print("RISK ANALYSIS REPORT")
    print("=" * 60)
    
    print(f"\n🔐 Privacy Risk: {report['privacy']['score']}")
    print(f"   PII Found: {report['privacy']['total_pii_count']} items")
    for key, values in report['privacy']['findings'].items():
        if values:
            print(f"   - {key}: {values}")
    
    print(f"\n🎣 Phishing Risk: {report['phishing']['score']}")
    print(f"   Risk Factors: {report['phishing']['risk_count']}")
    for factor in report['phishing']['risk_factors']:
        print(f"   - {factor}")
    
    print(f"\n💬 Reputation Risk: {report['reputation']['score']}")
    print(f"   Issues: {report['reputation']['issue_count']}")
    for issue in report['reputation']['issues']:
        print(f"   - {issue}")
    
    print(f"\n⚡ Overall Risk: {report['overall_risk']}")
    
    print("\n📋 RECOMMENDATIONS:")
    for i, rec in enumerate(report['recommendations'], 1):
        print(f"{i}. {rec}")
