"""
RISK ENGINE
Digital Footprint Analyzer - AI/ML Component

This module combines image and text analysis results to produce a comprehensive
risk assessment with confidence-based scoring and actionable recommendations.

AI Techniques Used:
1. Weighted Scoring - Combining multiple risk factors
2. Confidence-based Aggregation
3. Rule-based Recommendation System
"""

import json
from datetime import datetime


class RiskEngine:
    """
    Risk engine that combines image and text analysis results.
    
    Produces:
    - Overall risk score (weighted combination)
    - Confidence level
    - Detailed risk breakdown
    - Actionable recommendations
    - Structured JSON output
    """
    
    def __init__(self):
        """Initialize risk engine with weights and thresholds."""
        
        # Weight configuration for different risk factors
        # These weights determine how much each factor contributes to overall risk
        self.weights = {
            'image_analysis': 0.4,  # 40% weight
            'text_privacy': 0.25,   # 25% weight
            'text_phishing': 0.15,  # 15% weight
            'text_reputation': 0.20 # 20% weight
        }
        
        # Risk level mapping (for converting categorical to numerical)
        self.risk_levels = {
            'LOW': 1,
            'MEDIUM': 2,
            'HIGH': 3
        }
    
    def convert_risk_to_numeric(self, risk_level):
        """
        Convert categorical risk level to numeric score.
        
        Args:
            risk_level (str): 'LOW', 'MEDIUM', or 'HIGH'
            
        Returns:
            int: 1, 2, or 3
        """
        return self.risk_levels.get(risk_level, 1)
    
    def calculate_overall_risk(self, image_result, text_result):
        """
        Calculate overall risk using weighted scoring.
        
        Formula:
        overall_risk = Σ(weight_i × risk_i) / Σ(weights)
        
        Where:
        - weight_i = importance weight for each factor
        - risk_i = numeric risk score (1=LOW, 2=MEDIUM, 3=HIGH)
        
        Args:
            image_result (dict): Results from image_module
            text_result (dict): Results from text_module
            
        Returns:
            dict: {
                'overall_risk_level': str,
                'overall_risk_score': float,
                'confidence': str
            }
        """
        # Convert risk levels to numeric scores
        image_risk = self.convert_risk_to_numeric(image_result.get('image_risk_score', 'LOW'))
        text_privacy = self.convert_risk_to_numeric(text_result.get('privacy_risk_score', 'LOW'))
        text_phishing = self.convert_risk_to_numeric(text_result.get('phishing_risk_score', 'LOW'))
        text_reputation = self.convert_risk_to_numeric(text_result.get('reputation_risk_score', 'LOW'))
        
        # Calculate weighted average
        weighted_sum = (
            self.weights['image_analysis'] * image_risk +
            self.weights['text_privacy'] * text_privacy +
            self.weights['text_phishing'] * text_phishing +
            self.weights['text_reputation'] * text_reputation
        )
        
        total_weight = sum(self.weights.values())
        overall_score = weighted_sum / total_weight
        
        # Convert back to categorical risk level
        if overall_score >= 2.5:
            overall_risk_level = 'HIGH'
            confidence = 'High'
        elif overall_score >= 1.5:
            overall_risk_level = 'MEDIUM'
            confidence = 'Medium'
        else:
            overall_risk_level = 'LOW'
            confidence = 'High' if overall_score < 1.3 else 'Medium'
        
        return {
            'overall_risk_level': overall_risk_level,
            'overall_risk_score': round(overall_score, 2),
            'confidence': confidence
        }
    
    def generate_recommendations(self, image_result, text_result, overall_result):
        """
        Generate actionable recommendations based on analysis results.
        
        Uses rule-based system:
        - IF condition THEN recommendation
        
        Args:
            image_result (dict): Image analysis results
            text_result (dict): Text analysis results
            overall_result (dict): Overall risk calculation
            
        Returns:
            list: List of recommendation strings
        """
        recommendations = []
        
        # Image-based recommendations
        if image_result.get('face_detected'):
            recommendations.append({
                'category': 'Privacy',
                'severity': 'High',
                'message': '👤 Face detected in image - Consider blurring faces before sharing publicly'
            })
        
        if image_result.get('id_card_detected'):
            recommendations.append({
                'category': 'Privacy',
                'severity': 'Critical',
                'message': '🪪 ID card detected - NEVER share ID cards publicly'
            })
        
        if image_result.get('gps_data_present'):
            recommendations.append({
                'category': 'Privacy',
                'severity': 'Critical',
                'message': '📍 GPS location data found - Remove EXIF data before sharing'
            })
        
        if image_result.get('metadata_found'):
            recommendations.append({
                'category': 'Privacy',
                'severity': 'Medium',
                'message': '📊 Image metadata detected - Strip metadata to prevent information leakage'
            })
        
        # Text-based PII recommendations
        pii_data = text_result.get('pii_detected', {})
        
        if pii_data.get('phone_numbers'):
            recommendations.append({
                'category': 'Privacy',
                'severity': 'High',
                'message': f"📞 {len(pii_data['phone_numbers'])} phone number(s) detected - Remove or redact phone numbers"
            })
        
        if pii_data.get('emails'):
            recommendations.append({
                'category': 'Privacy',
                'severity': 'High',
                'message': f"📧 {len(pii_data['emails'])} email address(es) detected - Avoid sharing email publicly"
            })
        
        if pii_data.get('aadhar'):
            recommendations.append({
                'category': 'Privacy',
                'severity': 'Critical',
                'message': '⚠️ Aadhar number detected - IMMEDIATELY remove Aadhar details'
            })
        
        if pii_data.get('pan'):
            recommendations.append({
                'category': 'Privacy',
                'severity': 'Critical',
                'message': '⚠️ PAN card number detected - IMMEDIATELY remove PAN details'
            })
        
        if pii_data.get('locations'):
            recommendations.append({
                'category': 'Privacy',
                'severity': 'Medium',
                'message': f"📍 {len(pii_data['locations'])} location(s) mentioned - Limit sharing specific locations"
            })
        
        # Phishing risk recommendations
        if text_result.get('phishing_risk_score') in ['MEDIUM', 'HIGH']:
            recommendations.append({
                'category': 'Phishing',
                'severity': 'High',
                'message': '🎣 High phishing vulnerability - Exposed info may attract phishing attacks'
            })
            recommendations.append({
                'category': 'Phishing',
                'severity': 'Medium',
                'message': '🔐 Enable two-factor authentication on all accounts'
            })
        
        # Reputation risk recommendations
        toxic_data = text_result.get('toxic_content', {})
        if toxic_data.get('is_toxic'):
            recommendations.append({
                'category': 'Reputation',
                'severity': 'High',
                'message': f"💬 Toxic content detected ({toxic_data.get('toxicity_score', 0):.0%} confidence) - Review language before posting"
            })
            recommendations.append({
                'category': 'Reputation',
                'severity': 'Medium',
                'message': '🎯 Avoid aggressive or offensive language in public posts'
            })
        
        # General recommendations based on overall risk
        if overall_result['overall_risk_level'] == 'HIGH':
            recommendations.append({
                'category': 'General',
                'severity': 'Critical',
                'message': '⚡ OVERALL HIGH RISK - Consider not sharing this content publicly'
            })
        elif overall_result['overall_risk_level'] == 'MEDIUM':
            recommendations.append({
                'category': 'General',
                'severity': 'Medium',
                'message': '⚡ Moderate risk detected - Review and redact sensitive information'
            })
        else:
            recommendations.append({
                'category': 'General',
                'severity': 'Low',
                'message': '✅ Low risk - Continue being mindful of what you share'
            })
        
        return recommendations
    
    def generate_risk_report(self, image_result, text_result):
        """
        Generate comprehensive risk assessment report.
        
        Combines all analysis results into a structured report with:
        - Overall risk score
        - Detailed breakdown
        - Recommendations
        - Metadata (timestamp, version)
        
        Args:
            image_result (dict): Results from image analysis
            text_result (dict): Results from text analysis
            
        Returns:
            dict: Complete risk assessment report
        """
        print(f"\n{'='*70}")
        print("RISK ENGINE - COMPREHENSIVE ASSESSMENT")
        print(f"{'='*70}\n")
        
        # Calculate overall risk
        print("⚖️  Calculating overall risk score...")
        overall_result = self.calculate_overall_risk(image_result, text_result)
        print(f"   ✅ Overall Risk: {overall_result['overall_risk_level']} "
              f"(Score: {overall_result['overall_risk_score']}/3.0)\n")
        
        # Generate recommendations
        print("💡 Generating recommendations...")
        recommendations = self.generate_recommendations(image_result, text_result, overall_result)
        print(f"   ✅ {len(recommendations)} recommendations generated\n")
        
        # Create comprehensive report
        report = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'version': '1.0',
                'analyzer': 'Digital Footprint Analyzer - AI/ML Module'
            },
            'overall_assessment': {
                'risk_level': overall_result['overall_risk_level'],
                'risk_score': overall_result['overall_risk_score'],
                'confidence': overall_result['confidence'],
                'max_score': 3.0
            },
            'detailed_scores': {
                'image_analysis': {
                    'risk_level': image_result.get('image_risk_score', 'LOW'),
                    'weight': self.weights['image_analysis'],
                    'findings': {
                        'face_detected': image_result.get('face_detected', False),
                        'face_count': image_result.get('face_count', 0),
                        'text_found': image_result.get('text_found', False),
                        'id_card_detected': image_result.get('id_card_detected', False),
                        'metadata_found': image_result.get('metadata_found', False),
                        'gps_data_present': image_result.get('gps_data_present', False)
                    }
                },
                'text_analysis': {
                    'privacy_risk': {
                        'risk_level': text_result.get('privacy_risk_score', 'LOW'),
                        'weight': self.weights['text_privacy'],
                        'pii_count': text_result.get('total_pii_count', 0),
                        'pii_details': text_result.get('pii_detected', {})
                    },
                    'phishing_risk': {
                        'risk_level': text_result.get('phishing_risk_score', 'LOW'),
                        'weight': self.weights['text_phishing']
                    },
                    'reputation_risk': {
                        'risk_level': text_result.get('reputation_risk_score', 'LOW'),
                        'weight': self.weights['text_reputation'],
                        'toxic_content': text_result.get('toxic_content', {})
                    }
                }
            },
            'recommendations': recommendations,
            'summary': self._generate_summary(overall_result, image_result, text_result)
        }
        
        print(f"{'='*70}")
        print("✅ RISK ASSESSMENT COMPLETE")
        print(f"{'='*70}\n")
        
        return report
    
    def _generate_summary(self, overall_result, image_result, text_result):
        """
        Generate a human-readable summary of the analysis.
        
        Args:
            overall_result, image_result, text_result (dict): Analysis results
            
        Returns:
            str: Summary text
        """
        risk_level = overall_result['overall_risk_level']
        
        summary_parts = []
        
        # Overall statement
        if risk_level == 'HIGH':
            summary_parts.append("⚠️ HIGH RISK DETECTED - This content poses significant privacy, phishing, or reputation risks.")
        elif risk_level == 'MEDIUM':
            summary_parts.append("⚡ MODERATE RISK - Some privacy or security concerns identified.")
        else:
            summary_parts.append("✅ LOW RISK - This content appears relatively safe to share.")
        
        # Image findings
        if image_result.get('face_detected'):
            summary_parts.append(f"Image contains {image_result.get('face_count', 0)} face(s).")
        
        if image_result.get('id_card_detected'):
            summary_parts.append("ID card-like object detected in image.")
        
        # Text findings
        pii_count = text_result.get('total_pii_count', 0)
        if pii_count > 0:
            summary_parts.append(f"Text contains {pii_count} pieces of personally identifiable information (PII).")
        
        toxic_data = text_result.get('toxic_content', {})
        if toxic_data.get('is_toxic'):
            summary_parts.append(f"Toxic content detected with {toxic_data.get('toxicity_score', 0):.0%} confidence.")
        
        return " ".join(summary_parts)
    
    def save_report(self, report, filename='risk_assessment_report.json'):
        """
        Save risk report to JSON file.
        
        Args:
            report (dict): Risk assessment report
            filename (str): Output filename
        """
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"💾 Risk assessment report saved to: {filename}")
    
    def print_report(self, report):
        """
        Print formatted risk report to console.
        
        Args:
            report (dict): Risk assessment report
        """
        print("\n" + "="*70)
        print("📋 DIGITAL FOOTPRINT RISK ASSESSMENT REPORT")
        print("="*70)
        
        # Overall assessment
        overall = report['overall_assessment']
        print(f"\n⚡ OVERALL RISK: {overall['risk_level']}")
        print(f"   Score: {overall['risk_score']}/3.0")
        print(f"   Confidence: {overall['confidence']}")
        
        # Detailed scores
        print(f"\n📊 DETAILED RISK BREAKDOWN:")
        print(f"   Image Analysis: {report['detailed_scores']['image_analysis']['risk_level']}")
        print(f"   Privacy Risk: {report['detailed_scores']['text_analysis']['privacy_risk']['risk_level']}")
        print(f"   Phishing Risk: {report['detailed_scores']['text_analysis']['phishing_risk']['risk_level']}")
        print(f"   Reputation Risk: {report['detailed_scores']['text_analysis']['reputation_risk']['risk_level']}")
        
        # Summary
        print(f"\n📝 SUMMARY:")
        print(f"   {report['summary']}")
        
        # Recommendations
        print(f"\n💡 RECOMMENDATIONS ({len(report['recommendations'])}):")
        for i, rec in enumerate(report['recommendations'], 1):
            severity_icon = {
                'Critical': '🔴',
                'High': '🟠',
                'Medium': '🟡',
                'Low': '🟢'
            }.get(rec['severity'], '⚪')
            print(f"   {severity_icon} [{rec['category']}] {rec['message']}")
        
        print("\n" + "="*70)


# Test the module when run directly
if __name__ == "__main__":
    # Sample test data
    sample_image_result = {
        'face_detected': True,
        'face_count': 2,
        'extracted_text': 'Sample text from image',
        'text_found': True,
        'id_card_detected': False,
        'metadata_found': True,
        'gps_data_present': False,
        'image_risk_score': 'MEDIUM'
    }
    
    sample_text_result = {
        'pii_detected': {
            'phone_numbers': ['+91-9876543210'],
            'emails': ['test@example.com'],
            'locations': ['Mumbai'],
            'aadhar': [],
            'pan': []
        },
        'total_pii_count': 3,
        'toxic_content': {
            'is_toxic': False,
            'toxicity_score': 0.15,
            'confidence': 'Low'
        },
        'privacy_risk_score': 'MEDIUM',
        'phishing_risk_score': 'MEDIUM',
        'reputation_risk_score': 'LOW'
    }
    
    # Create risk engine and generate report
    engine = RiskEngine()
    report = engine.generate_risk_report(sample_image_result, sample_text_result)
    
    # Print report
    engine.print_report(report)
    
    # Save report
    engine.save_report(report, 'sample_risk_report.json')
