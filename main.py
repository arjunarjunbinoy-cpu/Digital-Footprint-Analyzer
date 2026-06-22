"""
MAIN CLI INTERFACE
Digital Footprint Analyzer - AI/ML Module

This is the main driver that integrates all modules:
- image_module.py (Image Analysis)
- text_module.py (Text Analysis)
- risk_engine.py (Risk Assessment)

Usage:
    python main.py --image path/to/image.jpg
    python main.py --image path/to/image.jpg --text "Additional text to analyze"
    python main.py --text "Text only analysis"
"""

import argparse
import os
import sys
import json
from datetime import datetime

# Import our custom modules
try:
    from image_module import ImageAnalyzer
    from text_module import TextAnalyzer
    from risk_engine import RiskEngine
except ImportError as e:
    print(f"❌ Error importing modules: {e}")
    print("   Make sure all required modules are in the same directory:")
    print("   - image_module.py")
    print("   - text_module.py")
    print("   - risk_engine.py")
    sys.exit(1)


class DigitalFootprintAnalyzer:
    """
    Main orchestrator for the Digital Footprint Analyzer.
    
    Coordinates:
    1. Image analysis (if image provided)
    2. Text analysis (from image OCR + additional text)
    3. Risk assessment (combining all results)
    4. Report generation
    """
    
    def __init__(self):
        """Initialize all analyzer components."""
        print("\n" + "="*70)
        print("🔍 DIGITAL FOOTPRINT ANALYZER - AI/ML MODULE")
        print("="*70)
        print("Initializing components...\n")
        
        # Initialize analyzers
        self.image_analyzer = ImageAnalyzer()
        print("✅ Image analyzer initialized")
        
        self.text_analyzer = TextAnalyzer()
        print("✅ Text analyzer initialized")
        
        self.risk_engine = RiskEngine()
        print("✅ Risk engine initialized")
        
        print("\n" + "="*70 + "\n")
    
    def analyze(self, image_path=None, additional_text=None):
        """
        Perform complete digital footprint analysis.
        
        Args:
            image_path (str, optional): Path to image file
            additional_text (str, optional): Additional text to analyze
            
        Returns:
            dict: Complete analysis report
        """
        print(f"🚀 STARTING ANALYSIS")
        print(f"   Image: {image_path if image_path else 'None'}")
        print(f"   Additional text: {'Yes' if additional_text else 'No'}")
        print()
        
        # Step 1: Image Analysis
        image_result = None
        extracted_text = ""
        
        if image_path:
            if not os.path.exists(image_path):
                print(f"❌ Error: Image file not found: {image_path}")
                sys.exit(1)
            
            print("=" * 70)
            print("STEP 1: IMAGE ANALYSIS")
            print("=" * 70)
            
            try:
                image_result = self.image_analyzer.analyze_image(image_path)
                extracted_text = image_result.get('extracted_text', '')
            except Exception as e:
                print(f"❌ Error during image analysis: {e}")
                # Create empty result
                image_result = {
                    'face_detected': False,
                    'face_count': 0,
                    'extracted_text': '',
                    'text_found': False,
                    'id_card_detected': False,
                    'metadata_found': False,
                    'gps_data_present': False,
                    'image_risk_score': 'LOW'
                }
        else:
            # No image provided - create empty result
            print("ℹ️  No image provided, skipping image analysis\n")
            image_result = {
                'face_detected': False,
                'face_count': 0,
                'extracted_text': '',
                'text_found': False,
                'id_card_detected': False,
                'metadata_found': False,
                'gps_data_present': False,
                'image_risk_score': 'LOW'
            }
        
        # Step 2: Text Analysis
        # Combine extracted text from image + additional text
        combined_text = ""
        if extracted_text:
            combined_text += extracted_text
        if additional_text:
            if combined_text:
                combined_text += "\n\n"
            combined_text += additional_text
        
        print("=" * 70)
        print("STEP 2: TEXT ANALYSIS")
        print("=" * 70)
        
        if combined_text.strip():
            try:
                text_result = self.text_analyzer.analyze_text(combined_text)
            except Exception as e:
                print(f"❌ Error during text analysis: {e}")
                text_result = self.text_analyzer._empty_report()
        else:
            print("ℹ️  No text to analyze\n")
            text_result = self.text_analyzer._empty_report()
        
        # Step 3: Risk Assessment
        print("=" * 70)
        print("STEP 3: RISK ASSESSMENT")
        print("=" * 70)
        
        try:
            report = self.risk_engine.generate_risk_report(image_result, text_result)
        except Exception as e:
            print(f"❌ Error during risk assessment: {e}")
            sys.exit(1)
        
        return report
    
    def save_results(self, report, output_file):
        """
        Save analysis results to JSON file.
        
        Args:
            report (dict): Analysis report
            output_file (str): Output filename
        """
        try:
            with open(output_file, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"\n💾 Full analysis results saved to: {output_file}")
        except Exception as e:
            print(f"\n⚠️  Could not save results: {e}")


def main():
    """
    Main entry point for CLI.
    
    Parses command-line arguments and runs analysis.
    """
    # Setup argument parser
    parser = argparse.ArgumentParser(
        description='Digital Footprint Analyzer - AI/ML Module',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  Analyze an image:
    python main.py --image photo.jpg

  Analyze image with additional text:
    python main.py --image photo.jpg --text "Additional context"

  Analyze text only:
    python main.py --text "Text to analyze"

  Save results to custom file:
    python main.py --image photo.jpg --output my_report.json
        '''
    )
    
    parser.add_argument(
        '--image',
        type=str,
        help='Path to image file to analyze'
    )
    
    parser.add_argument(
        '--text',
        type=str,
        help='Additional text to analyze (optional)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='analysis_report.json',
        help='Output filename for results (default: analysis_report.json)'
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Validate inputs
    if not args.image and not args.text:
        parser.print_help()
        print("\n❌ Error: You must provide at least one of --image or --text")
        sys.exit(1)
    
    # Run analysis
    try:
        analyzer = DigitalFootprintAnalyzer()
        report = analyzer.analyze(
            image_path=args.image,
            additional_text=args.text
        )
        
        # Print report to console
        analyzer.risk_engine.print_report(report)
        
        # Save to file
        analyzer.save_results(report, args.output)
        
        print("\n" + "="*70)
        print("✅ ANALYSIS COMPLETE!")
        print("="*70)
        
        print(f"\n📊 Summary:")
        print(f"   Overall Risk: {report['overall_assessment']['risk_level']}")
        print(f"   Recommendations: {len(report['recommendations'])}")
        print(f"   Report saved: {args.output}")
        print()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Analysis interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
