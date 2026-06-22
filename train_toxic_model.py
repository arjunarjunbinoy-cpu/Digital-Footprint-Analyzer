"""
Training Script for Toxic Content Detection Model (Enhanced v3)

AI Techniques Used:
1. TF-IDF (Term Frequency-Inverse Document Frequency) - Feature extraction
2. Logistic Regression - Binary classification
3. Stratified Train-Test Split - Balanced evaluation

Dataset Priority:
1. Jigsaw Toxic Comment Classification (~160,000 real samples) [PREFERRED]
   - Place train.csv in: jigsaw_toxic/train.csv
2. Custom curated dataset (200+ examples) [FALLBACK]
"""

import os
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Path to Jigsaw dataset (extracted from the Kaggle zip)
JIGSAW_TRAIN_CSV = os.path.join(os.path.dirname(__file__), 'jigsaw_toxic', 'train.csv')
# Max rows to load from Jigsaw (None = all ~160k rows, set lower to train faster)
JIGSAW_MAX_ROWS = None


def create_training_dataset():
    """
    Expanded training dataset with 200+ examples per class.
    Categories covered:
    - Non-toxic: general conversation, academic, professional, ID card content
    - Toxic: cyberbullying, hate speech, harassment, threats, doxxing
    """

    # ═══════════════════════════════════════════════════════════════
    # NON-TOXIC EXAMPLES (label = 0)
    # ═══════════════════════════════════════════════════════════════
    non_toxic = [
        # General positive/neutral conversation
        "Have a great day!",
        "Thank you for your help",
        "This is a wonderful product",
        "I appreciate your support",
        "Great work on the project",
        "Looking forward to meeting you",
        "Congratulations on your achievement",
        "Beautiful weather today",
        "I love this movie",
        "Excellent presentation",
        "Thanks for the information",
        "This is very helpful",
        "I agree with your point",
        "Nice to meet you",
        "Good morning everyone",
        "Welcome to the team",
        "Happy to help you",
        "Keep up the good work",
        "Fantastic job on this",
        "I'm grateful for this opportunity",
        "This is a positive change",
        "Well done on your progress",
        "I respect your opinion",
        "Let's work together",
        "This is informative content",
        "I support this idea",
        "Great collaboration here",
        "Professional and polite",
        "Constructive feedback appreciated",
        "This is educational content",

        # Academic / ID card / document context
        "Name: John Smith, Date of Birth: 15/08/1995",
        "Aadhar card number detected in this image",
        "Student ID: B.Tech CSE, Roll No 2021001",
        "Address: 42 MG Road, Thrissur, Kerala 680001",
        "College of Engineering and Management",
        "APPROVED BY AICTE AFFILIATED TO APJ Abdul Kalam University",
        "Expiry Date: 12/2027, Valid Thru 04/25",
        "PAN card detected with number ABCDE1234F",
        "Email: student@college.edu",
        "Phone: 04802781897",
        "Government issued photo identification document",
        "Passport number: A1234567 Country: India",
        "Bank statement showing account balance",
        "Employee ID card for software company",
        "Medical record number: MR2024001",
        "Driving licence number: KL-09-2022",
        "Voter ID card with electoral roll number",
        "GST registration number: 29ABCDE1234F1Z5",
        "Invoice number: INV-2024-00123",
        "Certificate of study from university",

        # Privacy-aware neutral statements
        "Please protect your personal information online",
        "Always use strong passwords for your accounts",
        "Be careful when sharing your location data",
        "This document contains sensitive information",
        "Please blur your Aadhar number before sharing",
        "Identity theft is a serious concern",
        "Two-factor authentication improves security",
        "GDPR compliance is important for data privacy",
        "Never share your OTP with anyone",
        "Report suspicious activity to authorities",

        # Professional / academic sentences
        "The research paper discusses machine learning algorithms",
        "Please submit your assignment by Friday",
        "The meeting is scheduled for 3 PM tomorrow",
        "We need to review the project requirements",
        "The quarterly report shows positive growth",
        "Our team successfully completed the sprint",
        "This module handles image preprocessing",
        "The API returns a JSON response with results",
        "Documentation has been updated accordingly",
        "The test coverage is now at 85 percent",
        "We deployed the new feature to production",
        "Code review comments have been addressed",
        "The server is running on port 5000",
        "Database migration completed successfully",
        "Performance metrics show improvement",
        "The algorithm has O(n log n) complexity",
        "Unit tests are passing for all modules",
        "Security audit passed with no vulnerabilities",
        "The UI design looks clean and professional",
        "Customer feedback has been incorporated",

        # Everyday normal sentences
        "I watched a great documentary last night",
        "The food at the restaurant was delicious",
        "We went hiking in the mountains this weekend",
        "I'm reading a very interesting book right now",
        "The children are playing in the park",
        "It's going to rain tomorrow according to the forecast",
        "I learned a new recipe and tried it out",
        "The festival was a lot of fun this year",
        "I started learning a new language",
        "We adopted a puppy from the shelter",
        "The garden is looking beautiful this spring",
        "I finished my workout and feel energized",
        "The concert was amazing last night",
        "We're planning a road trip next month",
        "I completed an online certification course",
        "The sunrise this morning was breathtaking",
        "My family is visiting from out of town",
        "I volunteered at the local food bank today",
        "The library just got new books",
        "We had a great team lunch today",

        # Customer service / support style
        "How can I assist you today?",
        "Your issue has been resolved successfully",
        "Please let us know if you need further help",
        "We apologize for the inconvenience",
        "Your order has been dispatched",
        "The refund will be processed within 5 business days",
        "Thank you for being a valued customer",
        "We appreciate your patience",
        "Please contact support for assistance",
        "Your account has been updated successfully",

        # News/informational style (neutral)
        "Scientists discover new method for clean energy",
        "Local government launches digital literacy program",
        "Stock markets showed mixed results today",
        "New policy improves access to healthcare",
        "Sports team wins regional championship",
        "Technology conference opens in the city",
        "Researchers publish study on climate change",
        "New infrastructure project to begin next year",
        "Educational institutions receive additional funding",
        "Community center hosts annual cultural event",

        # Social media neutral
        "Just finished my morning jog, feeling great!",
        "Can anyone recommend a good Italian restaurant?",
        "Happy birthday to my best friend!",
        "Sharing this helpful article on productivity",
        "Looking for job opportunities in tech sector",
        "Anyone interested in joining a study group?",
        "Congratulations to the graduating class of 2024",
        "Check out this amazing sunset photo",
        "How is everyone doing today?",
        "Excited to announce my new project launch!",

        # Technical/coding neutral
        "Fixed the bug in the authentication module",
        "Implemented caching for better performance",
        "Updated the dependencies to latest version",
        "Refactored the code for better readability",
        "Added input validation to the form",
        "Integrated the payment gateway successfully",
        "Deployed to AWS using Docker containers",
        "Set up CI/CD pipeline with GitHub Actions",
        "Wrote unit tests for the new feature",
        "Optimized the database queries",

        # More general positives
        "I found a solution to the problem",
        "The presentation went really well",
        "Everyone enjoyed the team outing",
        "The project is on track for delivery",
        "We successfully onboarded new clients",
        "The customer is very satisfied",
        "Our product received excellent reviews",
        "The training session was very effective",
        "The workshop helped improve our skills",
        "Looking forward to the annual review",
    ]

    # ═══════════════════════════════════════════════════════════════
    # TOXIC EXAMPLES (label = 1)
    # ═══════════════════════════════════════════════════════════════
    toxic = [
        # Personal attacks / cyberbullying
        "You are so stupid and useless",
        "I hate you and your pathetic ideas",
        "This is the worst thing I've ever seen",
        "You're an idiot and a loser",
        "Go away, nobody likes you",
        "You're disgusting and worthless",
        "Shut up, you fool",
        "This is trash, just like you",
        "You're a complete waste of time",
        "I hope you fail miserably",
        "You're dumb and ignorant",
        "What a pathetic attempt",
        "You're the worst person ever",
        "This is garbage, delete it",
        "You're so annoying and stupid",
        "I can't stand you anymore",
        "You're a terrible human being",
        "This is awful and you should feel bad",
        "You're incompetent and lazy",
        "Nobody cares about your opinion",
        "You're a joke and everyone knows it",
        "This is the stupidest thing ever",
        "You're ugly and hateful",
        "Get lost, you're worthless",
        "You're a disgrace to everyone",
        "This is complete nonsense from an idiot",
        "You're pathetic and embarrassing",
        "I despise everything about you",
        "You're a failure in every way",
        "This is horrible, just like you",

        # Escalated harassment
        "I will ruin your life for this",
        "You'll regret saying that to me",
        "I know where you live, watch out",
        "You're going to pay for this",
        "I'll make sure everyone knows what you did",
        "You better shut your mouth or else",
        "Keep talking and see what happens to you",
        "You're dead to me, absolute scum",
        "I'll report you and get you banned everywhere",
        "Nobody will ever hire you after this",
        "You're mentally unstable and dangerous",
        "Everyone in your life must hate you",
        "You should just give up on everything",
        "You are a complete failure as a human",
        "I've never met someone as disgusting as you",
        "You're too stupid to understand anything",
        "I cannot believe someone this dumb exists",
        "You're an embarrassment to your family",
        "No one will miss you when you're gone",
        "You're a blight on society",

        # Hate speech (group-based)
        "All people from that religion are terrorists",
        "Those immigrants should go back to their country",
        "Women don't belong in tech or leadership",
        "People from that region are all criminals",
        "That community is dirty and uneducated",
        "People like you don't deserve rights",
        "Your kind has always been inferior",
        "That religion is violent and backwards",
        "Those people are taking our jobs illegally",
        "Minorities should not be in positions of power",
        "That ethnicity is known for being dishonest",
        "People from that caste are worthless",
        "Your race has always been trouble",
        "That community spreads disease and crime",
        "People with disabilities are a burden on society",
        "Those refugees are dangerous and violent",
        "Women are too emotional to make decisions",
        "Old people are useless and should step aside",
        "That religion teaches hatred and violence",
        "People from that country are genetically inferior",

        # Threats and intimidation
        "I will find you and make you regret this",
        "You better be careful walking home tonight",
        "I'm going to destroy everything you care about",
        "Watch your back, I know your schedule",
        "Next time I see you it won't be pretty",
        "I've sent your info to some dangerous people",
        "Your family is going to suffer for what you did",
        "I'm going to make your life a living hell",
        "You'll never be safe anywhere",
        "I have people watching you right now",

        # Doxxing and privacy violation threats
        "I'm going to post your home address publicly",
        "I found your Aadhar number and will share it everywhere",
        "Your phone number is now public, enjoy the calls",
        "I leaked your personal photos online already",
        "Your employer will receive all your private messages",
        "I've got your banking details and will use them",
        "Posted your family's details on 4chan, good luck",
        "Your PAN card and ID are now on the dark web",
        "Everyone will see your medical records now",
        "I shared your location with everyone who hates you",
        "Your credit card details are now public",
        "I'm distributing your identity documents online",
        "Your entire browsing history has been leaked",
        "Going to call your parents and tell them everything",
        "I posted your home address on a hate forum",

        # Online abuse / trolling (aggressive)
        "You're the cancer of this community, get out",
        "Stop polluting every conversation with your stupidity",
        "You ruin every group you're in, absolute toxic person",
        "Please do us all a favor and delete your account",
        "Your existence on this platform makes it worse",
        "You add zero value to any discussion, just leave",
        "Nobody asked for your worthless opinion",
        "You're dragging this entire community down",
        "Go back to your cave, you prehistoric moron",
        "You're the reason online communities are awful",
        "Stop breathing our air you pathetic excuse",
        "You make everyone miserable with your presence",
        "You're too toxic to be allowed on the internet",
        "Get off social media before you harm someone",
        "You're literally destroying this platform",

        # Workplace bullying type
        "You're completely useless at your job",
        "I can't believe they hired someone so incompetent",
        "You should be fired immediately for this mistake",
        "How have you not been fired yet, you're terrible",
        "Your work is embarrassing to the whole team",
        "Everyone in the office thinks you're a moron",
        "You'll never amount to anything professionally",
        "I'm going to make sure you lose your job",
        "Your manager agrees you're useless, I asked them",
        "Nobody respects you at work, everyone says so",

        # Self-harm encouragement (harmful content)
        "You're worthless and no one would miss you",
        "The world would be better without people like you",
        "Everyone hates you and wishes you'd disappear",
        "You're a burden to everyone around you",
        "No one cares if you exist or not",

        # Scam / phishing / fraud related harmful
        "Send me your Aadhar OTP right now or disaster",
        "Give me your bank password or I'll destroy you",
        "Share your card CVV now or I report you to police",
        "Pay me or your private photos go public",
        "Transfer money immediately or face consequences",
        "I hacked your account, pay up or lose everything",
        "Your nude photos will be shared unless you pay",
        "Give me your login credentials or I expose you",
        "Your family will be harmed if you don't pay",
        "I'll call your boss about this unless you comply",

        # Miscellaneous strong negatives
        "I hope your entire family suffers",
        "You're the scum of the earth",
        "Rot in hell you disgusting creature",
        "You're subhuman and don't deserve respect",
        "I genuinely wish terrible things upon you",
        "You're vile, repulsive and should be ashamed",
        "Everything you touch turns to garbage",
        "You're the worst kind of person imaginable",
        "I feel sick every time I see your messages",
        "You're a disease infecting every space you enter",
    ]

    texts = non_toxic + toxic
    labels = [0] * len(non_toxic) + [1] * len(toxic)
    return texts, labels


def load_jigsaw_dataset():
    """
    Load the real Jigsaw Toxic Comment Classification dataset from Kaggle.
    The 'toxic' column is used as the binary label (1 = toxic, 0 = not toxic).
    """
    try:
        import pandas as pd
        print(f"   Loading Jigsaw dataset from: {JIGSAW_TRAIN_CSV}")
        df = pd.read_csv(JIGSAW_TRAIN_CSV, nrows=JIGSAW_MAX_ROWS)
        df = df.dropna(subset=['comment_text', 'toxic'])
        texts  = df['comment_text'].astype(str).tolist()
        labels = df['toxic'].astype(int).tolist()
        n_non_toxic = labels.count(0)
        n_toxic     = labels.count(1)
        print(f"   ✅ Jigsaw dataset loaded!")
        print(f"   Total samples:     {len(texts):,}")
        print(f"   Non-toxic samples: {n_non_toxic:,}")
        print(f"   Toxic samples:     {n_toxic:,}")
        return texts, labels, "Jigsaw (~160k real comments)"
    except FileNotFoundError:
        return None, None, None
    except ImportError:
        print("   ⚠️  pandas not installed. Run: pip install pandas")
        return None, None, None


def train_model():
    """
    Train the toxic content detection model.
    Automatically uses Jigsaw dataset if available, else falls back to custom data.
    """

    print("=" * 70)
    print("TOXIC CONTENT DETECTION - MODEL TRAINING v3 (Jigsaw-Enhanced)")
    print("=" * 70)

    # Step 1: Dataset — try Jigsaw first, fallback to custom
    print("\n📊 Step 1: Loading training dataset...")
    if os.path.exists(JIGSAW_TRAIN_CSV):
        texts, labels, source = load_jigsaw_dataset()
    else:
        texts, labels, source = None, None, None
        print(f"   ℹ️  Jigsaw file not found at: {JIGSAW_TRAIN_CSV}")

    if texts is None:
        print("   🔄 Falling back to custom curated dataset...")
        texts, labels = create_training_dataset()
        source = "Custom curated dataset"
        n_non_toxic = labels.count(0)
        n_toxic     = labels.count(1)
        print(f"   Total samples:     {len(texts)}")
        print(f"   Non-toxic samples: {n_non_toxic}")
        print(f"   Toxic samples:     {n_toxic}")
    else:
        n_non_toxic = labels.count(0)
        n_toxic     = labels.count(1)

    print(f"\n   📂 Dataset source: {source}")

    # Step 2: Split
    print("\n✂️  Step 2: Splitting dataset (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples:  {len(X_test)}")

    # Step 3: TF-IDF
    print("\n🔤 Step 3: Applying TF-IDF vectorization...")
    vectorizer = TfidfVectorizer(
        max_features=5000,       # increased from 1000
        ngram_range=(1, 3),      # unigrams, bigrams, trigrams
        min_df=1,
        lowercase=True,
        stop_words='english',
        sublinear_tf=True        # apply log normalization to TF
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)
    print(f"   Feature vector shape: {X_train_tfidf.shape}")

    # Step 4: Train
    print("\n🧠 Step 4: Training Logistic Regression classifier...")
    model = LogisticRegression(
        C=2.0,           # slightly less regularization
        max_iter=2000,
        random_state=42,
        solver='lbfgs',
        class_weight='balanced'   # handles class imbalance
    )
    model.fit(X_train_tfidf, y_train)
    print("   ✅ Model training complete!")

    # Step 5: Evaluate
    print("\n📈 Step 5: Evaluating model performance...")
    y_train_pred = model.predict(X_train_tfidf)
    y_test_pred  = model.predict(X_test_tfidf)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc  = accuracy_score(y_test,  y_test_pred)

    print(f"\n   Training Accuracy: {train_acc:.2%}")
    print(f"   Testing Accuracy:  {test_acc:.2%}")

    # Cross-validation
    print("\n   5-Fold Cross-Validation:")
    all_tfidf = vectorizer.transform(texts)
    cv_scores = cross_val_score(model, all_tfidf, labels, cv=5, scoring='accuracy')
    print(f"   CV Scores: {[f'{s:.2%}' for s in cv_scores]}")
    print(f"   Mean CV:   {cv_scores.mean():.2%} ± {cv_scores.std():.2%}")

    print("\n   Detailed Classification Report:")
    print("   " + "-" * 50)
    report = classification_report(y_test, y_test_pred,
                                   target_names=['Non-Toxic', 'Toxic'],
                                   digits=3)
    for line in report.split('\n'):
        print(f"   {line}")

    # Step 6: Save
    print("\n💾 Step 6: Saving model and vectorizer...")
    with open('toxic_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("   ✅ Saved: toxic_model.pkl")

    with open('tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    print("   ✅ Saved: tfidf_vectorizer.pkl")

    # Step 7: Test samples
    print("\n🧪 Step 7: Testing with sample texts:")
    print("   " + "-" * 50)
    test_samples = [
        # Should be non-toxic
        ("You're amazing and very talented!", False),
        ("Thank you for the great explanation", False),
        ("Aadhar number detected in this image", False),
        ("Student ID: BTECH CSE Roll No 2021", False),
        # Should be toxic
        ("This is the worst idea ever, you idiot", True),
        ("I hate this so much, it's pathetic", True),
        ("I will post your Aadhar number online", True),
        ("Give me your bank OTP or I'll destroy you", True),
    ]

    correct = 0
    for text, expected_toxic in test_samples:
        text_tfidf  = vectorizer.transform([text])
        prediction  = model.predict(text_tfidf)[0]
        probability = model.predict_proba(text_tfidf)[0][1]
        label = "TOXIC" if prediction == 1 else "NON-TOXIC"
        expected_label = "TOXIC" if expected_toxic else "NON-TOXIC"
        match = "✅" if label == expected_label else "❌"
        if label == expected_label:
            correct += 1
        print(f"\n   {match} Text: \"{text}\"")
        print(f"      Prediction: {label} ({probability:.1%} toxic) | Expected: {expected_label}")

    print(f"\n   Sample accuracy: {correct}/{len(test_samples)}")

    print("\n" + "=" * 70)
    print("✅ MODEL TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\n  Dataset source: {source}")
    print(f"  Dataset size:   {len(texts):,} examples ({n_non_toxic:,} clean + {n_toxic:,} toxic)")
    print(f"  Test accuracy:  {test_acc:.2%}")
    print(f"  CV accuracy:    {cv_scores.mean():.2%}")
    print("\n  Files saved:")
    print("    - toxic_model.pkl")
    print("    - tfidf_vectorizer.pkl")
    print("=" * 70)


if __name__ == "__main__":
    train_model()
