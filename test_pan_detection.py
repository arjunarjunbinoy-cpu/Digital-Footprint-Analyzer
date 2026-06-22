"""Quick test to verify PAN detection accuracy."""
from text_module import TextAnalyzer

ta = TextAnalyzer()

# Test cases: (description, text, should_detect_pan)
tests = [
    # ✅ Should be detected (real PANs)
    ("Real PAN (person)",         "PAN: ABCPE1234F",             True),
    ("Real PAN (company)",        "PAN card: AAACT2727Q",        True),
    ("PAN in sentence",           "My PAN number is BFHPE9267C", True),

    # ❌ Should NOT be detected (false positives)
    ("Lowercase garbage",         "wwivwicesceni",               False),
    ("Random lowercase",          "helloworld abc def xyz",       False),
    ("Mixed case garbage",        "AbcDE1234f",                  False),  # not fully uppercase
    ("11 char near-PAN",          "ABCPE12345F",                 False),  # too long
    ("Invalid 4th char (digit)",  "ABC3E1234F",                  False),  # 4th is digit
    ("Only letters, no digit",    "ABCDEFGHIJ",                  False),
    ("Invalid entity code (X)",   "ABCXE1234F",                  False),  # X not valid entity
]

print("=" * 55)
print("PAN DETECTION TEST RESULTS")
print("=" * 55)
pass_count = 0
for desc, text, expect in tests:
    ids = ta.detect_sensitive_ids(text)
    detected = len(ids['pan']) > 0
    status = "✅ PASS" if detected == expect else "❌ FAIL"
    if detected == expect:
        pass_count += 1
    print(f"{status}  {desc}")
    if detected:
        print(f"       found: {ids['pan']}")
print("=" * 55)
print(f"Result: {pass_count}/{len(tests)} tests passed")
