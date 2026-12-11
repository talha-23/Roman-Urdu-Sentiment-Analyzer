import numpy as np
from predict import predict_sentiment

TEST_CASES = [
    ("bohat zabardast product hai paisa vasool", "Positive"),
    ("quality bhot achi hai aur packing bhi behtareen thi", "Positive"),
    ("toota howa nahi hai aur kaam sahi karta hai", "Positive"),
    ("bilkul bakwas aur fazool cheez hai paisay zaya hogaye", "Negative"),
    ("product ki quality bilkul bhi achi nahi hai", "Negative"),
    ("koi bhi na khareeday bilkul kharab hai", "Negative"),
    ("maza nhn aya bilkul bekaar hai", "Negative"),
    ("delivery late thi lekin product theek hai guzara ho jata hai", "Neutral"),
    ("price ke hisab se average hai na bohat acha na bohat bura", "Neutral"),
    ("cheez normal hai bas kaam chal jata hai", "Neutral"),
]

print("\n" + "=" * 72)
print("INDIVIDUAL MODELS & ENSEMBLE EVALUATION ON TEST SUITE")
print("=" * 72)

correct = 0
for review, expected in TEST_CASES:
    res = predict_sentiment(review)
    is_ok = res["final"] == expected
    if is_ok:
        correct += 1
    status = "PASS" if is_ok else "FAIL"

    print(f"\n[{status}] Expected: {expected:8s} | Predicted: {res['final']:8s} ({res['confidence']:.0%})")
    print(f"  Review     : {review}")
    print(f"  Normalized : {res['cleaned_classical']}")
    print(f"  LR         : {res['lr'][0]:8s} {np.round(res['lr'][1], 2)}")
    print(f"  NB         : {res['nb'][0]:8s} {np.round(res['nb'][1], 2)}")
    if res["bert"][1] is not None:
        print(f"  mBERT      : {res['bert'][0]:8s} {np.round(res['bert'][1], 2)}")

print("\n" + "=" * 72)
print(f"TOTAL PASSED: {correct}/{len(TEST_CASES)} ({correct / len(TEST_CASES):.0%})")
print("=" * 72)