"""
Load the saved model and predict sentiment for new Somali text.

Examples:
    python src/predict.py "Aad ayaan ugu faraxsanahay guusha."
"""
from pathlib import Path
import sys
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "somali_sentiment_model.pkl"

def main():
    if len(sys.argv) < 2:
        print('Usage: python src/predict.py "Geli qoraalka Soomaaliga ah halkan"')
        raise SystemExit(1)

    text = " ".join(sys.argv[1:])
    model = joblib.load(MODEL_PATH)
    prediction = model.predict([text])[0]
    print("Text:", text)
    print("Predicted sentiment:", prediction)

if __name__ == "__main__":
    main()
