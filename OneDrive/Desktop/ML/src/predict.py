import argparse
from pathlib import Path

import joblib

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from features import extract_features


def load_model(model_path, scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def predict_emotion(file_path, model, scaler):
    feature_vector = extract_features(file_path)
    if feature_vector is None:
        raise ValueError(f"Unable to extract features from: {file_path}")

    scaled_features = scaler.transform([feature_vector])
    prediction = model.predict(scaled_features)
    return prediction[0]


def parse_args():
    parser = argparse.ArgumentParser(description="Predict emotion from a WAV file.")
    parser.add_argument("file_path", type=Path, help="Path to the WAV file to predict.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/emotion_model.joblib"),
        help="Path to the trained model file.",
    )
    parser.add_argument(
        "--scaler",
        type=Path,
        default=Path("models/scaler.joblib"),
        help="Path to the saved scaler file.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model, scaler = load_model(args.model, args.scaler)
    prediction = predict_emotion(str(args.file_path), model, scaler)
    print(f"Predicted Emotion: {prediction}")


if __name__ == "__main__":
    main()
