import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from features import extract_features, extract_features_from_array, get_emotion, load_audio
import librosa


ALLOWED_EMOTIONS = ["happy", "sad", "angry", "neutral"]
DEFAULT_DATASET_PATH = Path("datasets/audio_speech_actors_01-24")
DEFAULT_MODEL_DIR = Path("models")


def load_dataset(dataset_path, allowed_emotions=None):
    features = []
    labels = []
    dataset_path = Path(dataset_path)

    for file_path in dataset_path.rglob("*.wav"):
        emotion = get_emotion(file_path.name)
        if emotion is None:
            continue
        if allowed_emotions and emotion not in allowed_emotions:
            continue

        audio, sample_rate = load_audio(str(file_path))
        if audio is None:
            continue

        # 1. Original features
        feature_vector = extract_features_from_array(audio, sample_rate)
        if feature_vector is not None:
            features.append(feature_vector)
            labels.append(emotion)

        # 2. Add White Noise
        noise = np.random.normal(0, audio.std() / 2, audio.shape)
        noisy_audio = audio + noise
        noisy_features = extract_features_from_array(noisy_audio, sample_rate)
        if noisy_features is not None:
            features.append(noisy_features)
            labels.append(emotion)

        # 3. Pitch Shifting (Upward)
        try:
            pitched_audio = librosa.effects.pitch_shift(y=audio, sr=sample_rate, n_steps=2)
            pitched_features = extract_features_from_array(pitched_audio, sample_rate)
            if pitched_features is not None:
                features.append(pitched_features)
                labels.append(emotion)
        except Exception:
            pass

    return np.array(features), np.array(labels)


def build_model(model_name="random_forest"):
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

    if model_name == "svm":
        return SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=42,
        )

    raise ValueError(f"Unsupported model: {model_name}")


def tune_random_forest(X, y):
    param_grid = {
        "n_estimators": [200, 300, 400],
        "max_depth": [12, 15, 18],
        "class_weight": ["balanced", None],
    }
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X, y)
    return grid_search.best_estimator_, grid_search.best_params_


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, digits=4)
    matrix = confusion_matrix(y_test, predictions, labels=sorted(set(y_test)))
    return accuracy, report, matrix


def train_pipeline(dataset_path, model_name, output_dir, tune):
    dataset_path = Path(dataset_path)
    output_dir = Path(output_dir)

    print(f"Loading dataset from {dataset_path}")
    X, y = load_dataset(dataset_path, allowed_emotions=ALLOWED_EMOTIONS)

    if len(X) == 0:
        raise RuntimeError("No training data found. Check dataset path and labels.")

    print(f"Loaded {len(X)} examples with {len(set(y))} emotion labels.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if tune and model_name == "random_forest":
        print("Tuning RandomForestClassifier hyperparameters...")
        model, best_params = tune_random_forest(X_train_scaled, y_train)
        print("Best parameters:", best_params)
    else:
        model = build_model(model_name)

    print("Training model...")
    model.fit(X_train_scaled, y_train)

    accuracy, report, matrix = evaluate_model(model, X_test_scaled, y_test)

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "emotion_model.joblib")
    joblib.dump(scaler, output_dir / "scaler.joblib")

    print(f"Model saved to {output_dir / 'emotion_model.joblib'}")
    print(f"Scaler saved to {output_dir / 'scaler.joblib'}")
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification report:\n", report)
    print("Confusion matrix:")
    print(matrix)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a speech emotion recognition model.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the dataset folder containing WAV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Folder where model and scaler files are saved.",
    )
    parser.add_argument(
        "--model",
        choices=["random_forest", "svm"],
        default="random_forest",
        help="Model type to train.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable hyperparameter tuning for the RandomForest baseline.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    train_pipeline(args.dataset, args.model, args.output, args.tune)


if __name__ == "__main__":
    main()
