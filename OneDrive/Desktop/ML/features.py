import os
import warnings

import librosa
import numpy as np

EMOTION_LABELS = {
    1: "neutral",
    2: "calm",
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fearful",
    7: "disgust",
    8: "surprised",
}


def load_audio(file_path, sr=None):
    """Load a WAV file safely using librosa with the original sample rate."""
    try:
        audio, sample_rate = librosa.load(file_path, sr=sr, mono=True)
        if audio.size == 0:
            return None, None
        return audio, sample_rate
    except Exception as exc:
        warnings.warn(f"Could not load audio '{file_path}': {exc}")
        return None, None


def extract_features_from_array(audio, sample_rate, n_mfcc=40):
    """Extract a combined feature vector from an audio array."""
    if audio is None or len(audio) == 0:
        return None

    # Ensure audio is float type for librosa
    audio = audio.astype(np.float32)

    # 1. MFCC
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)
    
    # 2. Chroma
    chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)
    
    # 3. Spectral Contrast
    spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sample_rate)
    
    # 4. Zero Crossing Rate
    zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)
    
    # 5. Mel Spectrogram
    mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate)
    
    # 6. Tonnetz (Requires harmonic component)
    try:
        y_harmonic = librosa.effects.harmonic(y=audio)
        tonnetz = librosa.feature.tonnetz(y=y_harmonic, sr=sample_rate)
    except Exception:
        # Fallback if tonnetz fails (e.g., audio too short)
        tonnetz = np.zeros((6, 1))

    feature_vector = np.concatenate(
        [
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1),
            np.mean(chroma, axis=1),
            np.std(chroma, axis=1),
            np.mean(spectral_contrast, axis=1),
            np.std(spectral_contrast, axis=1),
            np.array([np.mean(zero_crossing_rate), np.std(zero_crossing_rate)]),
            np.mean(mel, axis=1),
            np.std(mel, axis=1),
            np.mean(tonnetz, axis=1),
            np.std(tonnetz, axis=1),
        ]
    )

    return feature_vector

def extract_features(file_path, n_mfcc=40):
    """Extract a combined feature vector from a single audio file."""
    audio, sample_rate = load_audio(file_path, sr=None)
    if audio is None or sample_rate is None:
        return None
    return extract_features_from_array(audio, sample_rate, n_mfcc=n_mfcc)


def get_emotion(file_name):
    """Map a dataset filename to an emotion label using the RAVDESS file code."""
    if not file_name:
        return None

    try:
        code = int(os.path.basename(file_name).split("-")[2])
        return EMOTION_LABELS.get(code)
    except (IndexError, ValueError):
        return None