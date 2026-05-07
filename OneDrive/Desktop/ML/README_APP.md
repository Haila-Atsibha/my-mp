# Speech Emotion Recognition Web App

A Streamlit web application for real-time speech emotion recognition using machine learning.

## Features

- **📁 Upload Audio**: Analyze emotions from uploaded audio files (WAV, MP3, OGG, FLAC)
- **🎙️ Record Audio**: Real-time recording and emotion prediction
- **📊 Confidence Scores**: View probability distribution for each emotion
- **ℹ️ Model Information**: Learn about the model architecture and training data

## Supported Emotions

- 😊 Happy
- 😢 Sad
- 😠 Angry
- 😐 Neutral

## Prerequisites

1. Trained model files in `models/` directory:
   - `emotion_model.joblib`
   - `scaler.joblib`

2. Feature extraction module in `src/` directory:
   - `features.py`

## Installation

### 1. Install Required Packages

Using the provided requirements file:
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install streamlit numpy pandas matplotlib scikit-learn librosa soundfile joblib streamlit-webrtc
```

### 2. Verify Model Files

Ensure your trained model files exist:
```
ML/
├── models/
│   ├── emotion_model.joblib
│   └── scaler.joblib
├── src/
│   └── features.py
├── datasets/
│   └── audio_speech_actors_01-24/
└── app.py
```

## Running the App

### Start the Streamlit Server

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

### Development Mode

For development with auto-reload:
```bash
streamlit run app.py --logger.level=debug
```

## Usage

### Upload Audio Mode
1. Click on "Upload Audio" in the sidebar
2. Select an audio file from your computer
3. Click "Predict Emotion"
4. View the predicted emotion and confidence scores
5. A bar chart shows confidence for each emotion category

### Record Audio Mode
1. Click on "Record Audio" in the sidebar
2. Allow microphone access in your browser
3. Speak into the microphone
4. Click "Stop Recording & Predict"
5. View results

**Note**: Recording feature requires `streamlit-webrtc`. If not installed, use Upload mode instead.

### Model Information
Click "About Model" to learn about:
- Model architecture and parameters
- Feature extraction methods
- Dataset information
- How the prediction pipeline works

## File Structure

```
ML/
├── app.py                          # Main Streamlit app
├── requirements.txt                # Python dependencies
├── packages.txt                    # System dependencies (for Streamlit Cloud)
├── README_APP.md                   # This file
├── src/
│   ├── features.py                # Feature extraction functions
│   ├── train.py                   # Model training script
│   ├── predict.py                 # Prediction module
│   └── ...
├── models/
│   ├── emotion_model.joblib       # Trained model
│   └── scaler.joblib              # Feature scaler
├── datasets/
│   └── audio_speech_actors_01-24/ # Training dataset
└── notebooks/
    └── audio_model_evaluation.ipynb  # Model evaluation
```

## Model Details

- **Algorithm**: Random Forest Classifier
- **Trees**: 200
- **Input Features**: 388 acoustic features
  - MFCC (40 features)
  - Chroma (12 features)
  - Spectral Contrast (7 features)
  - Mel Spectrogram (128 features)
  - Tonnetz (6 features)
  - Zero Crossing Rate (1 feature)
  - Statistical derivatives (mean, std for each)
- **Classes**: 4 emotions (Happy, Sad, Angry, Neutral)
- **Training Set**: RAVDESS Emotional Speech Audio Dataset (Enhanced via Data Augmentation with White Noise and Pitch Shifting to >4300 samples)

## Features Extracted

From each audio file, the app extracts:

1. **Mel-Frequency Cepstral Coefficients (MFCC)**
   - 40-dimensional features representing the power spectrum
   - Commonly used in speech recognition and emotion detection

2. **Chroma STFT**
   - Represents the energy in 12 pitch classes
   - Captures tonal characteristics

3. **Spectral Contrast**
   - Measures the difference in magnitude between peaks and valleys
   - Indicates audio texture

4. **Zero Crossing Rate**
   - Number of times the signal crosses zero
   - Indicates noise vs voice content

5. **Mel Spectrogram**
   - A 128-dimensional representation of the audio frequencies as they are perceived by the human ear.

6. **Tonnetz**
   - 6-dimensional tonal centroid features calculated from harmonic network relationships.

## Troubleshooting

### Model files not found
```
Error: Model files not found. Please train the model first.
```
**Solution**: Run the model training notebook first:
```bash
jupyter notebook notebooks/audio_model_evaluation.ipynb
```

### Audio processing error
```
Error: Could not load audio file
```
**Solution**: 
- Ensure the audio file format is supported (WAV, MP3, OGG, FLAC)
- Check that the file is not corrupted
- Try converting to WAV format

### Recording not working
```
Warning: Recording feature requires streamlit-webrtc
```
**Solution**: Install streamlit-webrtc:
```bash
pip install streamlit-webrtc
```

### Module import errors
```
ImportError: No module named 'features'
```
**Solution**: Ensure `src/features.py` exists and contains the required functions

## Deployment

### Deploy on Streamlit Cloud

1. Push your code to GitHub
2. Go to [Streamlit Cloud](https://streamlit.io/cloud)
3. Click "New app"
4. Select your repository and main file (`app.py`)
5. Deploy!

### Deploy on Heroku

Create a `Procfile`:
```
web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```

Then deploy:
```bash
git push heroku main
```

## Performance Tips

- Upload WAV files for faster processing
- Longer audio clips provide more reliable predictions
- The model works best with clear speech audio
- Background noise may affect prediction accuracy

## Advanced Usage

### Batch Processing

To analyze multiple files programmatically:

```python
from pathlib import Path
import joblib
import sys
sys.path.insert(0, "src")
from features import extract_features

model = joblib.load("models/emotion_model.joblib")
scaler = joblib.load("models/scaler.joblib")

for audio_file in Path("audio_files").glob("*.wav"):
    features = extract_features(str(audio_file))
    features_scaled = scaler.transform([features])
    prediction = model.predict(features_scaled)[0]
    probs = model.predict_proba(features_scaled)[0]
    print(f"{audio_file}: {prediction} {probs}")
```

## Contributing

To improve the model:
1. Add more training data
2. Retrain the model with new parameters
3. Re-export model files
4. The app will automatically use the updated model

## License

This project is provided as-is for educational and research purposes.

## References

- [RAVDESS Dataset](https://zenodo.org/record/1188976)
- [Librosa Documentation](https://librosa.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [scikit-learn ML](https://scikit-learn.org/)

## Support

For issues or questions:
1. Check the troubleshooting section
2. Verify all files are in the correct locations
3. Ensure all dependencies are installed
4. Check the Streamlit logs for detailed error messages
