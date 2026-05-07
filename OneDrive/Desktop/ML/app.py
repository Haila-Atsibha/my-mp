import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import joblib
import sys
import os
import librosa
import soundfile as sf
import tempfile
from datetime import datetime

# Standard import
from features import extract_features, get_emotion

# Set page config
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
    <style>
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin: 10px 0;
    }
    .emotion-happy { background-color: #FFD700; color: #333; }
    .emotion-sad { background-color: #4169E1; color: white; }
    .emotion-angry { background-color: #DC143C; color: white; }
    .emotion-neutral { background-color: #A9A9A9; color: white; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Load model and scaler
@st.cache_resource
def load_emotion_model():
    current_dir = Path(__file__).parent
    model_path = current_dir / "models" / "emotion_model.joblib"
    scaler_path = current_dir / "models" / "scaler.joblib"
    
    if not model_path.exists() or not scaler_path.exists():
        st.error("❌ Model files not found. Please train the model first.")
        st.stop()
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    return model, scaler

model, scaler = load_emotion_model()

# Emotion labels and colors
EMOTION_COLORS = {
    "happy": "#FFD700",
    "sad": "#4169E1",
    "angry": "#DC143C",
    "neutral": "#A9A9A9",
}

def predict_emotion(audio_file_path):
    """Predict emotion from audio file."""
    try:
        features = extract_features(audio_file_path)
        if features is None:
            raise ValueError(f"Feature extraction returned None. Librosa failed to load the audio file or the file is empty/corrupt.")
        
        features_scaled = scaler.transform([features])
        probabilities = model.predict_proba(features_scaled)[0]
        emotion = model.predict(features_scaled)[0]
        
        # Create emotion probabilities dict
        emotion_probs = {}
        for emotion_label, prob in zip(model.classes_, probabilities):
            emotion_probs[emotion_label] = prob
        
        return emotion, emotion_probs
    except Exception as e:
        st.error(f"Error processing audio: {str(e)}")
        return None, None

def plot_confidence_bars(emotion_probs):
    """Plot confidence scores for each emotion."""
    emotions = list(emotion_probs.keys())
    scores = list(emotion_probs.values())
    
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [EMOTION_COLORS.get(e, "#808080") for e in emotions]
    bars = ax.barh(emotions, scores, color=colors)
    ax.set_xlabel("Confidence Score", fontsize=12)
    ax.set_title("Emotion Prediction Confidence", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1)
    
    # Add percentage labels
    for i, (bar, score) in enumerate(zip(bars, scores)):
        ax.text(score + 0.02, i, f"{score:.1%}", va="center", fontweight="bold")
    
    plt.tight_layout()
    return fig

# Title and description
st.title("🎙️ Speech Emotion Recognition")
st.markdown(
    """
    Analyze emotions from speech audio using machine learning.
    Upload an audio file or record in real-time to get emotion predictions.
    """
)

# Sidebar
with st.sidebar:
    st.header("Navigation")
    page = st.radio("Select Mode:", ["📁 Upload Audio", "🎙️ Record Audio", "ℹ️ About Model"])

# Main content
if page == "📁 Upload Audio":
    st.header("Upload Audio File")
    
    col1, col2 = st.columns(2)
    
    with col1:
        uploaded_file = st.file_uploader(
            "Choose an audio file (WAV, MP3, OGG)",
            type=["wav", "mp3", "ogg", "flac"],
            help="Upload an audio file to analyze emotion",
        )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = tmp_file.name
        
        try:
            # Display audio player
            st.audio(uploaded_file, format="audio/wav")
            
            # Make prediction
            if st.button("🔍 Predict Emotion", key="predict_upload"):
                with st.spinner("Analyzing audio..."):
                    emotion, probs = predict_emotion(tmp_path)
                
                if emotion:
                    # Display prediction
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown(
                            f"""
                            <div class="prediction-box emotion-{emotion}">
                            Predicted Emotion:<br>{emotion.upper()}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        
                        # Display confidence scores as text
                        st.subheader("Confidence Scores")
                        for emot, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
                            st.metric(f"{emot.capitalize()}", f"{prob:.1%}")
                    
                    with col2:
                        fig = plot_confidence_bars(probs)
                        st.pyplot(fig)
        
        finally:
            # Clean up
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

elif page == "🎙️ Record Audio":
    st.header("Record Audio in Real-Time")
    
    st.info("Record audio directly from your microphone and get instant emotion predictions.")
    
    try:
        from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration, WebRtcStreamerState
        import av
        import queue
        
        # Initialize session state for recording
        if "audio_frames_queue" not in st.session_state:
            st.session_state.audio_frames_queue = queue.Queue()
        if "webrtc_playing" not in st.session_state:
            st.session_state.webrtc_playing = False
        if "recorded_audio_path" not in st.session_state:
            st.session_state.recorded_audio_path = None
        if "sample_rate" not in st.session_state:
            st.session_state.sample_rate = None
        
        class AudioFrameProcessor:
            def __init__(self, frames_queue):
                self.frames_queue = frames_queue
                self.sample_rate = None
            
            def recv(self, frame):
                audio = frame.to_ndarray().T
                self.frames_queue.put((audio, frame.sample_rate))
                return frame
        
        audio_processor = AudioFrameProcessor(st.session_state.audio_frames_queue)
        
        rtc_configuration = RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        )
        
        webrtc_ctx = webrtc_streamer(
            key="speech-emotion-recognition",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_configuration,
            media_stream_constraints={"audio": True, "video": False},
            async_processing=True,
            audio_frame_callback=audio_processor.recv,
        )
        
        # Handle start/stop transitions
        if webrtc_ctx.state.playing:
            if not st.session_state.webrtc_playing:
                # Transition to playing: Reset queue and state
                st.session_state.webrtc_playing = True
                while not st.session_state.audio_frames_queue.empty():
                    try:
                        st.session_state.audio_frames_queue.get_nowait()
                    except queue.Empty:
                        break
                st.session_state.sample_rate = None
                st.session_state.recorded_audio_path = None
            
            st.info("🔴 Recording... Speak clearly into your microphone.")
            
        else:
            if st.session_state.webrtc_playing:
                # Transition to stopped: Process the accumulated frames
                st.session_state.webrtc_playing = False
                
                frames_list = []
                sample_rate = None
                try:
                    while True:
                        audio, sr = st.session_state.audio_frames_queue.get_nowait()
                        frames_list.append(audio)
                        if sample_rate is None:
                            sample_rate = sr
                except queue.Empty:
                    pass
                
                if frames_list and sample_rate:
                    try:
                        audio_data = np.concatenate(frames_list, axis=0)
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                            st.session_state.recorded_audio_path = tmp_file.name
                            sf.write(
                                st.session_state.recorded_audio_path, 
                                audio_data, 
                                sample_rate
                            )
                    except Exception as e:
                        st.error(f"Error saving recording: {str(e)}")
                else:
                    st.warning("⚠️ No audio captured. Please ensure microphone is working and try again.")
        
        # Automatically predict when recording is finished
        if st.session_state.recorded_audio_path and not webrtc_ctx.state.playing:
            if os.path.exists(st.session_state.recorded_audio_path):
                st.markdown("---")
                st.subheader("Prediction Result")
                
                with st.spinner("Analyzing your recorded audio..."):
                    emotion, probs = predict_emotion(st.session_state.recorded_audio_path)
                
                if emotion:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown(
                            f"""
                            <div class="prediction-box emotion-{emotion}">
                            Predicted Emotion:<br>{emotion.upper()}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        
                        st.subheader("Confidence Scores")
                        for emot, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
                            st.metric(f"{emot.capitalize()}", f"{prob:.1%}")
                    
                    with col2:
                        fig = plot_confidence_bars(probs)
                        st.pyplot(fig)
                else:
                    st.error("Could not process the recording.")
                
                # Optional clear button
                if st.button("🔄 Clear Result"):
                    if os.path.exists(st.session_state.recorded_audio_path):
                        os.remove(st.session_state.recorded_audio_path)
                    st.session_state.recorded_audio_path = None
                    st.rerun()
    
    except ImportError as e:
        st.error(
            f"❌ Recording feature requires `streamlit-webrtc` and `soundfile`. Error: {str(e)}\n"
            "Install them with:\n```bash\npip install streamlit-webrtc soundfile\n```"
        )
        st.info("For now, use the **Upload Audio** tab to test the model.")
    except Exception as e:
        st.error(f"Error with recording: {str(e)}")
        st.info("Please try reloading the page and check your microphone permissions.")

elif page == "ℹ️ About Model":
    st.header("About the Model")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Architecture")
        st.write(
            """
            - **Algorithm**: Random Forest Classifier
            - **Number of Trees**: 200
            - **Max Depth**: 15
            - **Class Weight**: Balanced
            """
        )
    
    with col2:
        st.subheader("Feature Extraction")
        st.write(
            """
            - **MFCC** - 40 features
            - **Chroma** - 12 features
            - **Spectral Contrast** - 7 features
            - **Mel Spectrogram** - 128 features
            - **Tonnetz** - 6 features
            - **Zero Crossing Rate** - 1 feature
            """
        )
    
    st.subheader("Supported Emotions")
    emotion_cols = st.columns(4)
    emotions_list = ["Happy", "Sad", "Angry", "Neutral"]
    emotion_keys = ["happy", "sad", "angry", "neutral"]
    
    for col, emotion, key in zip(emotion_cols, emotions_list, emotion_keys):
        with col:
            st.markdown(
                f'<div style="background-color: {EMOTION_COLORS[key]}; padding: 20px; '
                f'border-radius: 10px; text-align: center; color: white; font-weight: bold;">'
                f'{emotion}</div>',
                unsafe_allow_html=True,
            )
    
    st.subheader("Dataset")
    st.write(
        """
        Trained on the RAVDESS Emotional Speech Audio Dataset, enhanced via **Data Augmentation**:
        - Original: 1,440 audio clips (24 actors, 8 emotions)
        - **Augmented**: Over 4,300 clips (added White Noise & Pitch Shifting) to vastly improve accuracy.
        
        This model focuses on 4 core emotions: Happy, Sad, Angry, and Neutral.
        """
    )
    
    st.subheader("How It Works")
    st.write(
        """
        1. **Audio Upload**: Upload a WAV, MP3, or OGG audio file
        2. **Feature Extraction**: Extract acoustic features from the audio
        3. **Normalization**: Scale features using StandardScaler
        4. **Prediction**: Feed features into Random Forest model
        5. **Output**: Display predicted emotion and confidence scores
        """
    )

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #888; font-size: 12px;'>
    Speech Emotion Recognition | Built with Streamlit & scikit-learn
    </div>
    """,
    unsafe_allow_html=True,
)
