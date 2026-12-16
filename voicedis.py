import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle

# Load trained model and label encoder
model = load_model("model.h5")
with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# Function to extract mel spectrogram
def extract_mel_spectrogram(file_path, sr=22050, n_mels=256, fixed_frames=256):
    y, _ = librosa.load(file_path, sr=sr, duration=5.0)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    if mel_spec_db.shape[1] < fixed_frames:
        mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, fixed_frames - mel_spec_db.shape[1])), mode='constant')
    else:
        mel_spec_db = mel_spec_db[:, :fixed_frames]

    return (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-6)

# Function to reshape spectrogram into segments
def reshape_feature(mel_spec, segments=8):
    mel_spec = mel_spec.T  # shape (fixed_frames, n_mels)
    total_frames = mel_spec.shape[0]
    segment_length = total_frames // segments
    segments_array = np.array([mel_spec[i * segment_length:(i + 1) * segment_length, :] for i in range(segments)])
    return np.expand_dims(segments_array, axis=-1)

# Function to predict from an audio file
def predict_audio(file_path, model, label_encoder, sr=22050, n_mels=256, fixed_frames=256, segments=8):
    mel_spec = extract_mel_spectrogram(file_path, sr=sr, n_mels=n_mels, fixed_frames=fixed_frames)
    features = reshape_feature(mel_spec, segments=segments)
    features = np.expand_dims(features, axis=0)
    pred = model.predict(features)
    pred_class = np.argmax(pred, axis=1)
    predicted_label = label_encoder.inverse_transform(pred_class)[0]
    confidence = np.max(pred)

    if confidence < 0.47:
        return "vocal_paralysis", pred
    return predicted_label, pred

# Example usage
sample_file = "temp_audio.mp3"  
if os.path.exists(sample_file):
    predicted_label, probabilities = predict_audio(sample_file, model, le)
    print(f"Predicted Disease: {predicted_label}") 
else:
    print("Sample file not found. Please provide a valid WAV file.")
