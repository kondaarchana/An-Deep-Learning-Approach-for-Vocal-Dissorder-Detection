import streamlit as st
import matplotlib.pyplot as plt
import librosa.display
import os
import numpy as np
from voicedis import predict_audio, model, le  # Importing from voicedis.py

st.title("Vocal Disorder Detection")
st.write("Upload an audio file to predict the vocal disorder.")

# File uploader
uploaded_file = st.file_uploader("Upload Audio File", type=["wav", "mp3"])

# Function to plot spectrogram
def plot_spectrogram(file_path):
    y, sr = librosa.load(file_path, sr=22050, duration=5.0)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=256)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mel_spec_db, sr=sr, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Mel Spectrogram')
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    st.pyplot(plt)

# Doctor suggestions dictionary
doctor_suggestions = {
    "polyps": """**Recommended Doctors for Vocal Polyps:**  
- **Dr. CHAVA ANJANEYULU**  
  - **Specialization:** ENT Specialist  
  - **Experience:** 19 years  
  - **Hospital:** Apollo Cradle Jubileehills  
  - **Contact:** +91 9000 185 185  
- **Dr. E C Vinaya Kumar**  
  - **Specialization:** ENT Specialist  
  - **Experience:** 38 years  
  - **Hospital:** Apollo Health City Jubilee Hills  
  - **Contact:** [Contact details not provided]""",
    
    "dysphonia": """**Recommended Doctors for Dysphonia:**  
- **Dr. E C Vinaya Kumar**  
  - **Specialization:** ENT Specialist  
  - **Experience:** 38 years  
  - **Hospital:** Apollo Health City Jubilee Hills  
  - **Contact:** [Contact details not provided]  
- **Dr. G Srinivasa Reddy**  
  - **Specialization:** ENT Specialist  
  - **Experience:** 26 years  
  - **Hospital:** Apollo Hospitals Hyderguda  
  - **Contact:** [Contact details not provided]""",
    
    "nodule": """**Recommended Doctor for Vocal Nodules:**  
- **Dr. Jaswinder Singh Saluja**  
  - **Specialization:** ENT Specialist  
  - **Experience:** 23 years  
  - **Hospital:** Apollo Health City Jubilee Hills  
  - **Contact:** [Contact details not provided]""",
    
    "vocal_paralysis": """**Recommended Doctors for Vocal Paralysis:**  
- **Dr. Shakuntala Ghosh**  
  - **Specialization:** ENT Specialist  
  - **Experience:** 25 years  
  - **Hospital:** Sri Rama ENT Care Center, Chaitanyapuri  
  - **Contact:** [Contact details not provided]  
- **Dr. Ranbeer Singh**  
  - **Specialization:** ENT Specialist  
  - **Experience:** 40 years  
  - **Hospital:** SMS ENT And Surgical Clinic, Himayat Nagar  
  - **Contact:** [Contact details not provided]""",
    
    "healthy": """Your voice appears healthy.  
For routine check-ups, consider consulting a general ENT specialist if needed."""
}

# --- Main Processing Section ---
if uploaded_file is not None:
    # Save the uploaded file temporarily
    file_path = f"temp_audio.{uploaded_file.name.split('.')[-1]}"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Play uploaded audio
    st.audio(file_path, format="audio/wav")
    
    # Display Spectrogram
    st.write("### Spectrogram of Uploaded Audio:")
    plot_spectrogram(file_path)
    
    # Predict vocal disorder
    predicted_label, probabilities = predict_audio(file_path, model, le)
    
    # Display prediction result
    st.write(f"### Predicted Disorder: {predicted_label}")
    
    # Show corresponding doctor suggestions
    if predicted_label in doctor_suggestions:
        st.write(doctor_suggestions[predicted_label])
    else:
        st.write("No valid classification found. Please consult an ENT specialist for further evaluation.")
