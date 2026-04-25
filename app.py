import streamlit as st
from fastapi import FastAPI

from main import MODEL_PATH
from tools.model_loader import get_device, load_model
from tools.inference import run_inference
from tools.audio import load_audio, to_wav_bytes

@st.cache_resource
def get_loaded_model(checkpoint_path):
    device = get_device()
    model, args = load_model(checkpoint_path, device)
    return model, args, device


st.set_page_config(page_title="Music Removal Test", layout="centered")
st.title("Music Removal Test")

checkpoint_path = st.text_input("Checkpoint", MODEL_PATH)
model, args, device = get_loaded_model(checkpoint_path)
sample_rate = args.get("sr", 8000)

st.caption(f"Device: {device} | Sample rate: {sample_rate} Hz")

uploaded_file = st.file_uploader("Upload a mixture WAV file", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file, format=uploaded_file.type)

    if st.button("Separate"):
        with st.spinner("Running inference..."):
            mixture = load_audio(uploaded_file, sample_rate)
            speech, music, _ = run_inference(model, mixture, device)

            speech_wav = to_wav_bytes(speech, sample_rate)
            music_wav = to_wav_bytes(music, sample_rate)

        st.subheader("Speech")
        st.audio(speech_wav, format="audio/wav")
        st.download_button("Download speech", speech_wav, "speech.wav", "audio/wav")

        st.subheader("Music")
        st.audio(music_wav, format="audio/wav")
        st.download_button("Download music", music_wav, "music.wav", "audio/wav")
