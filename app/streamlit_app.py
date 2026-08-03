import streamlit as st
from src.inference.predict import predict_image

st.title("Masked Emotion Classifier (Demo)")
img = st.file_uploader("Upload a close-up face image", type=["jpg","jpeg","png"])

if img is not None:
    with open("app/_tmp_image.png","wb") as f:
        f.write(img.read())
    try:
        pred = predict_image("app/_tmp_image.png")
        st.json(pred)
    except Exception as e:
        st.error(f"Model not found or error occurred: {e}")
        st.info("Train a model first, then restart this app.")
