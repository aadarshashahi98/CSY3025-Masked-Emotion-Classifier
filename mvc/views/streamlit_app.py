import streamlit as st
from mvc.controllers.predict_controller import predict as predict_one
from mvc.controllers.train_controller import train_from_config

st.title("Masked Emotion Classifier – MVC Demo")

with st.expander("Train a model (from config)"):
    cfg = st.text_input("Config path", value="configs/model/baseline_cnn.yaml")
    if st.button("Train now"):
        with st.spinner("Training..."):
            try:
                train_from_config(cfg)
                st.success("Training finished. Best checkpoint saved to experiments/artifacts/model.keras")
            except Exception as e:
                st.error(f"Training failed: {e}")

st.subheader("Predict")
img = st.file_uploader("Upload a face image", type=["jpg","jpeg","png"])
if img:
    path = "mvc/_tmp.png"
    with open(path, "wb") as f:
        f.write(img.read())
    try:
        st.image(path, caption="Uploaded image", use_column_width=True)
        res = predict_one(path)
        st.json(res)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
