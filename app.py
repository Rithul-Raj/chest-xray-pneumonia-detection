import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# -------------------------
# Config
# -------------------------
MODEL_PATH = "model/pneumonia_mobilenetv2.h5"
IMAGE_SIZE = (224, 224)

# -------------------------
# Load model
# -------------------------
model = tf.keras.models.load_model(MODEL_PATH)

st.set_page_config(page_title="Pneumonia Detection", layout="centered")
st.title("Chest X-ray Pneumonia Detection")
st.write("Upload a chest X-ray image to check for possible pneumonia.")
st.warning("⚠️ Educational purpose only. Not a medical diagnosis.")

# -------------------------
# Image upload
# -------------------------
uploaded_file = st.file_uploader(
    "Upload X-ray image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)


    # Preprocess
    img = image.resize(IMAGE_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)[0][0]

    confidence = prediction if prediction > 0.5 else 1 - prediction
    confidence_percent = confidence * 100

    if prediction > 0.5:
        st.error(f"Pneumonia detected")
    else:
        st.success(f"Normal")

    st.progress(int(confidence_percent))
    st.write(f"Confidence: {confidence_percent:.2f}%")

