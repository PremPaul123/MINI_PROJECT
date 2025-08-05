import streamlit as st
import numpy as np
import os
import gdown
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# ------------------- CONFIG -------------------
st.set_page_config(page_title="Currency Detection 💸", layout="centered")

# Google Drive model info
FILE_ID = "1WWV7DhwyzpvRSA5OKgOKw5pYC9qYksqT"  # 🔁 Your shared model file ID
MODEL_PATH = "models/Pretrained_Currency.h5"

# ------------------- LOAD MODEL -------------------
@st.cache_resource
def load_currency_model():
    try:
        if not os.path.exists(MODEL_PATH):
            st.info("📥 Downloading model from Google Drive...")
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            gdown.download(id=FILE_ID, output=MODEL_PATH, quiet=False)
            st.success("✅ Model downloaded successfully.")
        model = load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"❌ Failed to load model: {e}")
        st.stop()

# Load the pretrained model
model = load_currency_model()

# ------------------- CLASS LABELS -------------------
CLASS_NAMES = [
    "₹10", "₹20", "₹50", "₹100", "₹200", "₹500", "₹2000"
]

# ------------------- UI -------------------
st.title("💸 Indian Currency Detection System")
st.write("Upload an image or use your camera to identify the Indian currency note.")

# Input selection: Upload or Camera
input_option = st.radio("Choose Input Type:", ("Upload Image", "Use Camera"))

# Image placeholder
image_data = None

if input_option == "Upload Image":
    uploaded_file = st.file_uploader("📷 Upload Image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image_data = Image.open(uploaded_file).convert("RGB")

elif input_option == "Use Camera":
    camera_file = st.camera_input("📸 Take a picture")
    if camera_file:
        image_data = Image.open(camera_file).convert("RGB")

# ------------------- PREDICTION -------------------
if image_data:
    try:
        # Show image
        st.image(image_data, caption="Input Image", use_column_width=True)

        # Preprocess image
        img = image_data.resize((224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        # Predict
        with st.spinner("Analyzing..."):
            prediction = model.predict(img_array)
            predicted_index = np.argmax(prediction)
            confidence = np.max(prediction) * 100
            predicted_class = CLASS_NAMES[predicted_index]

        # Show results
        st.success(f"💵 Predicted Denomination: {predicted_class}")
        st.info(f"🔍 Confidence: {confidence:.2f}%")

    except Exception as e:
        st.error(f"⚠️ Error during prediction: {e}")
