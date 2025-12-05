import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import time
# We will remove the matplotlib import since we replaced it with st.progress,
# but keeping it in the original code block for context is fine.

# --- CONFIGURATION ---
# 🎨 Simplified Color Palette
SUCCESS_COLOR = "#4CAF50"  # Green
DANGER_COLOR = "#F44336"   # Red
ACCENT_COLOR = "#FF9800"   # Orange (for Uploader/Buttons)
BG_LIGHT = "#FFFDE7"       # Pale Yellow/Cream
BG_MAIN = "#FFFFFF"        # Pure White
HEADER_BG = "#E8F5E9"      # Very light green for header background

st.set_page_config(
    page_title="🍑 Fruit Freshness Checker",
    page_icon="✅",
    layout="centered"
)

# --- CUSTOM CSS STYLING ---
st.markdown(
    f"""
    <style>
    /* 1. Main Background */
    .stApp {{
        background-color: {BG_LIGHT};
        color: #333333;
    }}

    /* 2. Attractive Header Container */
    .stHeaderContainer {{
        background-color: {HEADER_BG};
        padding: 10px 0;
        margin-bottom: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }}
    
    /* 3. Header and Title */
    h1 {{
        color: {SUCCESS_COLOR};
        text-align: center;
        padding-top: 10px;
        font-weight: 800;
        letter-spacing: 1.5px;
    }}
    h3 {{
        text-align: center;
        color: #616161;
        margin-bottom: 10px; /* Reduced margin */
    }}
    
    /* 4. Uploader Button & Box */
    .stFileUploader > div {{
        border: 3px dashed {ACCENT_COLOR};
        border-radius: 15px;
        padding: 20px;
    }}

    /* 5. Prediction Card Styling */
    .prediction-card-fresh, .prediction-card-rotten {{
        padding: 30px;
        border-radius: 18px;
        text-align: center;
        margin-top: 25px;
        box-shadow: 0 8px 16px rgba(0,0,0,0.15); 
        background-color: {BG_MAIN};
    }}
    .prediction-card-fresh {{
        border: 4px solid {SUCCESS_COLOR};
    }}
    .prediction-card-rotten {{
        border: 4px solid {DANGER_COLOR};
    }}

    .result-text {{
        font-size: 3em; 
        font-weight: bold;
        margin: 0;
    }}

    /* 6. Simple Fixed Footer */
    footer {{
        visibility: hidden; /* Hide default Streamlit footer */
    }}
    .footer-content {{
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        background-color: #f1f1f1; /* Light gray */
        color: #616161;
        text-align: center;
        padding: 10px 0;
        font-size: 0.85rem;
        border-top: 1px solid #cccccc;
        z-index: 1000;
    }}
    
    /* Ensure content is not hidden behind the fixed footer */
    .block-container {{
        padding-bottom: 60px; 
    }}

    </style>
    """,
    unsafe_allow_html=True
)

# --- HEADER & INTRO ---
# Wrap the title and intro in a custom div for the header styling
st.markdown('<div class="stHeaderContainer">', unsafe_allow_html=True)
st.title("🍑 Fruit Freshness Classifier")
st.markdown("<h3>Is your fruit perfectly Fresh 🍃 or unfortunately Rotten 🍂?</h3>",
             unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)


# --- MODEL LOADING ---
@st.cache_resource
def load_classification_model():
    """Loads the pre-trained Keras model."""
    try:
        model = tf.keras.models.load_model("fruit_fresh_model.h5")
        return model
    except Exception as e:
        st.error(
            f"Error loading model. Please ensure 'fruit_fresh_model.h5' is available.")
        return None

model = load_classification_model()

# --- MAIN UPLOAD & PREDICTION AREA (Rest of the application logic) ---
if model:
    uploaded_file = st.file_uploader(
        "Upload a fruit image...",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False
    )

    if uploaded_file is not None:

        col_img, col_result = st.columns([1, 1], gap="large")

        with col_img:
            img = Image.open(uploaded_file)
            st.markdown("---")
            st.image(img, caption='Uploaded Image',
                     use_container_width=True)
            st.markdown("---")

        with col_result:
            st.markdown("## Prediction Status")

            # --- PREPROCESSING & PREDICTION ---
            with st.spinner("Analyzing fruit texture and color..."):
                time.sleep(0.5)

                img_resized = img.resize((224, 224))
                img_array = np.array(img_resized) / 255.0
                img_array = np.expand_dims(img_array, axis=0)

                pred_prob = model.predict(img_array)[0][0]

            # --- DETERMINE LABEL & STYLING ---
            if pred_prob > 0.5:
                label_text = "Rotten 🤢"
                confidence = pred_prob
                color = DANGER_COLOR
                card_class = "prediction-card-rotten"
                message = "Caution: This fruit is unfortunately past its prime."
            else:
                label_text = "Fresh ✅"
                confidence = 1 - pred_prob
                color = SUCCESS_COLOR
                card_class = "prediction-card-fresh"
                message = "Perfect! This fruit is ready to be enjoyed."

            # --- DISPLAY RESULTS (FOCAL POINT) ---
            st.markdown(
                f"""
                <div class="{card_class}">
                    <p class="result-text" style="color:{color};">{label_text}</p>
                    <p style='font-size:1.2rem; margin-top:10px;'>
                        Confidence: <b>{confidence*100:.2f}%</b>
                    </p>
                    <p style='font-size:1rem; font-style:italic; color:#616161;'>
                        {message}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            # --- VISUAL CONFIDENCE BAR ---
            st.markdown(
                "<h4 style='text-align:center; margin-top:20px;'>Confidence Visualization</h4>", unsafe_allow_html=True)

            st.progress(int(confidence * 100))

            st.markdown(
                f"<p style='text-align:center; font-size:0.9rem;'>Fresh: {100-confidence*100:.2f}% | Rotten: {confidence*100:.2f}%</p>", unsafe_allow_html=True)


# --- SAMPLE IMAGES (Cleaned up layout) ---
st.markdown("---")
st.markdown("## 🖼️ Dataset Samples", unsafe_allow_html=True)

sample_images = [
    ("Fresh Peach", "samples/fresh_peach.jpg"),
    ("Rotten Strawberry", "samples/rotten_strawberry.jpg"),
    ("Fresh Pomegranate", "samples/fresh_pomegranate.jpg"),
]

cols = st.columns(len(sample_images))
for i, (caption, img_path) in enumerate(sample_images):
    try:
        sample_img = Image.open(img_path)
        cols[i].image(sample_img, caption=caption, use_container_width=True)
    except Exception:
        cols[i].caption(f"Image for '{caption}' not found")

# --- ATTRACTIVE AND SIMPLE FOOTER ---
st.markdown(
    """
    <div class="footer-content">
        Developed for HamiSkills ML Internship | Model v1.0 | &copy; 2025
    </div>
    """,
    unsafe_allow_html=True
)