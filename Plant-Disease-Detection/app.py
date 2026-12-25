"""AgroVision AI - Plant Disease Detection System (Streamlit app).

Run with:  streamlit run app.py
"""
import io
import json

import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from disease_info import get_info
from utils import (CLASS_NAMES_PATH, MODEL_PATH, METRICS_PATH, decode_and_resize,
                   parse_class_name)

APP_TITLE = "AgroVision AI – Plant Disease Detection System"
LOW_CONFIDENCE = 0.70  # below this a warning is shown
MAX_UPLOAD_PIXELS = 50_000_000

st.set_page_config(page_title="AgroVision AI", page_icon="🌿", layout="wide")

st.markdown("""
<style>
.hero {background: linear-gradient(120deg, #1b5e20 0%, #43a047 100%); padding: 1.6rem 2rem;
       border-radius: 14px; color: white; margin-bottom: 1.2rem;}
.hero h1 {color: white; margin: 0; font-size: 2rem;}
.hero p {margin: .3rem 0 0 0; opacity: .92;}
.badge {display: inline-block; padding: .35rem .9rem; border-radius: 999px; font-weight: 700; color: white;}
.badge.healthy {background: #2e7d32;}
.badge.diseased {background: #c62828;}
.card {background: #f6faf6; border: 1px solid #d7e8d7; border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: .8rem;}
.card h4 {margin: 0 0 .4rem 0; color: #1b5e20;}
.label {color: #666; font-size: .85rem; margin-bottom: 0;}
.value {font-size: 1.35rem; font-weight: 700; margin-top: 0;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the trained model ...")
def load_model_and_classes():
    """Load the trained model and class labels once. Returns (model, class_names, error_message)."""
    missing = [p.name for p in (MODEL_PATH, CLASS_NAMES_PATH) if not p.exists()]
    if missing:
        return None, None, f"Missing file(s): {', '.join(missing)} in the 'models/' folder."
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    except Exception as exc:  # corrupted / incompatible files
        return None, None, f"The model files could not be loaded: {exc}"
    if model.output_shape[-1] != len(class_names):
        return None, None, (f"Model has {model.output_shape[-1]} outputs but class_names.json lists "
                            f"{len(class_names)} classes. Re-run train_model.py.")
    return model, class_names, None


def read_uploaded_image(uploaded_file):
    """Validate the upload. Returns (bytes, PIL image) or raises ValueError with a friendly message."""
    data = uploaded_file.getvalue()
    if not data:
        raise ValueError("The uploaded file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
            if probe.width * probe.height > MAX_UPLOAD_PIXELS:
                raise ValueError("The image is too large. Please upload a smaller image.")
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("This file is not a valid or readable image. Please upload a JPG, JPEG or PNG leaf photo.")
    return data, image


def predict(model, data, top_k=3):
    """Same preprocessing as training (utils.decode_and_resize) -> softmax probabilities."""
    try:
        tensor = decode_and_resize(data)
    except tf.errors.InvalidArgumentError:
        raise ValueError("The image could not be decoded. Please upload a different JPG, JPEG or PNG file.")
    probs = model(tf.expand_dims(tensor, 0), training=False).numpy()[0]
    top = probs.argsort()[::-1][:top_k]
    return [(int(i), float(probs[i])) for i in top]


def home_page(class_names):
    st.subheader("Welcome to AgroVision AI")
    st.write(
        "Plant diseases reduce crop yield and quality, and early identification is the key to "
        "controlling them. **AgroVision AI** uses a deep-learning model (MobileNetV2 transfer "
        "learning, trained on the PlantVillage dataset) to recognise the plant and the disease "
        "from a single photo of a leaf, and then suggests general treatment and prevention measures."
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><h4>1. Upload</h4>Upload a clear photo of a single plant leaf (JPG, JPEG or PNG).</div>', unsafe_allow_html=True)
    c2.markdown('<div class="card"><h4>2. Analyse</h4>The image is resized to 224 × 224 and classified by the trained MobileNetV2 model.</div>', unsafe_allow_html=True)
    c3.markdown('<div class="card"><h4>3. Get advice</h4>See the plant, disease, confidence, and treatment and prevention tips.</div>', unsafe_allow_html=True)

    if class_names:
        plants = sorted({parse_class_name(c)[0] for c in class_names})
        st.markdown(f"**Model coverage:** {len(class_names)} classes across {len(plants)} plants – " + ", ".join(plants) + ".")
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            m = json.load(f)
        st.markdown(f"**Measured on the held-out test set ({m['test_images']} images):** "
                    f"accuracy {m['accuracy']*100:.2f} %, macro F1-score {m['macro']['f1_score']*100:.2f} %.")
    st.info("Use the sidebar to open **Disease Detection**. This tool is an educational aid and does not replace "
            "advice from an agricultural expert.")


def detection_page(model, class_names):
    st.subheader("Disease Detection")
    uploaded = st.file_uploader("Upload a plant leaf image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.caption("Supported formats: JPG, JPEG, PNG.")
        return

    try:
        data, image = read_uploaded_image(uploaded)
        with st.spinner("Analysing the leaf ..."):
            top = predict(model, data)
    except ValueError as err:
        st.error(str(err))
        return

    best_idx, confidence = top[0]
    class_name = class_names[best_idx]
    plant, condition, is_healthy = parse_class_name(class_name)
    description, treatment, prevention = get_info(class_name, is_healthy)

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.image(image, caption=uploaded.name, use_container_width=True)
    with right:
        status = "Healthy" if is_healthy else "Diseased"
        st.markdown(f'<span class="badge {status.lower()}">{"✅" if is_healthy else "⚠️"} {status}</span>',
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        a.markdown(f'<p class="label">Plant</p><p class="value">{plant}</p>', unsafe_allow_html=True)
        b.markdown(f'<p class="label">Condition / Disease</p><p class="value">{condition}</p>', unsafe_allow_html=True)
        st.markdown(f'<p class="label">Confidence</p><p class="value">{confidence*100:.2f} %</p>', unsafe_allow_html=True)
        st.progress(min(max(confidence, 0.0), 1.0))
        if confidence < LOW_CONFIDENCE:
            st.warning(f"Low confidence (below {LOW_CONFIDENCE*100:.0f} %). The result may be unreliable – "
                       "try a clearer, well-lit photo of a single leaf, and check that the plant is one the model supports.")

        st.markdown("**Top predictions**")
        st.table({"Class": [" – ".join(parse_class_name(class_names[i])[:2]) for i, _ in top],
                  "Confidence": [f"{p*100:.2f} %" for _, p in top]})

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="card"><h4>About</h4>{description}</div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="card"><h4>Treatment</h4>{treatment}</div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="card"><h4>Prevention</h4>{prevention}</div>', unsafe_allow_html=True)
    st.caption("General guidance only. Confirm the diagnosis with a local agricultural expert before applying chemicals.")


def main():
    st.markdown(f'<div class="hero"><h1>🌿 {APP_TITLE}</h1>'
                '<p>Upload a leaf photo and get an AI-powered diagnosis in seconds.</p></div>',
                unsafe_allow_html=True)
    page = st.sidebar.radio("Navigation", ["Home", "Disease Detection"])
    st.sidebar.caption("Model: MobileNetV2 (transfer learning)\n\nDataset: PlantVillage")

    model, class_names, error = load_model_and_classes()
    if page == "Home":
        home_page(class_names)
        if error:
            st.error(error)
        return

    if error:
        st.error(error)
        st.markdown("Train the model first:\n```\npython prepare_dataset.py\npython train_model.py\n```")
        return
    detection_page(model, class_names)


main()
