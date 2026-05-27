"""
Plant Disease Detection — Streamlit App
Supports two models:
  • model.keras  — MobileNetV2, 38 classes (~95% accuracy)
  • disease_model.pth — EfficientNet-B3, 15 classes (Pepper / Potato / Tomato)
"""

import os
import numpy as np
import streamlit as st
from PIL import Image

# ── 38-class label list (alphabetical, matches training folder order) ──────────
KERAS_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# ── 15-class label list for PyTorch model ─────────────────────────────────────
TORCH_CLASSES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# ── Disease info dictionary ────────────────────────────────────────────────────
DISEASE_INFO = {
    "healthy": {
        "status": "✅ Healthy",
        "description": "The plant appears healthy with no visible disease symptoms.",
        "treatment": "Continue regular care and monitoring.",
    },
    "default": {
        "status": "⚠️ Disease Detected",
        "description": "A plant disease has been detected.",
        "treatment": "Consult an agricultural expert for proper treatment.",
    },
}


# ── Model loaders (cached so they load only once) ─────────────────────────────
@st.cache_resource
def load_keras_model():
    import tensorflow as tf
    model_path = os.path.join(os.path.dirname(__file__), "model.keras")
    return tf.keras.models.load_model(model_path)


@st.cache_resource
def load_torch_model():
    import torch
    import torch.nn as nn
    import timm

    num_classes = 15
    model = timm.create_model("efficientnet_b3", pretrained=False)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    model_path = os.path.join(os.path.dirname(__file__), "disease_model.pth")
    model.load_state_dict(
        torch.load(model_path, map_location=torch.device("cpu"))
    )
    model.eval()
    return model


# ── Prediction helpers ─────────────────────────────────────────────────────────
def predict_keras(pil_image):
    import tensorflow as tf

    model = load_keras_model()
    img = pil_image.resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr, verbose=0)
    idx = int(np.argmax(preds, axis=1)[0])
    confidence = float(np.max(preds))
    return KERAS_CLASSES[idx], confidence, preds[0]


def predict_torch(pil_image):
    import torch
    from torchvision import transforms

    model = load_torch_model()
    tf_pipeline = transforms.Compose(
        [transforms.Resize((300, 300)), transforms.ToTensor()]
    )
    tensor = tf_pipeline(pil_image).unsqueeze(0)
    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, dim=1)
        conf, pred = torch.max(probs, 1)
    return TORCH_CLASSES[pred.item()], conf.item(), probs[0].numpy()


def get_disease_info(label: str) -> dict:
    if "healthy" in label.lower():
        return DISEASE_INFO["healthy"]
    return {
        "status": "⚠️ Disease Detected",
        "description": f"Detected: **{label.replace('_', ' ')}**",
        "treatment": "Consult an agricultural expert or apply appropriate fungicide/pesticide.",
    }


# ── Streamlit UI ───────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Plant Disease Detector",
        page_icon="🌿",
        layout="wide",
    )

    # Header
    st.title("🌿 Plant Disease Detection")
    st.markdown(
        "Upload a leaf image to detect plant diseases using deep learning models."
    )
    st.divider()

    # Sidebar — model selection
    with st.sidebar:
        st.header("⚙️ Settings")
        model_choice = st.radio(
            "Select Model",
            options=["MobileNetV2 (38 classes)", "EfficientNet-B3 (15 classes)"],
            help=(
                "MobileNetV2 covers 14 plant species with 38 disease/healthy classes.\n"
                "EfficientNet-B3 covers Pepper, Potato, and Tomato (15 classes)."
            ),
        )
        show_top5 = st.checkbox("Show top-5 predictions", value=True)
        st.divider()
        st.markdown("**Supported plants (MobileNetV2):**")
        st.markdown(
            "Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, "
            "Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato"
        )

    # Main area — image upload
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("📤 Upload Image")
        uploaded = st.file_uploader(
            "Choose a leaf image",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )

        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        st.subheader("🔍 Prediction Results")

        if uploaded:
            with st.spinner("Analyzing image..."):
                try:
                    if model_choice.startswith("MobileNetV2"):
                        label, confidence, all_probs = predict_keras(image)
                        classes = KERAS_CLASSES
                    else:
                        label, confidence, all_probs = predict_torch(image)
                        classes = TORCH_CLASSES

                    info = get_disease_info(label)

                    # Main result card
                    st.markdown(f"### {info['status']}")
                    st.markdown(f"**Prediction:** `{label.replace('_', ' ')}`")
                    st.progress(confidence, text=f"Confidence: {confidence * 100:.1f}%")
                    st.info(info["description"])
                    st.success(f"💊 **Recommendation:** {info['treatment']}")

                    # Top-5 predictions
                    if show_top5:
                        st.divider()
                        st.markdown("**Top-5 Predictions**")
                        top5_idx = np.argsort(all_probs)[::-1][:5]
                        for rank, idx in enumerate(top5_idx, 1):
                            prob = float(all_probs[idx])
                            name = classes[idx].replace("_", " ")
                            st.markdown(
                                f"{rank}. `{name}` — **{prob * 100:.2f}%**"
                            )

                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    st.exception(e)
        else:
            st.info("Upload a leaf image on the left to get started.")

    # Footer
    st.divider()
    st.caption(
        "Models trained on the PlantVillage dataset. "
        "For accurate diagnosis, consult a certified agronomist."
    )


if __name__ == "__main__":
    main()
