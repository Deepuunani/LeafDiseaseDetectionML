import streamlit as st
import joblib
import numpy as np
from PIL import Image
import tempfile
import os

from feature_extraction import extract_features

# ==========================
# Load Model
# ==========================

model = joblib.load("saved_model/best_model.pkl")
scaler = joblib.load("saved_model/scaler.pkl")

class_names = [
    "Early Blight",
    "Healthy",
    "Late Blight"
]

st.set_page_config(
    page_title="Plant Leaf Disease Detection",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Plant Leaf Disease Detection")

st.write(
    "Upload a potato leaf image to detect the disease using Machine Learning."
)

uploaded_file = st.file_uploader(
    "Choose an Image",
    type=["jpg", "jpeg", "png"]
)
# ==========================
# Prediction
# ==========================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Leaf Image",
        use_container_width=True
    )

    if st.button("Predict Disease"):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".jpg"
        ) as tmp:

            image.save(tmp.name)

            temp_path = tmp.name

        features = extract_features(temp_path)

        os.remove(temp_path)

        if features is None:

            st.error("Unable to process image.")

        else:

            features = features.reshape(1, -1)

            features = scaler.transform(features)

            prediction = model.predict(features)[0]

            disease = class_names[prediction]

            confidence = 100.0

            if hasattr(model, "predict_proba"):

                confidence = np.max(
                    model.predict_proba(features)
                ) * 100

            st.success("Prediction Completed")

            st.subheader("Prediction")

            st.info(disease)

            st.subheader("Confidence Score")

            st.progress(int(confidence))

            st.write(f"**{confidence:.2f}%**")
                        # ==========================
            # Disease Information
            # ==========================

            st.subheader("Disease Information")

            if disease == "Healthy":

                st.success("""
The potato leaf appears healthy.

No disease symptoms were detected.
""")

            elif disease == "Early Blight":

                st.warning("""
Early Blight is a fungal disease caused by Alternaria solani.

Symptoms:
• Brown circular spots
• Yellowing leaves
• Reduced crop yield
""")

            elif disease == "Late Blight":

                st.error("""
Late Blight is caused by Phytophthora infestans.

Symptoms:
• Dark brown or black lesions
• White fungal growth
• Rapid spread during humid conditions
""")

            # ==========================
            # Prevention Tips
            # ==========================

            st.subheader("Prevention Tips")

            if disease == "Healthy":

                st.success("""
✅ Continue regular irrigation.

✅ Use balanced fertilizers.

✅ Monitor crops regularly.

✅ Remove damaged leaves if found.
""")

            elif disease == "Early Blight":

                st.warning("""
✅ Remove infected leaves.

✅ Apply recommended fungicides.

✅ Avoid overhead irrigation.

✅ Practice crop rotation.
""")

            elif disease == "Late Blight":

                st.error("""
✅ Remove infected plants immediately.

✅ Apply suitable fungicides.

✅ Improve field drainage.

✅ Avoid excessive moisture.
""")

            # ==========================
            # Footer
            # ==========================

            st.markdown("---")

            st.info(
                "This prediction is generated using Machine Learning models (Random Forest, SVM, and KNN) for educational purposes."
            )

            st.success("Prediction Completed Successfully!")