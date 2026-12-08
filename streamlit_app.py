from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch import nn
from skimage.feature import hog


st.set_page_config(
    page_title="Steel Surface Defect Classification",
    page_icon="🔍",
    layout="wide"
)

MODEL_DIR = Path(__file__).resolve().parent / "models"

DEFECT_NAMES = {
    "Cr": "Crazing",
    "In": "Inclusion",
    "Pa": "Patches",
    "PS": "Pitted Surface",
    "RS": "Rolled-in Scale",
    "Sc": "Scratches"
}


def build_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, 3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(2048, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, 6)
    )


@st.cache_resource
def load_models():
    svm = joblib.load(MODEL_DIR / "svm_model.pkl")
    encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")

    cnn = build_cnn()

    cnn.load_state_dict(
        torch.load(
            MODEL_DIR / "improved_cnn_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    cnn.eval()

    return svm, cnn, encoder


def preprocess_image(image):
    resized = cv2.resize(
        image,
        (128, 128),
        interpolation=cv2.INTER_AREA
    )

    return resized.astype(np.float32) / 255.0


def predict_svm(image, model, encoder):
    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2)
    )

    prediction = model.predict(
        features.reshape(1, -1)
    )[0]

    code = encoder.classes_[int(prediction)]

    return DEFECT_NAMES[code]


def predict_cnn(image, model, encoder):
    tensor = torch.from_numpy(image)
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    with torch.inference_mode():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(
            probabilities, dim=1
        )

    code = encoder.classes_[prediction.item()]

    return DEFECT_NAMES[code], confidence.item() * 100


st.title("Steel Surface Defect Classification")

st.markdown(
    "### Computer Vision and Machine Learning"
)

st.write(
    "An interactive application for identifying steel "
    "surface defects using HOG-SVM and convolutional "
    "neural networks."
)

st.divider()

with st.sidebar:
    st.header("About the Project")

    st.write(
        "This project compares traditional machine learning "
        "with deep learning for steel surface inspection."
    )

    st.subheader("Supported Defects")

    for defect in DEFECT_NAMES.values():
        st.write(f"• {defect}")

    st.divider()

    st.subheader("Developer")
    st.write("Vaishnavi Thyagaraju")
    st.caption("Information Science and Engineering")
    st.caption("Vemana Institute of Technology")

    st.markdown(
        "[GitHub Repository]"
        "(https://github.com/vaishnavi-t17/"
        "Steel-Surface-Defect-Classification)"
    )


st.header("Surface Image Analysis")

uploaded_file = st.file_uploader(
    "Upload a steel surface image",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)

if uploaded_file is not None:

    file_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        st.error("Unable to read the uploaded image.")

    else:
        processed_image = preprocess_image(image)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image, width=300)

        with col2:
            st.subheader("Preprocessed Image")
            st.image(
                processed_image,
                width=300,
                clamp=True
            )

        if st.button(
            "Analyse Image",
            type="primary",
            use_container_width=True
        ):
            try:
                with st.spinner("Analysing surface features..."):

                    svm_model, cnn_model, encoder = load_models()

                    svm_prediction = predict_svm(
                        processed_image,
                        svm_model,
                        encoder
                    )

                    cnn_prediction, confidence = predict_cnn(
                        processed_image,
                        cnn_model,
                        encoder
                    )

                st.divider()
                st.header("Classification Results")

                result1, result2, result3 = st.columns(3)

                result1.metric(
                    "SVM Prediction",
                    svm_prediction
                )

                result2.metric(
                    "CNN Prediction",
                    cnn_prediction
                )

                result3.metric(
                    "CNN Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(confidence / 100)

                if svm_prediction == cnn_prediction:
                    st.success(
                        "Both models predict the same defect category. "
                        "Agreement does not guarantee correctness."
                    )
                else:
                    st.warning(
                        "The models produced different predictions. "
                        "Manual inspection is recommended."
                    )

            except Exception as error:
                st.error(f"Classification failed: {error}")

else:
    st.info(
        "Upload a steel surface image to begin classification."
    )


st.divider()

st.header("Experimental Performance")

metric1, metric2, metric3 = st.columns(3)

metric1.metric("Dataset Images", "1,800")
metric2.metric("Defect Categories", "6")
metric3.metric("Best Clean Accuracy", "94.07%")

performance = pd.DataFrame({
    "Model": [
        "Original SVM",
        "Original CNN",
        "Augmented SVM",
        "Improved CNN"
    ],
    "Clean Accuracy (%)": [
        85.19, 80.74, 84.81, 94.07
    ],
    "Noisy Accuracy (%)": [
        18.15, 28.52, 19.26, 90.74
    ]
})

st.dataframe(
    performance,
    hide_index=True,
    use_container_width=True
)

st.bar_chart(
    performance.set_index("Model"),
    y=[
        "Clean Accuracy (%)",
        "Noisy Accuracy (%)"
    ]
)

st.caption(
    "These results are from exploratory experiments on "
    "the NEU-CLS dataset, rather than independent "
    "industrial validation."
)

st.divider()

st.header("Limitations")

st.write(
    "The models were trained on a specific steel surface "
    "dataset and may not generalise reliably to unfamiliar "
    "images. Model confidence does not guarantee prediction "
    "accuracy."
)

st.caption(
     Intended for learning and experimentation, "
    "not industrial quality certification."
)
