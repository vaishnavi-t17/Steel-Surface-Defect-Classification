"""Steel surface defect classification using SVM and CNN."""

from pathlib import Path

import cv2
import gradio as gr
import joblib
import numpy as np
import torch
import torch.nn as nn
from skimage.feature import hog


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
    """Construct the improved CNN architecture."""
    return nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),

        nn.Linear(128 * 4 * 4, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, 6)
    )


# Load existing trained models.
svm_model = joblib.load(MODEL_DIR / "svm_model.pkl")
encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")

class_names = [
    DEFECT_NAMES[code] for code in encoder.classes_
]

cnn_model = build_cnn()

cnn_model.load_state_dict(
    torch.load(
        MODEL_DIR / "improved_cnn_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

cnn_model.eval()


def preprocess_image(image):
    """Convert an RGB image into a normalised grayscale image."""
    gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    resized_image = cv2.resize(
        gray_image,
        (128, 128),
        interpolation=cv2.INTER_AREA
    )

    return resized_image.astype(np.float32) / 255.0


def predict_svm(image):
    """Extract HOG features and classify using the trained SVM."""
    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2)
    )

    prediction = svm_model.predict(
        features.reshape(1, -1)
    )[0]

    return class_names[int(prediction)]


def predict_cnn(image):
    """Return the CNN prediction and model confidence."""
    image_tensor = torch.tensor(
        image, dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    with torch.inference_mode():
        output = cnn_model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, prediction = probabilities.max(dim=1)

    return (
        class_names[prediction.item()],
        confidence.item() * 100
    )


def classify_steel_image(image):
    """Compare SVM and CNN predictions for an uploaded image."""
    if image is None:
        return "", "", "Please upload a steel surface image."

    processed_image = preprocess_image(image)

    svm_result = predict_svm(processed_image)
    cnn_result, confidence = predict_cnn(processed_image)

    if svm_result == cnn_result:
        agreement = "Both models agree"
    else:
        agreement = (
            "Models disagree - manual review recommended"
        )

    return (
        svm_result,
        f"{cnn_result} | Model confidence: {confidence:.2f}%",
        agreement
    )


with gr.Blocks() as demo:

    gr.Markdown(
        "# Steel Surface Defect Classification"
    )

    gr.Markdown(
        "### A Comparative Study of Machine Learning "
        "and Deep Learning"
    )

    gr.Markdown(
        "Upload a steel surface image to compare predictions "
        "from a HOG-based Support Vector Machine and an "
        "improved Convolutional Neural Network."
    )

    with gr.Row():

        with gr.Column():

            image_input = gr.Image(
                label="Upload Steel Surface Image",
                type="numpy",
                image_mode="RGB"
            )

            analyse_button = gr.Button(
                "Analyse Image",
                variant="primary"
            )

        with gr.Column():

            svm_output = gr.Textbox(
                label="SVM + HOG Prediction",
                interactive=False
            )

            cnn_output = gr.Textbox(
                label="Improved CNN Prediction",
                interactive=False
            )

            agreement_output = gr.Textbox(
                label="Model Agreement",
                interactive=False
            )

    analyse_button.click(
        fn=classify_steel_image,
        inputs=image_input,
        outputs=[
            svm_output,
            cnn_output,
            agreement_output
        ]
    )

    gr.Markdown("### Supported Defect Categories")

    gr.Markdown(
        "Crazing | Inclusion | Patches | Pitted Surface | "
        "Rolled-in Scale | Scratches"
    )

    gr.Markdown("### Model Performance")

    gr.Markdown(
        "| Model | Clean Test Accuracy | Noisy Test Accuracy |\n"
        "|---|---:|---:|\n"
        "| Original SVM | 85.19% | 18.15% |\n"
        "| Original CNN | 80.74% | 28.52% |\n"
        "| Augmented SVM | 84.81% | 19.26% |\n"
        "| Improved CNN | 94.07% | 90.74% |"
    )

    gr.Markdown(
        "### Limitations\n"
        "This is an academic prototype. The reported results "
        "are exploratory and based on the NEU-CLS dataset. "
        "Predictions on unfamiliar images may be unreliable, "
        "even with high model confidence."
    )


if __name__ == "__main__":
    demo.launch()
