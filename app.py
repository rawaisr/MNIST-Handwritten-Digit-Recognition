# ==========================================================
# AI Handwritten Digit Recognition
# Flask Backend
# Part 1 - Imports, Model Loading & Image Preprocessing
# ==========================================================

from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np

from PIL import (
    Image,
    ImageOps,
    ImageChops
)

import base64
import io
import time

# ----------------------------------------------------------
# Flask App
# ----------------------------------------------------------

app = Flask(__name__)

# ----------------------------------------------------------
# Load Trained Model
# ----------------------------------------------------------

print("Loading AI Model...")

model = tf.keras.models.load_model("model/mnist_model.keras")

print("Model Loaded Successfully!")

# ----------------------------------------------------------
# Image Preprocessing Function
# ----------------------------------------------------------

def preprocess_image(image):

    """
    Convert a canvas image into MNIST format.
    """

    # Convert to grayscale
    image = image.convert("L")

    # Invert colors
    image = ImageOps.invert(image)

    # Improve contrast
    image = ImageOps.autocontrast(image)

    # ------------------------------------------------------
    # Blank Canvas Detection
    # ------------------------------------------------------

    image_array = np.array(image)

    if np.max(image_array) < 15:
        return None

    # ------------------------------------------------------
    # Crop the Digit
    # ------------------------------------------------------

    bbox = image.getbbox()

    if bbox is None:
        return None

    image = image.crop(bbox)

    # ------------------------------------------------------
    # Create Square Image
    # ------------------------------------------------------

    width, height = image.size

    size = max(width, height)

    square = Image.new("L", (size, size), 0)

    x = (size - width) // 2
    y = (size - height) // 2

    square.paste(image, (x, y))

    # ------------------------------------------------------
    # Resize
    # ------------------------------------------------------

    image = square.resize(
        (28, 28),
        Image.Resampling.LANCZOS
    )

    # ------------------------------------------------------
    # Normalize
    # ------------------------------------------------------

    image = np.array(image).astype("float32")

    image /= 255.0

    image = image.reshape(
        1,
        28,
        28,
        1
    )

    return image

# ----------------------------------------------------------
# Predict Helper Function
# ----------------------------------------------------------

def predict_digit(processed_image):

    prediction = model.predict(
        processed_image,
        verbose=0
    )

    predicted_digit = int(
        np.argmax(prediction)
    )

    confidence = float(
        np.max(prediction) * 100
    )

    top3_indices = np.argsort(
        prediction[0]
    )[-3:][::-1]

    top3 = []

    for index in top3_indices:

        top3.append({

            "digit": int(index),

            "probability": round(
                float(prediction[0][index] * 100),
                2
            )

        })

    return predicted_digit, confidence, top3

# ==========================================================
# Part 2 - Flask Routes & Prediction API
# ==========================================================

# ----------------------------------------------------------
# Home Page
# ----------------------------------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# ----------------------------------------------------------
# Prediction Route
# ----------------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        start_time = time.time()

        # ----------------------------------------------
        # Receive Image
        # ----------------------------------------------

        data = request.json.get("image")

        if data is None:

            return jsonify({

                "status": "error",

                "message": "No image received."

            })

        # ----------------------------------------------
        # Decode Base64 Image
        # ----------------------------------------------

        image_data = data.split(",")[1]

        image_bytes = base64.b64decode(image_data)

        image = Image.open(
            io.BytesIO(image_bytes)
        )

        # ----------------------------------------------
        # Preprocess Image
        # ----------------------------------------------

        processed_image = preprocess_image(image)

        if processed_image is None:

            return jsonify({

                "status": "blank",

                "message": "Please draw a digit."

            })

        # ----------------------------------------------
        # Predict
        # ----------------------------------------------

        predicted_digit, confidence, top3 = predict_digit(
            processed_image
        )

        processing_time = round(
            time.time() - start_time,
            3
        )

        # ----------------------------------------------
        # Confidence Threshold
        # ----------------------------------------------

        if confidence < 60:

            status = "uncertain"

            message = "Low confidence. Please draw more clearly."

        else:

            status = "success"

            message = "Prediction completed successfully."

        # ----------------------------------------------
        # Return Response
        # ----------------------------------------------

        return jsonify({

            "status": status,

            "message": message,

            "prediction": predicted_digit,

            "confidence": round(confidence, 2),

            "processing_time": processing_time,

            "top3": top3

        })

    except Exception as e:

        return jsonify({

            "status": "error",

            "message": str(e)

        })


# ==========================================================
# Run Flask App
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("AI Handwritten Digit Recognition Server")
    print("=" * 60)

    print("Server running at:")
    print("http://127.0.0.1:5000")

    app.run(
        debug=True
    )