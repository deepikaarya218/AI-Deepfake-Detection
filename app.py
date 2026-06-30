from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os
from flask import send_from_directory
from werkzeug.utils import secure_filename

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2

app = Flask(__name__)
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


#load model
# model = load_model("models/final_mobilenetv2.keras")

human_model = load_model(
    "models/humanface_mobilenetv2.keras",
    custom_objects={"preprocess_input": preprocess_input}
)

cifake_model = load_model(
    "models/final_mobilenetv2.keras"
)

base_options = python.BaseOptions(
    model_asset_path="mediapipe_models/blaze_face_short_range.tflite"
)

options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=0.5
)

face_detector = vision.FaceDetector.create_from_options(options)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def has_human_face(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return False

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    detection_result = face_detector.detect(mp_image)

    return len(detection_result.detections) > 0


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload")
def upload():
    return render_template("upload.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    
    print("Upload Folder:", app.config["UPLOAD_FOLDER"])
    print("File Name:", file.filename)
    print("Full Path:", filepath)
    
    file.save(filepath)

    print("File Exists After Save:", os.path.exists(filepath))

    img = image.load_img(filepath, target_size=(96,96))
    img_array = image.img_to_array(img)

    img_array = np.expand_dims(img_array, axis = 0)

    if has_human_face(filepath):
        model = human_model
        model_used = "Human Face AI Model"
        face_status = "Human Face Detected"
    else:
        model = cifake_model
        model_used = "General AI Image Model (CIFAKE)"
        face_status = "No Human Face Detected"

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        result = "REAL"
        confidence = prediction * 100
    else:
        result = "FAKE"
        confidence = (1-prediction) * 100

    return render_template(
        "result.html",
        result = result,
        confidence=round(confidence,2),
        image=filename,
        model_used = model_used,
        face_status = face_status
    )

if __name__ == "__main__":
    app.run(debug=True)