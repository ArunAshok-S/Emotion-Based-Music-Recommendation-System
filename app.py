import os
import base64
import cv2
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["FACE_FOLDER"] = "static/faces"

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["FACE_FOLDER"], exist_ok=True)

# Load model and data once
model = load_model("fer_cnn.h5")
emotion_labels = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'neutral']

# Read songs CSV once but do NOT filter here
songs_df = pd.read_csv("songs_with_emotion.csv")

def preprocess_and_detect_face(img_path):
    """Detect and crop face, return both processed input and saved face path"""
    img = cv2.imread(img_path)
    if img is None:
        return None, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        face = gray[y:y+h, x:x+w]
        face_path = os.path.join(app.config["FACE_FOLDER"], "detected_face.png")
        cv2.imwrite(face_path, face)
        face_resized = cv2.resize(face, (48, 48))
        face_resized = face_resized.astype("float32") / 255.0
        face_resized = np.expand_dims(face_resized, axis=-1)
        face_resized = np.expand_dims(face_resized, axis=0)
        return face_resized, face_path
    else:
        return None, None

def recommend_music(emotion):
    """Fetch top 3 fresh songs for the current emotion"""
    filtered = songs_df[songs_df["emotion"].str.lower() == emotion.lower()]
    # If no exact match found, try fallback to neutral
    if filtered.empty:
        filtered = songs_df[songs_df["emotion"].str.lower() == "neutral"]
    return filtered.sample(n=min(10,len(filtered)))  # Randomize for freshness

@app.route("/", methods=["GET", "POST"])
def index():
    emotion, songs, img_path, face_path, no_face = None, None, None, None, False

    if request.method == "POST" and "image_data" in request.form:
        # Get base64 image data
        img_data = request.form["image_data"].split(",")[1]
        img_bytes = base64.b64decode(img_data)
        img_array = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        img_path = os.path.join(app.config["UPLOAD_FOLDER"], "captured.png")
        cv2.imwrite(img_path, img)

        face, face_path = preprocess_and_detect_face(img_path)
        if face is not None and face_path is not None:
            pred = model.predict(face)
            predicted_index = np.argmax(pred)
            emotion = emotion_labels[predicted_index]
            songs = recommend_music(emotion)
        else:
            no_face = True

    # Always render fresh context each time
    return render_template(
        "index.html",
        emotion=emotion,
        songs=songs,
        img_path=img_path,
        face_path=face_path,
        no_face=no_face
    )

if __name__ == "__main__":
    app.run(debug=True)
