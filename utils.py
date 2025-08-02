import joblib
import cv2
import numpy as np
import os

model_path = os.path.join(os.path.dirname(__file__), 'model.joblib')
model = joblib.load(model_path)

def preprocess_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
    normalized = resized / 255.0
    return normalized.flatten().reshape(1, -1)

def predict_from_frame(frame):
    features = preprocess_frame(frame)
    prediction = model.predict(features)
    return prediction[0]
