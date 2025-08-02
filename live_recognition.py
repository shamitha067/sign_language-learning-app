import cv2
from joblib import load
import numpy as np

# Load your trained model
model = load('model.joblib')

# Replace with your actual classes in the same order as training
classes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))  # use the size you trained on
    normalized = resized / 255.0
    flattened = normalized.flatten()
    return flattened

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Preprocess and predict
    input_data = preprocess(frame)
    prediction = model.predict([input_data])
    predicted_letter = classes[prediction[0]]

    # Display prediction
    cv2.putText(frame, f'Prediction: {predicted_letter}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.imshow('Live Sign Language Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
