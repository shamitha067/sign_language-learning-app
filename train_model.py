import os
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

dataset_path = 'dataset'  # make sure this folder exists and has subfolders for each class
classes = sorted(os.listdir(dataset_path))  # e.g., ['A', 'B', 'C', ...]

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Warning: Unable to load image: {img_path}")
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
    normalized = resized / 255.0
    return normalized.flatten()

X, y = [], []

print("Loading images and preprocessing...")
for label in classes:
    label_folder = os.path.join(dataset_path, label)
    if not os.path.isdir(label_folder):
        print(f"Warning: Skipping {label_folder}, not a directory")
        continue
    for img_file in os.listdir(label_folder):
        img_path = os.path.join(label_folder, img_file)
        features = preprocess_image(img_path)
        if features is None:
            continue
        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

print(f"Loaded {len(X)} images for training.")

print("Training model...")
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

print("Saving model.joblib...")
joblib.dump(model, 'model.joblib')
print("Training complete and model saved.")
