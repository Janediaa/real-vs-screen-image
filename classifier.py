import os
import sys

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
import joblib

from utils import resize_image

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "classifier.joblib")


def extract_features(img):
    img = resize_image(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    features = []

    # FFT frequency distribution
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))

    h, w = gray.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_r = np.sqrt(cx ** 2 + cy ** 2)

    total_energy = magnitude.sum()
    if total_energy > 0:
        high_mask = dist > (max_r * 0.3)
        features.append(magnitude[high_mask].sum() / total_energy)
        mid_mask = (dist > max_r * 0.1) & (dist <= max_r * 0.3)
        features.append(magnitude[mid_mask].sum() / total_energy)
    else:
        features.extend([0.0, 0.0])

    features.append(magnitude.mean())
    features.append(magnitude.std())

    # Sharpness (Laplacian)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    features.append(lap.var())
    features.append(np.mean(np.abs(lap)))

    # LBP texture histogram
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=10, density=True)
    features.extend(lbp_hist.tolist())

    # BGR channel statistics
    for ch in range(3):
        c = img[:, :, ch].astype(np.float32)
        features.append(c.mean())
        features.append(c.std())

    # HSV channel statistics
    for ch in range(3):
        c = hsv[:, :, ch].astype(np.float32)
        features.append(c.mean())
        features.append(c.std())

    # Edge density
    edges = cv2.Canny(gray, 50, 150)
    features.append(np.mean(edges > 0))

    # Gradient magnitude
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    features.append(mag.mean())
    features.append(mag.std())

    return np.array(features, dtype=np.float64)


def load_model():
    if not os.path.exists(MODEL_PATH):
        print("Error: trained model not found. Run 'python classifier.py' to train.", file=sys.stderr)
        sys.exit(1)
    return joblib.load(MODEL_PATH)

MODEL = load_model()

def predict(img):
    #model = load_model()
    features = extract_features(img).reshape(1, -1)
    prob = MODEL.predict_proba(features)[0][1]
    return float(prob)


def train():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score

    dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    real_dir = os.path.join(dataset_dir, "real")
    screen_dir = os.path.join(dataset_dir, "screen")

    if not os.path.isdir(real_dir) or not os.path.isdir(screen_dir):
        print("Error: dataset/real/ and dataset/screen/ directories are required.", file=sys.stderr)
        sys.exit(1)

    X, y = [], []

    for name in sorted(os.listdir(real_dir)):
        path = os.path.join(real_dir, name)
        img = cv2.imread(path)
        if img is None:
            continue
        X.append(extract_features(img))
        y.append(0)

    for name in sorted(os.listdir(screen_dir)):
        path = os.path.join(screen_dir, name)
        img = cv2.imread(path)
        if img is None:
            continue
        X.append(extract_features(img))
        y.append(1)

    if len(X) == 0:
        print("Error: no valid images found in dataset.", file=sys.stderr)
        sys.exit(1)

    X = np.array(X)
    y = np.array(y)

    print(f"Loaded {int((y == 0).sum())} real and {int((y == 1).sum())} screen images.")

    clf = RandomForestClassifier(n_estimators=100, random_state=42)

    if len(X) >= 5:
        scores = cross_val_score(clf, X, y, cv=min(5, len(X)), scoring="accuracy")
        print(f"Cross-validation accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")

    clf.fit(X, y)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
