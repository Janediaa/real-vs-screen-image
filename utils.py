import os
import sys
import cv2


def load_image(path):
    if not os.path.exists(path):
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)

    ext = os.path.splitext(path)[1].lower()
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    if ext not in supported:
        print(f"Error: unsupported file format: {ext}", file=sys.stderr)
        sys.exit(1)

    img = cv2.imread(path)
    if img is None:
        print(f"Error: could not read image (file may be corrupted): {path}", file=sys.stderr)
        sys.exit(1)

    return img


def resize_image(img, max_dim=512):
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    scale = max_dim / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
