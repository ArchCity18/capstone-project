"""
utils.py
Shared helpers for the Personal/Family Face Recognition System.

Pipeline used (classic OpenCV DNN face-recognition approach):
  1. Face DETECTION   -> OpenCV DNN SSD (ResNet-10 / Caffe)
  2. Face EMBEDDING    -> OpenCV DNN Torch model (OpenFace nn4.small2.v1, 128-d vector)
  3. Face MATCHING     -> Linear SVM trained on embeddings (with probability output
                           used as the "confidence"/threshold value)
"""

import os
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(BASE_DIR, "models")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

PROTOTXT_PATH = os.path.join(MODELS_DIR, "deploy.prototxt")
DETECTOR_MODEL_PATH = os.path.join(MODELS_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
EMBEDDER_MODEL_PATH = os.path.join(MODELS_DIR, "openface_nn4.small2.v1.t7")

EMBEDDINGS_PATH = os.path.join(OUTPUT_DIR, "embeddings.pickle")
RECOGNIZER_PATH = os.path.join(OUTPUT_DIR, "recognizer.pickle")
LABEL_ENCODER_PATH = os.path.join(OUTPUT_DIR, "label_encoder.pickle")

# Minimum probability (from the SVM) required to accept a match.
# Anything below this is labelled "Unknown". Tune this in recognize.py / evaluate.py.
DEFAULT_CONFIDENCE_THRESHOLD = 0.5

# Minimum detector confidence required to treat a detection as a real face.
DEFAULT_DETECTION_CONFIDENCE = 0.5


def load_face_detector():
    """Load the OpenCV DNN face detector (Caffe SSD)."""
    if not (os.path.exists(PROTOTXT_PATH) and os.path.exists(DETECTOR_MODEL_PATH)):
        raise FileNotFoundError(
            "Face detector model files not found in models/. "
            "Run: python src/download_models.py"
        )
    return cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, DETECTOR_MODEL_PATH)


def load_embedder():
    """Load the OpenCV DNN face embedding model (OpenFace, Torch)."""
    if not os.path.exists(EMBEDDER_MODEL_PATH):
        raise FileNotFoundError(
            "Embedding model not found in models/. "
            "Run: python src/download_models.py"
        )
    return cv2.dnn.readNetFromTorch(EMBEDDER_MODEL_PATH)


def detect_faces(image, detector, min_confidence=DEFAULT_DETECTION_CONFIDENCE):
    """
    Run the face detector over an image.

    Returns a list of (startX, startY, endX, endY, confidence) boxes,
    clipped to the image dimensions.
    """
    (h, w) = image.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, (300, 300)),
        scalefactor=1.0,
        size=(300, 300),
        mean=(104.0, 177.0, 123.0),
        swapRB=False,
        crop=False,
    )
    detector.setInput(blob)
    detections = detector.forward()

    boxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < min_confidence:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        # clip to image bounds
        startX, startY = max(0, startX), max(0, startY)
        endX, endY = min(w - 1, endX), min(h - 1, endY)

        # skip degenerate boxes
        if endX - startX < 20 or endY - startY < 20:
            continue

        boxes.append((startX, startY, endX, endY, float(confidence)))

    return boxes


def get_embedding(face_roi, embedder):
    """
    Given a cropped BGR face image (face_roi), return its 128-d embedding
    vector as a flattened numpy array.
    """
    face_blob = cv2.dnn.blobFromImage(
        face_roi,
        scalefactor=1.0 / 255,
        size=(96, 96),
        mean=(0, 0, 0),
        swapRB=True,
        crop=False,
    )
    embedder.setInput(face_blob)
    vec = embedder.forward()
    return vec.flatten()


def iter_dataset_images(dataset_dir=DATASET_DIR):
    """
    Yield (person_name, image_path) for every image file found under
    dataset_dir/<PersonName>/*.jpg|jpeg|png
    """
    valid_ext = (".jpg", ".jpeg", ".png")
    if not os.path.isdir(dataset_dir):
        return

    for person_name in sorted(os.listdir(dataset_dir)):
        person_dir = os.path.join(dataset_dir, person_name)
        if not os.path.isdir(person_dir):
            continue
        for fname in sorted(os.listdir(person_dir)):
            if fname.lower().endswith(valid_ext):
                yield person_name, os.path.join(person_dir, fname)


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
