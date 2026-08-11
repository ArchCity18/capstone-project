"""
recognize_image.py

Workflow steps this covers (Week 8 spec):
  - Compare new faces with known embeddings
  - Display names on test images
  - Save output images

Usage:
    python src/recognize_image.py --image test_images/photo1.jpg
    python src/recognize_image.py --image test_images/photo1.jpg --threshold 0.6

Draws a bounding box + name (or "Unknown") + confidence % on every detected
face and saves the annotated image to output/<original_name>_recognized.jpg
"""

import argparse
import os
import pickle

import cv2
import numpy as np

from utils import (
    load_face_detector,
    load_embedder,
    detect_faces,
    get_embedding,
    ensure_output_dir,
    RECOGNIZER_PATH,
    LABEL_ENCODER_PATH,
    OUTPUT_DIR,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DETECTION_CONFIDENCE,
)


def load_classifier():
    if not (os.path.exists(RECOGNIZER_PATH) and os.path.exists(LABEL_ENCODER_PATH)):
        raise FileNotFoundError(
            "Trained model not found. Run build_embeddings.py then train_model.py first."
        )
    with open(RECOGNIZER_PATH, "rb") as f:
        recognizer = pickle.load(f)
    with open(LABEL_ENCODER_PATH, "rb") as f:
        le = pickle.load(f)
    return recognizer, le


def recognize_faces_in_image(image_path, threshold=DEFAULT_CONFIDENCE_THRESHOLD, save=True):
    detector = load_face_detector()
    embedder = load_embedder()
    recognizer, le = load_classifier()

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    boxes = detect_faces(image, detector, min_confidence=DEFAULT_DETECTION_CONFIDENCE)
    results = []

    for (startX, startY, endX, endY, det_conf) in boxes:
        face_roi = image[startY:endY, startX:endX]
        if face_roi.size == 0:
            continue

        vec = get_embedding(face_roi, embedder).reshape(1, -1)

        preds = recognizer.predict_proba(vec)[0]
        best_idx = int(np.argmax(preds))
        best_prob = float(preds[best_idx])
        name = le.classes_[best_idx] if best_prob >= threshold else "Unknown"

        results.append(
            {
                "name": name,
                "probability": best_prob,
                "box": (startX, startY, endX, endY),
                "detector_confidence": det_conf,
            }
        )

        # --- draw box + label ---
        color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(image, (startX, startY), (endX, endY), color, 2)
        label = f"{name}: {best_prob * 100:.1f}%"
        y_text = startY - 10 if startY - 10 > 10 else startY + 20
        cv2.putText(
            image, label, (startX, y_text),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
        )

    if save:
        ensure_output_dir()
        base = os.path.splitext(os.path.basename(image_path))[0]
        out_path = os.path.join(OUTPUT_DIR, f"{base}_recognized.jpg")
        cv2.imwrite(out_path, image)
        print(f"[OK] saved annotated image -> {out_path}")

    return results, image


def main():
    parser = argparse.ArgumentParser(description="Recognize faces in a single image.")
    parser.add_argument("--image", required=True, help="Path to the test image")
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD,
        help=f"Minimum probability to accept a match (default {DEFAULT_CONFIDENCE_THRESHOLD})",
    )
    args = parser.parse_args()

    results, _ = recognize_faces_in_image(args.image, threshold=args.threshold)

    if not results:
        print("[INFO] no faces detected in this image.")
    for r in results:
        print(f"  -> {r['name']} (confidence {r['probability'] * 100:.1f}%) at box {r['box']}")


if __name__ == "__main__":
    main()
