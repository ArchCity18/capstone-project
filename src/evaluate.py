"""
evaluate.py

Workflow steps this covers (Week 8 spec):
  - Testing on unseen images
  - Evaluating face recognition performance
  - Dealing with wrong predictions
  - Setting recognition thresholds

Usage:
    python src/evaluate.py --test_dir test_dataset --threshold 0.5

Expects a labelled test set with the SAME folder structure as dataset/:
    test_dataset/
        Myself/   *.jpg
        Mother/   *.jpg
        Father/   *.jpg
        Sibling/  *.jpg

These should be DIFFERENT photos from the ones used in dataset/ (never
train and test on the same images - that would silently inflate accuracy).

Prints:
    - overall accuracy
    - per-person accuracy
    - confusion matrix
    - list of misclassified images (for the "dealing with wrong predictions"
      section of the report)
"""

import argparse
import os
import pickle

import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

from utils import (
    load_face_detector,
    load_embedder,
    detect_faces,
    get_embedding,
    iter_dataset_images,
    RECOGNIZER_PATH,
    LABEL_ENCODER_PATH,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DETECTION_CONFIDENCE,
)


def largest_box(boxes):
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained recognizer on a labelled test set.")
    parser.add_argument("--test_dir", required=True, help="Path to labelled test folder (same structure as dataset/)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    args = parser.parse_args()

    with open(RECOGNIZER_PATH, "rb") as f:
        recognizer = pickle.load(f)
    with open(LABEL_ENCODER_PATH, "rb") as f:
        le = pickle.load(f)

    detector = load_face_detector()
    embedder = load_embedder()

    y_true, y_pred = [], []
    misclassified = []
    no_face_found = []

    for person_name, image_path in iter_dataset_images(args.test_dir):
        image = cv2.imread(image_path)
        if image is None:
            continue

        boxes = detect_faces(image, detector, min_confidence=DEFAULT_DETECTION_CONFIDENCE)
        if len(boxes) == 0:
            no_face_found.append(image_path)
            continue

        (startX, startY, endX, endY, det_conf) = largest_box(boxes)
        face_roi = image[startY:endY, startX:endX]
        if face_roi.size == 0:
            no_face_found.append(image_path)
            continue

        vec = get_embedding(face_roi, embedder).reshape(1, -1)
        preds = recognizer.predict_proba(vec)[0]
        best_idx = int(np.argmax(preds))
        best_prob = float(preds[best_idx])
        predicted_name = le.classes_[best_idx] if best_prob >= args.threshold else "Unknown"

        y_true.append(person_name)
        y_pred.append(predicted_name)

        if predicted_name != person_name:
            misclassified.append((image_path, person_name, predicted_name, best_prob))

    if not y_true:
        print("[WARNING] No usable test images were found/processed.")
        return

    labels = sorted(set(y_true) | set(y_pred))

    print("=" * 60)
    print(f"EVALUATION RESULTS  (threshold = {args.threshold})")
    print("=" * 60)
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print("Confusion matrix (rows=actual, cols=predicted):")
    print("Labels:", labels)
    print(cm)

    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    print(f"\nOverall accuracy: {accuracy * 100:.1f}%  ({len(y_true)} test faces)")

    if no_face_found:
        print(f"\n[INFO] {len(no_face_found)} test image(s) had no detectable face:")
        for p in no_face_found:
            print(f"   - {p}")

    if misclassified:
        print(f"\n[INFO] {len(misclassified)} misclassified image(s):")
        for path, actual, predicted, prob in misclassified:
            print(f"   - {path}: actual={actual}, predicted={predicted} (conf={prob*100:.1f}%)")
    else:
        print("\n[INFO] No misclassifications on this test set.")


if __name__ == "__main__":
    main()
