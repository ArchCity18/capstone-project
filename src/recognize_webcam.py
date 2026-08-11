"""
recognize_webcam.py (optional, for live demo)

Runs face recognition live on your webcam feed. Press 'q' to quit.
Not required by the capstone spec (which only asks for photo testing),
but useful for the live presentation/demo.

Usage:
    python src/recognize_webcam.py
"""

import cv2
import numpy as np
import pickle

from utils import (
    load_face_detector,
    load_embedder,
    detect_faces,
    get_embedding,
    RECOGNIZER_PATH,
    LABEL_ENCODER_PATH,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DETECTION_CONFIDENCE,
)


def main():
    with open(RECOGNIZER_PATH, "rb") as f:
        recognizer = pickle.load(f)
    with open(LABEL_ENCODER_PATH, "rb") as f:
        le = pickle.load(f)

    detector = load_face_detector()
    embedder = load_embedder()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] could not open webcam")
        return

    print("[INFO] starting webcam feed. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        boxes = detect_faces(frame, detector, min_confidence=DEFAULT_DETECTION_CONFIDENCE)

        for (startX, startY, endX, endY, det_conf) in boxes:
            face_roi = frame[startY:endY, startX:endX]
            if face_roi.size == 0:
                continue

            vec = get_embedding(face_roi, embedder).reshape(1, -1)
            preds = recognizer.predict_proba(vec)[0]
            best_idx = int(np.argmax(preds))
            best_prob = float(preds[best_idx])
            name = le.classes_[best_idx] if best_prob >= DEFAULT_CONFIDENCE_THRESHOLD else "Unknown"

            color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
            label = f"{name}: {best_prob * 100:.1f}%"
            y_text = startY - 10 if startY - 10 > 10 else startY + 20
            cv2.putText(frame, label, (startX, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("Face Recognition (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
