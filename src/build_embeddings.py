"""
build_embeddings.py

Workflow steps this covers (Week 8 spec):
  - Detect faces using OpenCV
  - Generate face embeddings
  - Save embeddings with labels

Usage:
    python src/build_embeddings.py

Reads every image in dataset/<PersonName>/*.jpg (see utils.iter_dataset_images),
detects the (largest) face in each image, computes its 128-d embedding, and
writes output/embeddings.pickle = {"embeddings": [...], "names": [...]}.
"""

import pickle
import cv2

from utils import (
    load_face_detector,
    load_embedder,
    detect_faces,
    get_embedding,
    iter_dataset_images,
    ensure_output_dir,
    EMBEDDINGS_PATH,
    DEFAULT_DETECTION_CONFIDENCE,
)


def largest_box(boxes):
    """Pick the largest detected face (by area) - assumes one main subject per photo."""
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


def main():
    print("[INFO] loading face detector and embedding model...")
    detector = load_face_detector()
    embedder = load_embedder()

    known_embeddings = []
    known_names = []

    total, used, skipped = 0, 0, 0

    for person_name, image_path in iter_dataset_images():
        total += 1
        image = cv2.imread(image_path)
        if image is None:
            print(f"[WARN] could not read {image_path}, skipping")
            skipped += 1
            continue

        boxes = detect_faces(image, detector, min_confidence=DEFAULT_DETECTION_CONFIDENCE)
        if len(boxes) == 0:
            print(f"[WARN] no face found in {image_path}, skipping")
            skipped += 1
            continue

        (startX, startY, endX, endY, conf) = largest_box(boxes)
        face_roi = image[startY:endY, startX:endX]

        if face_roi.size == 0:
            print(f"[WARN] empty face crop in {image_path}, skipping")
            skipped += 1
            continue

        vec = get_embedding(face_roi, embedder)

        known_embeddings.append(vec)
        known_names.append(person_name)
        used += 1
        print(f"[OK] {person_name}: {image_path}  (detector conf={conf:.2f})")

    ensure_output_dir()
    data = {"embeddings": known_embeddings, "names": known_names}
    with open(EMBEDDINGS_PATH, "wb") as f:
        pickle.dump(data, f)

    print("\n[SUMMARY]")
    print(f"  Images scanned : {total}")
    print(f"  Embeddings used: {used}")
    print(f"  Skipped        : {skipped}")
    print(f"  Saved to       : {EMBEDDINGS_PATH}")

    if used == 0:
        print("\n[WARNING] No embeddings were generated. Add photos to dataset/<Name>/ "
              "and make sure each photo has a clearly visible face.")


if __name__ == "__main__":
    main()
