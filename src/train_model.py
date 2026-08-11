"""
train_model.py

Trains a simple Linear SVM (with probability estimates) to classify a
128-d face embedding as belonging to one of the known people.

Usage:
    python src/train_model.py

Reads:  output/embeddings.pickle
Writes: output/recognizer.pickle     (trained SVM)
        output/label_encoder.pickle  (maps SVM output <-> person name)
"""

import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from utils import EMBEDDINGS_PATH, RECOGNIZER_PATH, LABEL_ENCODER_PATH, ensure_output_dir


def main():
    print(f"[INFO] loading embeddings from {EMBEDDINGS_PATH}")
    with open(EMBEDDINGS_PATH, "rb") as f:
        data = pickle.load(f)

    X = np.array(data["embeddings"])
    names = data["names"]

    if len(X) == 0:
        raise RuntimeError("No embeddings found. Run build_embeddings.py first.")

    unique_people = sorted(set(names))
    if len(unique_people) < 2:
        raise RuntimeError(
            f"Need at least 2 different people to train a classifier, found: {unique_people}. "
            "Add more people/photos to dataset/."
        )

    print(f"[INFO] training on {len(X)} embeddings across {len(unique_people)} people: {unique_people}")

    le = LabelEncoder()
    y = le.fit_transform(names)

    # probability=True lets us read a confidence score at recognition time,
    # which is what "setting recognition thresholds" in the spec refers to.
    recognizer = SVC(C=1.0, kernel="linear", probability=True)
    recognizer.fit(X, y)

    ensure_output_dir()
    with open(RECOGNIZER_PATH, "wb") as f:
        pickle.dump(recognizer, f)
    with open(LABEL_ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)

    print(f"[OK] saved classifier -> {RECOGNIZER_PATH}")
    print(f"[OK] saved label encoder -> {LABEL_ENCODER_PATH}")


if __name__ == "__main__":
    main()
